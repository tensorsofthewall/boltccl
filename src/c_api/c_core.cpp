// BoltCCL C ABI v2: version, result strings, communicator lifetime and queries, CUDA registration. See docs/reference/c-abi.md.

#include "c_internal.hpp"

#include <boltccl/cuda_support.hpp>

#ifndef BOLTCCL_PACKAGE_VERSION_MAJOR
#define BOLTCCL_PACKAGE_VERSION_MAJOR 0
#define BOLTCCL_PACKAGE_VERSION_MINOR 0
#define BOLTCCL_PACKAGE_VERSION_PATCH 0
#endif

using namespace boltccl;
using namespace boltccl::capi;

extern "C"
{

boltcclResult_t BOLTCCL_CALL boltcclGetAbiVersion(uint32_t *abi_version)
{
    return guard([&]() -> boltcclResult_t {
        if (abi_version == nullptr) return BOLTCCL_INVALID_ARGUMENT;
        *abi_version = BOLTCCL_C_ABI_VERSION;
        return BOLTCCL_SUCCESS;
    });
}

boltcclResult_t BOLTCCL_CALL boltcclGetPackageVersion(uint32_t *major, uint32_t *minor, uint32_t *patch)
{
    return guard([&]() -> boltcclResult_t {
        if (major == nullptr || minor == nullptr || patch == nullptr) return BOLTCCL_INVALID_ARGUMENT;
        *major = BOLTCCL_PACKAGE_VERSION_MAJOR;
        *minor = BOLTCCL_PACKAGE_VERSION_MINOR;
        *patch = BOLTCCL_PACKAGE_VERSION_PATCH;
        return BOLTCCL_SUCCESS;
    });
}

const char *BOLTCCL_CALL boltcclGetResultString(boltcclResult_t result)
{
    switch (result)
    {
    case BOLTCCL_SUCCESS: return "success";
    case BOLTCCL_INVALID_ARGUMENT: return "invalid argument";
    case BOLTCCL_UNSUPPORTED: return "unsupported";
    case BOLTCCL_RESOURCE_EXHAUSTED: return "resource exhausted";
    case BOLTCCL_ABORTED: return "aborted";
    case BOLTCCL_TIMEOUT: return "timeout";
    case BOLTCCL_PROTOCOL_MISMATCH: return "protocol mismatch";
    case BOLTCCL_TRANSPORT_ERROR: return "transport error";
    case BOLTCCL_INTERNAL_ERROR: return "internal error";
    case BOLTCCL_DEVICE_ERROR: return "device error";
    }
    return "unknown result value";
}

boltcclResult_t BOLTCCL_CALL boltcclCommDestroy(boltcclComm_t comm)
{
    return guard([&]() -> boltcclResult_t {
        delete comm; // NULL is allowed; the Communicator's destructor aborts outstanding work (bounded)
        return BOLTCCL_SUCCESS;
    });
}

boltcclResult_t BOLTCCL_CALL boltcclCommGetRank(boltcclComm_t comm, uint32_t *rank)
{
    return guard([&]() -> boltcclResult_t {
        if (comm == nullptr || rank == nullptr) return BOLTCCL_INVALID_ARGUMENT;
        *rank = static_cast<uint32_t>(comm->comm->rank());
        return BOLTCCL_SUCCESS;
    });
}

boltcclResult_t BOLTCCL_CALL boltcclCommGetSize(boltcclComm_t comm, uint32_t *world_size)
{
    return guard([&]() -> boltcclResult_t {
        if (comm == nullptr || world_size == nullptr) return BOLTCCL_INVALID_ARGUMENT;
        *world_size = static_cast<uint32_t>(comm->comm->world_size());
        return BOLTCCL_SUCCESS;
    });
}

boltcclResult_t BOLTCCL_CALL boltcclCommAbort(boltcclComm_t comm, const char *reason)
{
    return guard([&]() -> boltcclResult_t {
        if (comm == nullptr) return BOLTCCL_INVALID_ARGUMENT;
        comm->comm->abort(reason != nullptr ? reason : "");
        return BOLTCCL_SUCCESS;
    });
}

boltcclResult_t BOLTCCL_CALL boltcclCommIsAborted(boltcclComm_t comm, int32_t *aborted)
{
    return guard([&]() -> boltcclResult_t {
        if (comm == nullptr || aborted == nullptr) return BOLTCCL_INVALID_ARGUMENT;
        *aborted = comm->comm->aborted() ? 1 : 0;
        return BOLTCCL_SUCCESS;
    });
}

boltcclResult_t BOLTCCL_CALL boltcclCommGetAbortReason(boltcclComm_t comm, char *buf, size_t capacity, size_t *required)
{
    return guard([&]() -> boltcclResult_t {
        if (comm == nullptr) return BOLTCCL_INVALID_ARGUMENT;
        return copy_text(comm->comm->abort_reason(), buf, capacity, required);
    });
}

boltcclResult_t BOLTCCL_CALL boltcclCommGetCapabilities(boltcclComm_t comm, boltcclCapabilities *capabilities)
{
    return guard([&]() -> boltcclResult_t {
        if (comm == nullptr || !size_ok(capabilities, sizeof(boltcclCapabilities))) return BOLTCCL_INVALID_ARGUMENT;
        const Capabilities &caps = comm->comm->capabilities();
        std::uint32_t mask = 0;
        for (boltcclMemoryKind_t k : {BOLTCCL_MEMORY_HOST, BOLTCCL_MEMORY_CUDA, BOLTCCL_MEMORY_METAL_SHARED})
        {
            MemoryKind kind;
            if (memory_kind_to_cpp(k, kind) && caps.supports_memory_kind(kind)) mask |= 1u << k;
        }
        const std::uint32_t size = capabilities->struct_size;
        std::memset(capabilities, 0, sizeof(boltcclCapabilities)); // v1 fields only; reserved fields are written as zero
        capabilities->struct_size = size;
        capabilities->memory_kind_mask = mask;
        capabilities->effective_max_chunk = caps.effective_max_chunk();
        capabilities->effective_alignment = caps.effective_alignment();
        return BOLTCCL_SUCCESS;
    });
}

boltcclResult_t BOLTCCL_CALL boltcclCommSupportsAllReduce(
    boltcclComm_t comm, uint32_t rank, boltcclMemoryKind_t kind, boltcclDataType_t dtype, boltcclReduceOp_t op, int32_t *supported)
{
    return guard([&]() -> boltcclResult_t {
        if (comm == nullptr || supported == nullptr) return BOLTCCL_INVALID_ARGUMENT;
        *supported = 0;
        MemoryKind k;
        DataType d;
        ReduceOp o;
        if (!memory_kind_to_cpp(kind, k) || !to_cpp(dtype, d) || !to_cpp(op, o)) return BOLTCCL_INVALID_ARGUMENT;
        const Capabilities &caps = comm->comm->capabilities();
        if (rank >= caps.world_size()) return BOLTCCL_INVALID_ARGUMENT;
        bool ok = caps.supports_collective_all_reduce(k, d, o);
        if (comm->comm->world_size() > 2 && (d == DataType::Float16 || d == DataType::BFloat16)) ok = false; // N>2 FP16/BF16 reduction semantics are not defined
        if (ok)
        {
            // the named rank must itself offer the memory kind
            const auto &backends = caps.for_rank(rank).memory_backends;
            const auto has = [&](MemoryBackendKind b) { for (auto x : backends) if (x == b) return true; return false; };
            switch (k)
            {
            case MemoryKind::Host: break;
            case MemoryKind::Cuda: ok = has(MemoryBackendKind::CudaPinned) || has(MemoryBackendKind::CudaPageable); break;
            case MemoryKind::MetalShared: ok = has(MemoryBackendKind::MetalShared); break;
            }
        }
        *supported = ok ? 1 : 0;
        return BOLTCCL_SUCCESS;
    });
}

boltcclResult_t BOLTCCL_CALL boltcclRegisterCudaSupport(void)
{
    return guard([]() -> boltcclResult_t {
#ifdef BOLTCCL_C_WITH_CUDA
        boltccl::register_cuda_support();
        return BOLTCCL_SUCCESS;
#else
        return BOLTCCL_UNSUPPORTED;
#endif
    });
}

} // extern "C"
