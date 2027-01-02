// BoltCCL C ABI v2: P2P and collective submission. Every call validates at the ABI level, translates POD to the C++ API, and returns a Work handle; none of
// them waits for transport progress. P2P is byte-based; collectives follow docs/reference/c-abi.md.

#include "c_internal.hpp"
#include "../core/collective_rejection.hpp"

#include <boltccl/reduction.hpp>

#include <vector>

using namespace boltccl;
using namespace boltccl::capi;

namespace
{
// Reserves the heap slot for a Work handle BEFORE the operation is submitted, so that an allocation failure can never strand a submitted operation without
// a handle the caller could wait on.
class WorkSlot
{
public:
    WorkSlot() : mem_(::operator new(sizeof(boltcclWork_st))) {}
    WorkSlot(const WorkSlot &) = delete;
    WorkSlot &operator=(const WorkSlot &) = delete;
    ~WorkSlot() { if (mem_ != nullptr) ::operator delete(mem_); }
    boltcclWork_t emplace(Work work) noexcept
    {
        boltcclWork_t handle = new (mem_) boltcclWork_st{std::move(work)};
        mem_ = nullptr;
        return handle;
    }

private:
    void *mem_;
};

bool peer_ok(const boltcclComm_st &c, uint32_t peer) { return peer < c.comm->world_size() && peer != c.comm->rank(); }

// A collective this layer (or the runtime) refused is a rank-local rejection like any other: see detail::reject_collective.
template <class Fn>
boltcclResult_t collective(boltcclComm_t comm, const char *operation, Fn &&fn)
{
    const boltcclResult_t result = guard(fn);
    if (result != BOLTCCL_SUCCESS && comm != nullptr) boltccl::detail::reject_collective(*comm->comm, operation, boltcclGetResultString(result));
    return result;
}
} // namespace

extern "C"
{

boltcclResult_t BOLTCCL_CALL boltcclSend(boltcclComm_t comm, const boltcclBuffer *buffer, uint32_t peer, const boltcclExecContext *ctx, boltcclWork_t *work)
{
    return guard([&]() -> boltcclResult_t {
        if (work == nullptr) return BOLTCCL_INVALID_ARGUMENT;
        *work = nullptr;
        if (comm == nullptr) return BOLTCCL_INVALID_ARGUMENT;
        BufferView view;
        ExecutionContext exec;
        if (boltcclResult_t r = to_cpp(buffer, view)) return r;
        if (boltcclResult_t r = to_cpp(ctx, exec)) return r;
        if (!peer_ok(*comm, peer)) return BOLTCCL_INVALID_ARGUMENT;
        WorkSlot slot;
        *work = slot.emplace(comm->comm->send(view, view.bytes, DataType::UInt8, peer, exec)); // byte-based: UInt8 x bytes
        return BOLTCCL_SUCCESS;
    });
}

boltcclResult_t BOLTCCL_CALL boltcclRecv(boltcclComm_t comm, const boltcclBuffer *buffer, uint32_t peer, const boltcclExecContext *ctx, boltcclWork_t *work)
{
    return guard([&]() -> boltcclResult_t {
        if (work == nullptr) return BOLTCCL_INVALID_ARGUMENT;
        *work = nullptr;
        if (comm == nullptr) return BOLTCCL_INVALID_ARGUMENT;
        BufferView view;
        ExecutionContext exec;
        if (boltcclResult_t r = to_cpp(buffer, view)) return r;
        if (boltcclResult_t r = to_cpp(ctx, exec)) return r;
        if (!peer_ok(*comm, peer)) return BOLTCCL_INVALID_ARGUMENT;
        WorkSlot slot;
        *work = slot.emplace(comm->comm->recv(view, view.bytes, DataType::UInt8, peer, exec));
        return BOLTCCL_SUCCESS;
    });
}

boltcclResult_t BOLTCCL_CALL boltcclBarrier(boltcclComm_t comm, boltcclWork_t *work)
{
    return collective(comm, "barrier", [&]() -> boltcclResult_t {
        if (work == nullptr) return BOLTCCL_INVALID_ARGUMENT;
        *work = nullptr;
        if (comm == nullptr) return BOLTCCL_INVALID_ARGUMENT;
        WorkSlot slot;
        *work = slot.emplace(comm->comm->barrier());
        return BOLTCCL_SUCCESS;
    });
}

boltcclResult_t BOLTCCL_CALL boltcclBroadcast(boltcclComm_t comm, const boltcclBuffer *buffer, uint32_t root, const boltcclExecContext *ctx, boltcclWork_t *work)
{
    return collective(comm, "broadcast", [&]() -> boltcclResult_t {
        if (work == nullptr) return BOLTCCL_INVALID_ARGUMENT;
        *work = nullptr;
        if (comm == nullptr) return BOLTCCL_INVALID_ARGUMENT;
        BufferView view;
        ExecutionContext exec;
        if (boltcclResult_t r = to_cpp(buffer, view)) return r;
        if (boltcclResult_t r = to_cpp(ctx, exec)) return r;
        if (root >= comm->comm->world_size()) return BOLTCCL_INVALID_ARGUMENT;
        WorkSlot slot;
        *work = slot.emplace(comm->comm->broadcast(view, root, exec));
        return BOLTCCL_SUCCESS;
    });
}

boltcclResult_t BOLTCCL_CALL boltcclAllGather(boltcclComm_t comm, const boltcclBuffer *send, const boltcclBuffer *recv, const boltcclExecContext *ctx, boltcclWork_t *work)
{
    return collective(comm, "all_gather", [&]() -> boltcclResult_t {
        if (work == nullptr) return BOLTCCL_INVALID_ARGUMENT;
        *work = nullptr;
        if (comm == nullptr) return BOLTCCL_INVALID_ARGUMENT;
        BufferView in, out;
        ExecutionContext exec;
        if (boltcclResult_t r = to_cpp(send, in)) return r;
        if (boltcclResult_t r = to_cpp(recv, out)) return r;
        if (boltcclResult_t r = to_cpp(ctx, exec)) return r;
        const std::size_t world = comm->comm->world_size();
        if (in.bytes != 0 && world > static_cast<std::size_t>(-1) / in.bytes) return BOLTCCL_INVALID_ARGUMENT; // send bytes * world overflows
        if (out.bytes != in.bytes * world) return BOLTCCL_INVALID_ARGUMENT;
        if (out.memory_kind != in.memory_kind) return BOLTCCL_INVALID_ARGUMENT;
        std::vector<BufferView> slots(world, out);
        for (std::size_t r = 0; r < world; ++r)
        {
            slots[r].data = static_cast<char *>(out.data) + r * in.bytes; // rank r's contribution lands at byte offset r * send bytes
            slots[r].bytes = in.bytes;
        }
        WorkSlot slot;
        *work = slot.emplace(comm->comm->all_gather(in, slots, exec));
        return BOLTCCL_SUCCESS;
    });
}

boltcclResult_t BOLTCCL_CALL boltcclAllReduce(
    boltcclComm_t comm, const boltcclBuffer *send, const boltcclBuffer *recv, uint64_t count, boltcclDataType_t dtype, boltcclReduceOp_t op,
    const boltcclExecContext *ctx, boltcclWork_t *work)
{
    return collective(comm, "all_reduce", [&]() -> boltcclResult_t {
        if (work == nullptr) return BOLTCCL_INVALID_ARGUMENT;
        *work = nullptr;
        if (comm == nullptr) return BOLTCCL_INVALID_ARGUMENT;
        BufferView in, out;
        ExecutionContext exec;
        DataType d;
        ReduceOp o;
        if (boltcclResult_t r = to_cpp(send, in)) return r;
        if (boltcclResult_t r = to_cpp(recv, out)) return r;
        if (boltcclResult_t r = to_cpp(ctx, exec)) return r;
        if (!to_cpp(dtype, d) || !to_cpp(op, o)) return BOLTCCL_INVALID_ARGUMENT;
        if (count > static_cast<std::uint64_t>(static_cast<std::size_t>(-1))) return BOLTCCL_INVALID_ARGUMENT;
        const std::size_t elems = static_cast<std::size_t>(count), width = datatype_size(d);
        if (elems != 0 && elems > static_cast<std::size_t>(-1) / width) return BOLTCCL_INVALID_ARGUMENT; // count * sizeof(dtype) overflows
        if (in.bytes < elems * width || out.bytes < elems * width) return BOLTCCL_INVALID_ARGUMENT;    // buffers too small
        WorkSlot slot;
        *work = slot.emplace(comm->comm->all_reduce(in, out, elems, d, o, exec));
        return BOLTCCL_SUCCESS;
    });
}

} // extern "C"
