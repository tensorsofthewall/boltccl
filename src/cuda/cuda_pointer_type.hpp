#pragma once

// Which CUDA memory types may stand behind a MemoryKind::Cuda buffer. No CUDA headers, so the rule is testable without a device; the values are those of
// cudaMemoryType (checked with static_assert where the CUDA headers are available).

namespace boltccl_bench::tensor
{

constexpr int kCudaTypeUnregistered = 0; // ordinary host memory CUDA does not know
constexpr int kCudaTypeHost = 1;         // page-locked (pinned or registered) host memory
constexpr int kCudaTypeDevice = 2;
constexpr int kCudaTypeManaged = 3;

// Null if the type is usable as device memory, otherwise why not. Managed memory is accepted: it is addressable by the device.
constexpr const char *cuda_buffer_type_problem(int type)
{
    switch (type)
    {
    case kCudaTypeDevice:
    case kCudaTypeManaged:
        return nullptr;
    case kCudaTypeHost:
        return "points to page-locked host memory; pass it as MemoryKind::Host";
    case kCudaTypeUnregistered:
        return "points to memory CUDA does not know";
    default:
        return "points to a kind of CUDA memory that is not a linear device buffer";
    }
}

} // namespace boltccl_bench::tensor
