#include "tensor_backend_capabilities.hpp"

namespace boltccl_bench::tensor
{

boltccl::PeerCapabilities local_tensor_capabilities()
{
    boltccl::PeerCapabilities caps = boltccl::local_capabilities();

#if defined(BOLTCCL_ENABLE_CUDA)
    caps.memory_backends.push_back(boltccl::MemoryBackendKind::CudaPageable);
    caps.memory_backends.push_back(boltccl::MemoryBackendKind::CudaPinned);
    caps.async_capabilities.push_back(boltccl::AsyncCapability::CudaEvents);
#endif

#if defined(BOLTCCL_ENABLE_METAL)
    caps.memory_backends.push_back(boltccl::MemoryBackendKind::MetalShared);
    caps.memory_backends.push_back(boltccl::MemoryBackendKind::MetalPrivateStaged);
    caps.async_capabilities.push_back(boltccl::AsyncCapability::MetalEvents);
#endif

    return caps;
}

} // namespace boltccl_bench::tensor
