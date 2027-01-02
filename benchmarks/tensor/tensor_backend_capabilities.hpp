#pragma once

// Extends boltccl::local_capabilities() (which is deliberately
// CUDA/Metal-unaware, see tensor_backend.hpp's docstring on the
// core-library/benchmark boundary) with the memory backends and async
// capabilities this specific build actually compiled in
// (BOLTCCL_ENABLE_CUDA/BOLTCCL_ENABLE_METAL). Lives under benchmarks/, not
// include/boltccl/, for the same reason tensor_backend.hpp does.

#include <boltccl/peer_capabilities.hpp>

namespace boltccl_bench::tensor
{

// Returns boltccl::local_capabilities() with CudaPageable/CudaPinned
// and/or MetalShared/MetalPrivateStaged (plus the matching
// AsyncCapability) appended when this binary was built with
// BOLTCCL_ENABLE_CUDA/BOLTCCL_ENABLE_METAL respectively. A build with
// neither enabled returns exactly boltccl::local_capabilities()
// unchanged (host-only, matching the requirement that a host-only
// build still works).
boltccl::PeerCapabilities local_tensor_capabilities();

} // namespace boltccl_bench::tensor
