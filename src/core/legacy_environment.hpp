// Rejection of the environment variables of the pre-0.9.0 names.
#pragma once

namespace boltccl {

// BoltCCL 0.9.0 renamed every environment variable (TBCCL_* to BOLTCCL_*, and the adapters' TORCH_/VLLM_/EXO_TBCCL_* to their BOLTCCL forms) and reads no alias.
// A variable that is silently ignored can change behaviour (for example an old TBCCL_TRANSPORT=tcp restriction would no longer restrict a host where native RDMA is
// active), so a process that still sets one is refused with a message that names the replacement. Throws boltccl::Error(InvalidArgument); returns when none is set.
void reject_legacy_environment();

} // namespace boltccl
