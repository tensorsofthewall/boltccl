#pragma once

// Private to libboltccl and libboltccl_c (not installed).

#include <boltccl/communicator.hpp>

#include <string>

namespace boltccl::detail
{

// A collective call was rejected on this rank before it was submitted. The other ranks would otherwise never hear of it, and this rank's next
// collective would be matched with the one they still have pending, so the communicator is aborted with the reason. With one rank this does nothing.
// Never blocks on an operation and never throws. A no-op once the communicator has failed.
void reject_collective(Communicator &comm, const char *operation, const char *reason) noexcept;

} // namespace boltccl::detail
