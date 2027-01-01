#pragma once
#include <cstddef>

namespace probe
{
void *metal_shared_alloc(std::size_t bytes); // contents of a new shared-storage MTLBuffer, or nullptr
void metal_shared_free(void *contents);
} // namespace probe
