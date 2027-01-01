// Shared-storage MTLBuffers for communicator_probe --mem metal: the probe times communication on the buffer's CPU-visible contents and fills and
// checks it outside the timed regions.
#import <Metal/Metal.h>

#include "probe_metal_buffer.hpp"

#include <map>

namespace probe
{
namespace
{
std::map<void *, id<MTLBuffer>> g_buffers;
}

void *metal_shared_alloc(std::size_t bytes)
{
    static id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) return nullptr;
    id<MTLBuffer> buffer = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!buffer) return nullptr;
    g_buffers[[buffer contents]] = buffer;
    return [buffer contents];
}

void metal_shared_free(void *contents) { g_buffers.erase(contents); }

} // namespace probe
