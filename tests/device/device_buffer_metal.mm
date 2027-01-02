// Shared-storage MTLBuffer filled and checked by compute kernels. Built with -fobjc-arc.
#include "device_buffer.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <stdexcept>

namespace devq
{

namespace
{

NSString *const kSource = @"\
#include <metal_stdlib>\n\
using namespace metal;\n\
struct P { uint count; uint seed; int second; uint mod; };\n\
static uint value_at(uint i, uint seed, uint mod) { return (uint)(((ulong)i * 7ul + (ulong)(i >> 12) * 31ul + (ulong)seed * 13ul) % (ulong)mod); }\n\
template <typename T> void fill_t(device T *d, constant P &p, uint i) { d[i] = (T)value_at(i, p.seed, p.mod); }\n\
template <typename T> void verify_t(device const T *d, constant P &p, device atomic_uint *bad, uint i) {\n\
    uint want = value_at(i, p.seed, p.mod);\n\
    if (p.second >= 0) want += value_at(i, (uint)p.second, p.mod);\n\
    if ((float)d[i] != (float)want) atomic_fetch_add_explicit(bad, 1u, memory_order_relaxed);\n\
}\n\
#define KERNELS(N, T) \\\n\
kernel void fill_##N(device T *d [[buffer(0)]], constant P &p [[buffer(1)]], uint i [[thread_position_in_grid]]) { fill_t(d, p, i); } \\\n\
kernel void verify_##N(device const T *d [[buffer(0)]], constant P &p [[buffer(1)]], device atomic_uint *bad [[buffer(2)]], uint i [[thread_position_in_grid]]) { verify_t(d, p, bad, i); }\n\
KERNELS(u8, uchar)\n\
KERNELS(i32, int)\n\
KERNELS(f32, float)\n\
KERNELS(f16, half)\n";

struct Params
{
    std::uint32_t count, seed;
    std::int32_t second;
    std::uint32_t mod;
};

const char *suffix(boltccl::DataType type)
{
    switch (type)
    {
    case boltccl::DataType::UInt8: return "u8";
    case boltccl::DataType::Int32: return "i32";
    case boltccl::DataType::Float32: return "f32";
    case boltccl::DataType::Float16: return "f16";
    default: throw std::runtime_error("metal buffer: datatype not generated here");
    }
}

class MetalBuffer final : public Buffer
{
public:
    explicit MetalBuffer(std::size_t capacity)
    {
        device_ = MTLCreateSystemDefaultDevice();
        if (device_ == nil) throw std::runtime_error("no Metal device");
        queue_ = [device_ newCommandQueue];
        NSError *error = nil;
        library_ = [device_ newLibraryWithSource:kSource options:nil error:&error];
        if (library_ == nil) throw std::runtime_error(std::string("Metal shader: ") + error.localizedDescription.UTF8String);
        data_ = [device_ newBufferWithLength:capacity options:MTLResourceStorageModeShared];
        bad_ = [device_ newBufferWithLength:sizeof(std::uint32_t) options:MTLResourceStorageModeShared];
        if (queue_ == nil || data_ == nil || bad_ == nil) throw std::runtime_error("Metal allocation failed");
    }
    boltccl::BufferView view(std::size_t bytes) override { return {boltccl::MemoryKind::MetalShared, data_.contents, bytes, 0}; }
    boltccl::ExecutionContext context() override { return {}; }
    void fill(boltccl::DataType type, std::size_t count, unsigned seed, unsigned mod, unsigned) override
    {
        run(std::string("fill_") + suffix(type), count, {static_cast<std::uint32_t>(count), seed, -1, mod}, false);
    }
    std::size_t mismatches(boltccl::DataType type, std::size_t count, unsigned seed, int second, unsigned mod) override
    {
        *static_cast<std::uint32_t *>(bad_.contents) = 0;
        run(std::string("verify_") + suffix(type), count, {static_cast<std::uint32_t>(count), seed, second, mod}, true);
        return *static_cast<std::uint32_t *>(bad_.contents);
    }

private:
    void run(const std::string &name, std::size_t count, Params params, bool with_counter)
    {
        if (count == 0) return;
        @autoreleasepool
        {
            NSError *error = nil;
            id<MTLFunction> function = [library_ newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
            id<MTLComputePipelineState> pipeline = [device_ newComputePipelineStateWithFunction:function error:&error];
            if (pipeline == nil) throw std::runtime_error("Metal pipeline " + name);
            id<MTLCommandBuffer> command = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
            [encoder setComputePipelineState:pipeline];
            [encoder setBuffer:data_ offset:0 atIndex:0];
            [encoder setBytes:&params length:sizeof(params) atIndex:1];
            if (with_counter) [encoder setBuffer:bad_ offset:0 atIndex:2];
            [encoder dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(pipeline.maxTotalThreadsPerThreadgroup, 1, 1)];
            [encoder endEncoding];
            [command commit];
            [command waitUntilCompleted];
            if (command.status != MTLCommandBufferStatusCompleted) throw std::runtime_error("Metal command " + name + " did not complete");
        }
    }
    id<MTLDevice> device_ = nil;
    id<MTLCommandQueue> queue_ = nil;
    id<MTLLibrary> library_ = nil;
    id<MTLBuffer> data_ = nil;
    id<MTLBuffer> bad_ = nil;
};

} // namespace

std::unique_ptr<Buffer> make_metal_buffer(std::size_t capacity) { return std::make_unique<MetalBuffer>(capacity); }

} // namespace devq
