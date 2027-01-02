#pragma once

// A communication buffer in host, CUDA or Metal memory whose contents are produced and checked where the memory lives: by a kernel on a
// GPU buffer, by the CPU on a host buffer. Every element is pattern(i, seed, mod); a sum of two seeds stays exact in every datatype when
// mod is kTypedMod.

#include <boltccl/buffer.hpp>
#include <boltccl/types.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace devq
{

constexpr unsigned kByteMod = 251; // byte payloads (UInt8)
constexpr unsigned kTypedMod = 53; // reductions: a two-rank sum stays <= 104

inline unsigned pattern(std::size_t i, unsigned seed, unsigned mod)
{
    return static_cast<unsigned>((i * 7u + (i >> 12) * 31u + seed * 13u) % mod);
}

class Buffer
{
public:
    virtual ~Buffer() = default;
    virtual boltccl::BufferView view(std::size_t bytes) = 0;
    // What a caller passes with an operation on this buffer (CUDA: the producer stream).
    virtual boltccl::ExecutionContext context() = 0;
    // Writes count elements. CUDA: enqueued on the buffer's own non-blocking stream behind a delay of delay_ms and NOT waited for.
    // Host and Metal: complete on return (the Metal contract: the caller's command buffers have completed before submission).
    virtual void fill(boltccl::DataType type, std::size_t count, unsigned seed, unsigned mod, unsigned delay_ms) = 0;
    // Number of elements that differ from pattern(i, seed) (+ pattern(i, second) if second >= 0), counted by a consumer of this memory
    // that waits for nothing but what the caller itself has completed.
    virtual std::size_t mismatches(boltccl::DataType type, std::size_t count, unsigned seed, int second, unsigned mod) = 0;
    // True once everything fill() enqueued has executed.
    virtual bool producer_done() { return true; }
};

// kind: "host", "cuda", "cuda-managed" or "metal". Throws for a kind this build does not have.
std::unique_ptr<Buffer> make_buffer(const std::string &kind, std::size_t capacity);
std::unique_ptr<Buffer> make_cuda_buffer(std::size_t capacity, bool managed);
std::unique_ptr<Buffer> make_metal_buffer(std::size_t capacity);

} // namespace devq
