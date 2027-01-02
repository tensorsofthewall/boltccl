#include "device_buffer.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <stdexcept>
#include <thread>

namespace devq
{

namespace
{

void check(cudaError_t e, const char *what)
{
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

__host__ __device__ unsigned value_at(std::size_t i, unsigned seed, unsigned mod)
{
    return static_cast<unsigned>((i * 7u + (i >> 12) * 31u + seed * 13u) % mod);
}

template <class T> __device__ T make_value(unsigned v) { return static_cast<T>(v); }
template <> __device__ __half make_value<__half>(unsigned v) { return __float2half(static_cast<float>(v)); }
template <> __device__ __nv_bfloat16 make_value<__nv_bfloat16>(unsigned v) { return __float2bfloat16(static_cast<float>(v)); }
template <class T> __device__ float as_float(T v) { return static_cast<float>(v); }
template <> __device__ float as_float<__half>(__half v) { return __half2float(v); }
template <> __device__ float as_float<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }

template <class T>
__global__ void fill_kernel(T *data, std::size_t count, unsigned seed, unsigned mod)
{
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) data[i] = make_value<T>(value_at(i, seed, mod));
}

template <class T>
__global__ void verify_kernel(const T *data, std::size_t count, unsigned seed, int second, unsigned mod, unsigned long long *bad)
{
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    unsigned want = value_at(i, seed, mod);
    if (second >= 0) want += value_at(i, static_cast<unsigned>(second), mod);
    if (as_float<T>(data[i]) != static_cast<float>(want)) atomicAdd(bad, 1ULL);
}

template <class F>
void with_type(boltccl::DataType type, F f)
{
    switch (type)
    {
    case boltccl::DataType::UInt8: f(std::uint8_t{}); break;
    case boltccl::DataType::Int8: f(std::int8_t{}); break;
    case boltccl::DataType::Int32: f(std::int32_t{}); break;
    case boltccl::DataType::Float32: f(float{}); break;
    case boltccl::DataType::Float16: f(__half{}); break;
    case boltccl::DataType::BFloat16: f(__nv_bfloat16{}); break;
    default: throw std::runtime_error("cuda buffer: datatype not generated here");
    }
}

void CUDART_CB sleep_on_stream(void *ms) { std::this_thread::sleep_for(std::chrono::milliseconds(reinterpret_cast<std::uintptr_t>(ms))); }

class CudaBuffer final : public Buffer
{
public:
    CudaBuffer(std::size_t capacity, bool managed)
    {
        if (managed) check(cudaMallocManaged(&data_, capacity), "cudaMallocManaged");
        else check(cudaMalloc(&data_, capacity), "cudaMalloc");
        check(cudaMalloc(&bad_, sizeof(*bad_)), "cudaMalloc");
        check(cudaStreamCreateWithFlags(&producer_, cudaStreamNonBlocking), "cudaStreamCreate");
        check(cudaStreamCreateWithFlags(&consumer_, cudaStreamNonBlocking), "cudaStreamCreate");
    }
    ~CudaBuffer() override
    {
        cudaStreamSynchronize(producer_);
        cudaStreamDestroy(producer_);
        cudaStreamDestroy(consumer_);
        cudaFree(bad_);
        cudaFree(data_);
    }
    boltccl::BufferView view(std::size_t bytes) override { return {boltccl::MemoryKind::Cuda, data_, bytes, 0}; }
    boltccl::ExecutionContext context() override { return {boltccl::ExecutionContextKind::CudaStream, producer_}; }
    void fill(boltccl::DataType type, std::size_t count, unsigned seed, unsigned mod, unsigned delay_ms) override
    {
        if (delay_ms != 0) check(cudaLaunchHostFunc(producer_, sleep_on_stream, reinterpret_cast<void *>(static_cast<std::uintptr_t>(delay_ms))), "cudaLaunchHostFunc");
        if (count == 0) return;
        with_type(type, [&](auto tag) {
            using T = decltype(tag);
            fill_kernel<T><<<blocks(count), 256, 0, producer_>>>(static_cast<T *>(data_), count, seed, mod);
        });
        check(cudaGetLastError(), "fill_kernel");
    }
    std::size_t mismatches(boltccl::DataType type, std::size_t count, unsigned seed, int second, unsigned mod) override
    {
        if (count == 0) return 0;
        check(cudaMemsetAsync(bad_, 0, sizeof(*bad_), consumer_), "cudaMemsetAsync");
        with_type(type, [&](auto tag) {
            using T = decltype(tag);
            verify_kernel<T><<<blocks(count), 256, 0, consumer_>>>(static_cast<const T *>(data_), count, seed, second, mod, bad_);
        });
        check(cudaGetLastError(), "verify_kernel");
        unsigned long long bad = 0;
        check(cudaMemcpyAsync(&bad, bad_, sizeof(bad), cudaMemcpyDeviceToHost, consumer_), "cudaMemcpyAsync");
        check(cudaStreamSynchronize(consumer_), "cudaStreamSynchronize");
        return static_cast<std::size_t>(bad);
    }
    bool producer_done() override { return cudaStreamQuery(producer_) == cudaSuccess; }

private:
    static int blocks(std::size_t count) { return static_cast<int>((count + 255) / 256); }
    void *data_ = nullptr;
    unsigned long long *bad_ = nullptr;
    cudaStream_t producer_ = nullptr, consumer_ = nullptr;
};

} // namespace

std::unique_ptr<Buffer> make_cuda_buffer(std::size_t capacity, bool managed) { return std::make_unique<CudaBuffer>(capacity, managed); }

} // namespace devq
