#include "device_buffer.hpp"

#include <cstring>
#include <stdexcept>
#include <vector>

namespace devq
{

namespace
{

template <class T>
void fill_host(void *p, std::size_t count, unsigned seed, unsigned mod)
{
    T *d = static_cast<T *>(p);
    for (std::size_t i = 0; i < count; ++i) d[i] = static_cast<T>(pattern(i, seed, mod));
}

template <class T>
std::size_t count_host(const void *p, std::size_t count, unsigned seed, int second, unsigned mod)
{
    const T *d = static_cast<const T *>(p);
    std::size_t bad = 0;
    for (std::size_t i = 0; i < count; ++i)
    {
        unsigned want = pattern(i, seed, mod);
        if (second >= 0) want += pattern(i, static_cast<unsigned>(second), mod);
        bad += d[i] != static_cast<T>(want);
    }
    return bad;
}

class HostBuffer final : public Buffer
{
public:
    explicit HostBuffer(std::size_t capacity) : data_(capacity) {}
    boltccl::BufferView view(std::size_t bytes) override { return {boltccl::MemoryKind::Host, data_.data(), bytes, 0}; }
    boltccl::ExecutionContext context() override { return {}; }
    void fill(boltccl::DataType type, std::size_t count, unsigned seed, unsigned mod, unsigned) override
    {
        switch (type)
        {
        case boltccl::DataType::UInt8: fill_host<std::uint8_t>(data_.data(), count, seed, mod); break;
        case boltccl::DataType::Int32: fill_host<std::int32_t>(data_.data(), count, seed, mod); break;
        case boltccl::DataType::Float32: fill_host<float>(data_.data(), count, seed, mod); break;
#ifdef __FLT16_MANT_DIG__
        case boltccl::DataType::Float16: fill_host<_Float16>(data_.data(), count, seed, mod); break;
#endif
        default: throw std::runtime_error("host buffer: datatype not generated here");
        }
    }
    std::size_t mismatches(boltccl::DataType type, std::size_t count, unsigned seed, int second, unsigned mod) override
    {
        switch (type)
        {
        case boltccl::DataType::UInt8: return count_host<std::uint8_t>(data_.data(), count, seed, second, mod);
        case boltccl::DataType::Int32: return count_host<std::int32_t>(data_.data(), count, seed, second, mod);
        case boltccl::DataType::Float32: return count_host<float>(data_.data(), count, seed, second, mod);
#ifdef __FLT16_MANT_DIG__
        case boltccl::DataType::Float16: return count_host<_Float16>(data_.data(), count, seed, second, mod);
#endif
        default: throw std::runtime_error("host buffer: datatype not checked here");
        }
    }

private:
    std::vector<std::uint8_t> data_;
};

} // namespace

std::unique_ptr<Buffer> make_buffer(const std::string &kind, std::size_t capacity)
{
    if (kind == "host") return std::make_unique<HostBuffer>(capacity);
#ifdef DEVQ_CUDA
    if (kind == "cuda") return make_cuda_buffer(capacity, false);
    if (kind == "cuda-managed") return make_cuda_buffer(capacity, true);
#endif
#ifdef DEVQ_METAL
    if (kind == "metal") return make_metal_buffer(capacity);
#endif
    throw std::runtime_error("this build has no '" + kind + "' buffers");
}

} // namespace devq
