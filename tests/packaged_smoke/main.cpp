// smoke_allreduce RANK HOST0 HOST1 PORT_BASE [ITERATIONS]
// Two ranks, one process each (on two hosts, or both on 127.0.0.1). Rank r listens on HOSTr at PORT_BASE+2r (control) and PORT_BASE+2r+1 (data). The program sets NO transport,
// slot-size or pipeline setting: whatever the library selects from the environment it is given is what runs. It prints the exchange and exits 0 only when every element
// of the float32 SUM is exactly 3 (1 + 2). In the CUDA build the buffers are device memory.
#include <boltccl/communicator.hpp>
#include <boltccl/cuda_support.hpp>
#include <boltccl/reduction.hpp>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>
#ifdef SMOKE_WITH_CUDA
#include <cuda_runtime.h>
#endif

int main(int argc, char **argv)
{
    if (argc < 5)
    {
        std::fprintf(stderr, "usage: %s RANK HOST0 HOST1 PORT_BASE [ITERATIONS]\n", argv[0]);
        return 2;
    }
    const std::size_t rank = static_cast<std::size_t>(std::atoi(argv[1]));
    const std::string hosts[2] = {argv[2], argv[3]};
    const int base = std::atoi(argv[4]);
    const int iterations = argc > 5 ? std::atoi(argv[5]) : 3;
    if (rank > 1 || base <= 0) return 2;
    try
    {
        std::shared_ptr<boltccl::CommunicatorListeners> listeners = boltccl::CommunicatorListeners::bind(hosts[rank], static_cast<std::uint16_t>(base + 2 * rank), static_cast<std::uint16_t>(base + 2 * rank + 1));
        boltccl::RankDirectory dir;
        for (std::size_t r = 0; r < 2; ++r)
        {
            boltccl::RankEndpoint e;
            e.rank = r;
            e.control = {hosts[r], static_cast<std::uint16_t>(base + 2 * r)};
            e.data = {hosts[r], static_cast<std::uint16_t>(base + 2 * r + 1)};
            dir.entries.push_back(e);
        }
        boltccl::CommunicatorOptions o;
        o.rank = rank;
        o.world_size = 2;
        std::array<std::uint8_t, boltccl::CommunicatorId::kBytes> id_bytes{};   // the same fixed id on both ranks (a fresh random one would differ per host)
        for (std::size_t i = 0; i < id_bytes.size(); ++i) id_bytes[i] = static_cast<std::uint8_t>(0x50 + i);
        o.communicator_id = boltccl::CommunicatorId(id_bytes);
        o.rank_directory = dir;
        o.listeners = listeners;
        auto comm = boltccl::Communicator::create(o);
        const std::size_t n = std::size_t{1} << 20; // 1 Mi floats, 4 MiB
        std::vector<float> host(n, static_cast<float>(rank + 1));
        void *ptr = host.data();
        boltccl::MemoryKind kind = boltccl::MemoryKind::Host;
#ifdef SMOKE_WITH_CUDA
        boltccl::register_cuda_support();
        void *dev = nullptr;
        if (cudaMalloc(&dev, n * 4) != cudaSuccess) { std::fprintf(stderr, "cudaMalloc failed\n"); return 1; }
        kind = boltccl::MemoryKind::Cuda;
        ptr = dev;
#endif
        for (int it = 0; it < iterations; ++it)
        {
            std::fill(host.begin(), host.end(), static_cast<float>(rank + 1));
#ifdef SMOKE_WITH_CUDA
            cudaMemcpy(dev, host.data(), n * 4, cudaMemcpyHostToDevice);
#endif
            boltccl::BufferView view{kind, ptr, n * 4, 0};
            auto w = comm->all_reduce(view, view, n, boltccl::DataType::Float32, boltccl::ReduceOp::Sum);
            w.wait();
            if (w.has_error()) { std::fprintf(stderr, "all_reduce error\n"); return 1; }
#ifdef SMOKE_WITH_CUDA
            cudaMemcpy(host.data(), dev, n * 4, cudaMemcpyDeviceToHost);
#endif
            for (std::size_t i = 0; i < n; ++i)
                if (host[i] != 3.0f) { std::fprintf(stderr, "SMOKE FAIL: iteration %d element %zu is %f, expected 3\n", it, i, static_cast<double>(host[i])); return 1; }
        }
        comm->barrier().wait();
        std::printf("SMOKE OK rank %zu: %d exact all_reduce(s) of %zu floats (%s memory)\n", rank, iterations, n, kind == boltccl::MemoryKind::Host ? "host" : "device");
        return 0; // the communicator is destroyed in an orderly way on return
    }
    catch (const std::exception &e)
    {
        std::fprintf(stderr, "SMOKE FAIL: %s\n", e.what());
        return 1;
    }
}
