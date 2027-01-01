// 16-bit and 8-bit reductions on shared Metal memory, device-memory advertisement, the native-transport requirement at creation, and which CUDA
// memory types may be a device buffer. CPU only: MetalShared is host-pointer memory, the Cuda provider is a stand-in, and the transport setup is
// injected with no factory, so no device is ever looked for.

#include <tbccl/communicator.hpp>
#include <tbccl/error.hpp>

#include "../benchmarks/tensor/cuda_pointer_type.hpp"
#include "../src/transport/verbs/native_config.hpp"
#include "lowp_test_support.hpp"
#include "mesh_test_support.hpp"

#include <algorithm>
#include <iostream>

namespace
{

using namespace tbccl;
using mesh_test::expect;
using detail::verbs::NativeSetup;
using detail::verbs::TransportMode;

struct Outcome
{
    std::unique_ptr<Communicator> comm[2];
    std::string error[2];
};

NativeSetup setup(TransportMode mode)
{
    NativeSetup s;
    s.mode = mode;
    return s; // no factory: a build without native Verbs
}

Outcome create_pair(const NativeSetup &s0 = setup(TransportMode::Tcp), const NativeSetup &s1 = setup(TransportMode::Tcp))
{
    const NativeSetup *setups[2] = {&s0, &s1};
    std::shared_ptr<CommunicatorListeners> listeners = CommunicatorListeners::bind("127.0.0.1");
    auto second = CommunicatorListeners::bind("127.0.0.1"); // rank 1 accepts nothing; its entry only needs to be distinct
    RankDirectory dir;
    dir.entries = {{0, listeners->control(), listeners->data()}, {1, second->control(), second->data()}};
    Outcome out;
    std::vector<std::thread> threads;
    for (int r = 0; r < 2; ++r)
        threads.emplace_back([&, r] {
            detail::verbs::g_native_setup_override = setups[r];
            try
            {
                CommunicatorOptions o;
                o.rank = static_cast<std::size_t>(r);
                o.rank_directory = dir;
                if (r == 0) o.listeners = listeners;
                o.bootstrap_timeout = std::chrono::seconds(10);
                out.comm[r] = Communicator::create(o);
            }
            catch (const std::exception &e)
            {
                out.error[r] = e.what();
            }
        });
    for (auto &t : threads) t.join();
    return out;
}

template <class Fn>
void both(Outcome &p, Fn fn)
{
    std::string error[2];
    std::vector<std::thread> threads;
    for (int r = 0; r < 2; ++r)
        threads.emplace_back([&, r] {
            try { fn(*p.comm[r], r); }
            catch (const std::exception &e) { error[r] = e.what(); }
        });
    for (auto &t : threads) t.join();
    expect(error[0].empty() && error[1].empty(), "rank 0: " + error[0] + " rank 1: " + error[1]);
}

void wait_ok(Work w)
{
    w.wait();
    expect(!w.has_error(), w.error());
}

const char *kind_name(MemoryKind k) { return k == MemoryKind::Host ? "host" : "metal"; }

// Independent of the library's choice of loop: the expected value is one rounding of the exact binary32 sum of the two decoded operands.
template <class F>
void low_precision(Outcome &p, MemoryKind k0, MemoryKind k1, std::size_t count, bool in_place)
{
    std::vector<std::uint16_t> in[2], out[2];
    const auto edges = lowp_test::edge_patterns<F>();
    std::uint32_t state = 12345 + static_cast<std::uint32_t>(count);
    for (int r = 0; r < 2; ++r) in[r].resize(count);
    for (std::size_t i = 0; i < count; ++i)
    {
        const bool edge = i < edges.size() * edges.size();
        in[0][i] = edge ? edges[i / edges.size()] : static_cast<std::uint16_t>(lowp_test::next_random(state));
        in[1][i] = edge ? edges[i % edges.size()] : static_cast<std::uint16_t>(lowp_test::next_random(state));
    }
    both(p, [&](Communicator &c, int r) {
        const MemoryKind kind = r == 0 ? k0 : k1;
        expect(c.capabilities().supports_collective_all_reduce(kind, F::dt, ReduceOp::Sum), "capability says unsupported");
        out[r] = in_place ? in[r] : std::vector<std::uint16_t>(count);
        std::vector<std::uint16_t> source = in[r];
        BufferView dst{kind, out[r].data(), count * 2, -1};
        BufferView src = in_place ? dst : BufferView{kind, source.data(), count * 2, -1};
        wait_ok(c.all_reduce(src, dst, count, F::dt, ReduceOp::Sum));
        expect(source == in[r], "the send buffer changed");
    });
    for (std::size_t i = 0; i < count; ++i)
    {
        const std::uint16_t want = lowp_test::expected_sum<F>(in[0][i], in[1][i]);
        expect(lowp_test::same<F>(out[0][i], want) && lowp_test::same<F>(out[1][i], want),
               std::string(F::name) + " " + kind_name(k0) + "+" + kind_name(k1) + " count " + std::to_string(count) + " index " + std::to_string(i));
    }
}

template <class T>
void small_integers(Outcome &p, DataType dt, MemoryKind k0, MemoryKind k1)
{
    constexpr std::size_t count = 65536; // every pair of byte values
    std::vector<T> data[2];
    for (int r = 0; r < 2; ++r)
    {
        data[r].resize(count);
        for (std::size_t i = 0; i < count; ++i) data[r][i] = static_cast<T>(r == 0 ? i >> 8 : i & 0xff);
    }
    both(p, [&](Communicator &c, int r) {
        BufferView v{r == 0 ? k0 : k1, data[r].data(), count, -1};
        wait_ok(c.all_reduce(v, v, count, dt, ReduceOp::Sum));
    });
    for (std::size_t i = 0; i < count; ++i)
    {
        const T want = static_cast<T>(static_cast<std::uint8_t>((i >> 8) + (i & 0xff)));
        expect(data[0][i] == want && data[1][i] == want, "8-bit wrapping sum, index " + std::to_string(i));
    }
}

void test_shared_memory_reductions()
{
    auto p = create_pair();
    expect(p.comm[0] && p.comm[1], p.error[0] + p.error[1]);
    for (MemoryKind k0 : {MemoryKind::MetalShared, MemoryKind::Host})
        for (MemoryKind k1 : {MemoryKind::MetalShared, MemoryKind::Host})
        {
            for (std::size_t count : {std::size_t{1}, std::size_t{17}, std::size_t{4096}, std::size_t{300001}})
                for (bool in_place : {true, false})
                {
                    low_precision<lowp_test::Fp16>(p, k0, k1, count, in_place);
                    low_precision<lowp_test::Bf16>(p, k0, k1, count, in_place);
                }
            small_integers<std::int8_t>(p, DataType::Int8, k0, k1);
            small_integers<std::uint8_t>(p, DataType::UInt8, k0, k1);
        }
    std::cout << "[PASS] shared-memory reductions\n";
}

bool advertises(const Communicator &c, std::size_t rank, MemoryBackendKind kind)
{
    const auto &b = c.capabilities().for_rank(rank).memory_backends;
    return std::find(b.begin(), b.end(), kind) != b.end();
}

void test_device_memory_advertisement()
{
#ifdef __APPLE__
    constexpr bool apple = true;
#else
    constexpr bool apple = false;
#endif
    {
        auto p = create_pair();
        both(p, [&](Communicator &c, int) {
            for (std::size_t r = 0; r < 2; ++r)
            {
                expect(!advertises(c, r, MemoryBackendKind::CudaPinned), "CUDA advertised with no provider");
                expect(advertises(c, r, MemoryBackendKind::MetalShared) == apple, "shared Metal memory advertisement");
            }
            expect(!c.capabilities().supports_memory_kind(MemoryKind::Cuda), "CUDA supported with no provider");
        });
    }
    // A stand-in provider: only its registration matters here. The registry is process-wide, so this test runs last.
    register_memory_provider_factory(MemoryKind::Cuda, [](const BufferView &, const ExecutionContext &) -> std::unique_ptr<ExternalMemoryProvider> { return nullptr; });
    auto p = create_pair();
    both(p, [&](Communicator &c, int) {
        for (std::size_t r = 0; r < 2; ++r) expect(advertises(c, r, MemoryBackendKind::CudaPinned), "CUDA not advertised");
        expect(c.capabilities().supports_memory_kind(MemoryKind::Cuda), "both ranks have CUDA");
        expect(c.capabilities().supports_memory_kind(MemoryKind::Host), "host always");
    });
    std::cout << "[PASS] device-memory advertisement\n";
}

void test_native_requirement()
{
    const auto T = setup(TransportMode::Tcp), A = setup(TransportMode::Auto), N = setup(TransportMode::Native);
    auto starts = [](const std::string &s, const char *prefix) { return s.rfind(prefix, 0) == 0; };
    for (const auto &[s0, s1] : {std::pair{N, T}, std::pair{T, N}, std::pair{N, A}, std::pair{A, N}, std::pair{N, N}})
    {
        auto p = create_pair(s0, s1);
        expect(!p.comm[0] && !p.comm[1], "a communicator was created although native is required and not offered");
        expect(starts(p.error[0], "unsupported:") && starts(p.error[1], "unsupported:"), "rank 0: " + p.error[0] + " rank 1: " + p.error[1]);
    }
    for (const auto &[s0, s1] : {std::pair{T, T}, std::pair{T, A}, std::pair{A, T}, std::pair{A, A}})
    {
        auto p = create_pair(s0, s1);
        both(p, [](Communicator &c, int) {
            for (std::size_t r = 0; r < 2; ++r)
                for (auto t : c.capabilities().for_rank(r).transports) expect(transport_kind_name(t) != "unknown", "a bootstrap marker reached the capabilities");
            wait_ok(c.barrier());
        });
    }
    std::cout << "[PASS] native requirement at creation\n";
}

void test_cuda_pointer_types()
{
    using namespace tbccl_bench::tensor;
    expect(cuda_buffer_type_problem(kCudaTypeDevice) == nullptr, "device memory");
    expect(cuda_buffer_type_problem(kCudaTypeManaged) == nullptr, "managed memory");
    expect(cuda_buffer_type_problem(kCudaTypeHost) != nullptr, "page-locked host memory accepted");
    expect(cuda_buffer_type_problem(kCudaTypeUnregistered) != nullptr, "ordinary host memory accepted");
    expect(cuda_buffer_type_problem(4) != nullptr, "a CUDA array accepted");
    std::cout << "[PASS] CUDA pointer types\n";
}

} // namespace

int main()
{
    try
    {
        test_cuda_pointer_types();
        test_native_requirement();
        test_shared_memory_reductions();
        test_device_memory_advertisement();
    }
    catch (const std::exception &e)
    {
        std::cerr << "[FAIL] " << e.what() << "\n";
        return 1;
    }
    std::cout << "[core_correctness_test] ALL TESTS PASSED\n";
    return 0;
}
