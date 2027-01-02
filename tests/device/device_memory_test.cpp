// Device buffers through the real Communicator: two ranks as two threads, over TCP and over the mock Verbs fabric (no device is opened).
// Ranks use CUDA buffers, or CUDA on one side and host memory on the other (the shape of a CUDA/Metal pair).
#include "../verbs/mock_native.hpp"

#include "device_scenarios.hpp"

#include "../../src/core/communicator_debug.hpp"
#include "../../src/transport/verbs/peer_session.hpp"

#include <boltccl/communicator.hpp>
#ifdef DEVQ_CUDA
#include <boltccl/cuda_support.hpp>
#endif

#include <atomic>
#include <chrono>
#include <thread>

using namespace verbs_test;
using boltccl::Communicator;
using boltccl::DataType;

namespace
{

#ifdef DEVQ_CUDA
const char *const kDevice = "cuda";
#else
const char *const kDevice = "metal";
#endif

struct Ranks
{
    MockDevice dev;
    std::unique_ptr<Communicator> comm[2];
    explicit Ranks(bool native)
    {
        // Control port P, data port P + 1000: both stay below the kernel's ephemeral range (32768), where another socket can hold them. No other test uses 22000-23999.
        static std::uint16_t port = 22000;
        port = static_cast<std::uint16_t>(port + 4);
        boltccl::CommunicatorOptions opts;
        opts.peers = {{"127.0.0.1", port}, {"127.0.0.1", static_cast<std::uint16_t>(port + 1)}};
        auto make = [&](int rank) {
            NativeSetup s;
            s.mode = native ? TransportMode::Native : TransportMode::Tcp;
            if (native) s.factory = std::make_shared<MockFactory>(dev, false);
            boltccl::CommunicatorOptions o = opts;
            o.rank = static_cast<std::size_t>(rank);
            g_native_setup_override = &s;
            try
            {
                comm[rank] = Communicator::create(o);
            }
            catch (const std::exception &e)
            {
                std::fprintf(stderr, "create rank %d: %s\n", rank, e.what());
            }
            g_native_setup_override = nullptr;
        };
        std::thread t(make, 1);
        make(0);
        t.join();
    }
    bool ok() const { return comm[0] && comm[1]; }
};

void scenarios(bool native, const std::string &m0, const std::string &m1)
{
    Ranks ranks(native);
    INV(ranks.ok());
    if (!ranks.ok()) return;
    INV((boltccl::detail::debug_native_link(*ranks.comm[0], 1) != nullptr) == native);
    devq::Options opt[2];
    opt[0].memory = m0;
    opt[1].memory = m1;
    for (auto &o : opt)
    {
        o.reduce_types = {DataType::Float32, DataType::Int32, DataType::Float16};
        if (m0 == "cuda" && m1 == "cuda") o.reduce_types.push_back(DataType::BFloat16);
        if (m0 == "metal" || m1 == "metal") o.reduce_types = {DataType::Float32, DataType::Int32};
    }
    for (const char *name : {"p2p", "duplex", "allreduce", "gather_bcast"})
    {
        auto run = [&](int rank) {
            devq::Run r{*ranks.comm[rank], rank, opt[rank]};
            devq::run_scenario(name, r);
            INV(r.failures == 0);
        };
        std::thread t(run, 1);
        run(0);
        t.join();
        if (ranks.comm[0]->failed() || ranks.comm[1]->failed()) break;
    }
}

void test_tcp_both_device() { scenarios(false, kDevice, kDevice); }
void test_native_both_device() { scenarios(true, kDevice, kDevice); }
void test_native_device_root_host_peer() { scenarios(true, kDevice, "host"); }
void test_native_host_root_device_peer() { scenarios(true, "host", kDevice); }

#ifdef DEVQ_CUDA
// CUDA managed memory (what MLX arrays are on CUDA) goes through the same provider.
void test_native_managed_memory() { scenarios(true, "cuda-managed", "host"); }

void test_wrong_pointer_is_rejected()
{
    Ranks ranks(true);
    INV(ranks.ok());
    if (!ranks.ok()) return;
    auto buf = devq::make_buffer("cuda", 64);
    std::vector<std::uint8_t> host(64);
    auto wrong_ordinal = buf->view(64);
    wrong_ordinal.device_ordinal = 1;
    boltccl::BufferView not_device{boltccl::MemoryKind::Cuda, host.data(), 64, 0};
    for (const auto &view : {wrong_ordinal, not_device})
    {
        bool rejected = false;
        try
        {
            boltccl::Work w = ranks.comm[0]->send(view, 64, DataType::UInt8, 1);
            if (!w.wait_for(std::chrono::seconds(2))) ranks.comm[0]->abort("accepted a bad buffer"); // fail, do not hang
        }
        catch (const boltccl::Error &e)
        {
            rejected = e.code() == boltccl::ErrorCode::InvalidArgument;
        }
        INV(rejected);
        INV(!ranks.comm[0]->failed()); // nothing was accepted
    }
}

// Abort while the device copy is still waiting for its producer: the Work must not end before BoltCCL has stopped reading the buffer.
void test_abort_during_device_copy()
{
    Ranks ranks(true);
    INV(ranks.ok());
    if (!ranks.ok()) return;
    const std::size_t n = 1 << 20;
    auto buf = devq::make_buffer("cuda", n);
    std::vector<std::uint8_t> host(n);
    buf->fill(DataType::UInt8, n, 1, devq::kByteMod, 300);
    // With the receive posted, the send gets past its frame header and is inside the device copy when it is aborted.
    boltccl::Work peer = ranks.comm[1]->recv({boltccl::MemoryKind::Host, host.data(), n, 0}, n, DataType::UInt8, 0);
    boltccl::Work w = ranks.comm[0]->send(buf->view(n), n, DataType::UInt8, 1, buf->context());
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    ranks.comm[0]->abort("test");
    w.wait();
    INV(w.has_error() && w.error_code() == boltccl::ErrorCode::Aborted);
    INV(buf->producer_done());
    INV(ranks.comm[0]->failed());
    peer.wait();
    INV(peer.has_error());
}

void test_failed_staging_allocation()
{
    Ranks ranks(true);
    INV(ranks.ok());
    if (!ranks.ok()) return;
    const std::size_t n = 1 << 20;
    auto buf = devq::make_buffer("cuda", n);
    std::vector<std::uint8_t> host(n);
    buf->fill(DataType::UInt8, 4096, 1, devq::kByteMod, 0);
    // The first transfer creates this communicator's staging resources; the next, larger one must grow them and cannot.
    auto a = ranks.comm[0]->recv(buf->view(4096), 4096, DataType::UInt8, 1, buf->context());
    auto b = ranks.comm[1]->send({boltccl::MemoryKind::Host, host.data(), 4096, 0}, 4096, DataType::UInt8, 0);
    a.wait();
    b.wait();
    INV(!a.has_error() && !b.has_error());
    boltccl::cuda_staging_test_fail_next_pinned_growth(*ranks.comm[0]);
    auto c = ranks.comm[0]->recv(buf->view(n), n, DataType::UInt8, 1, buf->context());
    auto d = ranks.comm[1]->send({boltccl::MemoryKind::Host, host.data(), n, 0}, n, DataType::UInt8, 0);
    c.wait();
    d.wait();
    INV(c.has_error() && c.error_code() == boltccl::ErrorCode::DeviceError);
    INV(ranks.comm[0]->failed());
}

// The pinned block holds one staging chunk (32 MiB by default), however large the payload.
void test_staging_is_bounded()
{
    Ranks ranks(true);
    INV(ranks.ok());
    if (!ranks.ok()) return;
    const std::size_t n = (80u << 20) + 7, cap = 32u << 20;
    auto buf = devq::make_buffer("cuda", n);
    std::vector<std::uint8_t> host(n);
    buf->fill(DataType::UInt8, n, 2, devq::kByteMod, 0);
    auto a = ranks.comm[0]->send(buf->view(n), n, DataType::UInt8, 1, buf->context());
    auto b = ranks.comm[1]->recv({boltccl::MemoryKind::Host, host.data(), n, 0}, n, DataType::UInt8, 0);
    a.wait();
    b.wait();
    INV(!a.has_error() && !b.has_error());
    std::size_t bad = 0;
    for (std::size_t i = 0; i < n; ++i) bad += host[i] != devq::pattern(i, 2, devq::kByteMod);
    INV(bad == 0);
    boltccl::CudaStagingStats stats;
    INV(boltccl::cuda_staging_stats(*ranks.comm[0], stats));
    const char *chunk = std::getenv("BOLTCCL_STAGED_CHUNK_BYTES");
    const std::size_t limit = chunk ? std::strtoull(chunk, nullptr, 10) : cap;
    INV(stats.pinned_peak_capacity == (limit < n ? limit : n));
}
#endif

} // namespace

int main(int argc, char **argv)
{
#ifdef DEVQ_CUDA
    boltccl::register_cuda_support();
#endif
    const Test tests[] = {
        {"tcp_both_device", test_tcp_both_device},
        {"native_both_device", test_native_both_device},
        {"native_device_root_host_peer", test_native_device_root_host_peer},
        {"native_host_root_device_peer", test_native_host_root_device_peer},
#ifdef DEVQ_CUDA
        {"native_managed_memory", test_native_managed_memory},
        {"wrong_pointer_is_rejected", test_wrong_pointer_is_rejected},
        {"abort_during_device_copy", test_abort_during_device_copy},
        {"failed_staging_allocation", test_failed_staging_allocation},
        {"staging_is_bounded", test_staging_is_bounded},
#endif
    };
    return run_tests(tests, sizeof tests / sizeof tests[0], argc, argv);
}
