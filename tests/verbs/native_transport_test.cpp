// Native transport in the real Communicator: selection, bootstrap, collectives, failure and teardown. Two ranks run as two threads over
// loopback TCP (control and bootstrap) and the mock Verbs fabric (data) behind the injectable NativeFactory. No Verbs stack is used.
#include "mock_native.hpp"

#include "../../src/core/communicator_debug.hpp"
#include "../../src/transport/verbs/bootstrap.hpp"
#include "../../src/transport/verbs/peer_session.hpp"

#include <boltccl/communicator.hpp>
#include <boltccl/tcp.hpp>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <unistd.h>
#include <thread>

using namespace verbs_test;
using boltccl::BufferView;
using boltccl::Communicator;
using boltccl::DataType;
using boltccl::MemoryKind;

namespace
{

NativeSetup setup_for(TransportMode mode, MockDevice *dev, bool failing_open = false)
{
    NativeSetup s;
    s.mode = mode;
    if (dev != nullptr) s.factory = std::make_shared<MockFactory>(*dev, failing_open);
    return s;
}

// BCCL-7I: a rank whose endpoints report this receive ring (a Linux rank; the default endpoint reports "not applicable", as the Apple provider does).
NativeSetup setup_ring(TransportMode mode, MockDevice &dev, std::uint32_t ring, std::uint32_t slot_bytes = 4096)
{
    NativeSetup s;
    s.mode = mode;
    s.factory = std::make_shared<MockFactory>(dev, false, ring, true);
    s.link.slot_bytes = slot_bytes;
    return s;
}

std::uint16_t next_port()
{
    // Control port P, data port P + 1000. The run takes about 160 steps of 4, so it stays below 32768 (the start of the kernel's ephemeral range, where a socket
    // of any other test or process can hold a port) for the data ports too; from 31200 the last ones crossed it and collided intermittently ("Address already in use").
    static std::uint16_t port = 30600;
    port = static_cast<std::uint16_t>(port + 4);
    return port;
}

struct Ranks
{
    std::unique_ptr<Communicator> comm[2];
    std::string error[2];

    Ranks(const NativeSetup &s0, const NativeSetup &s1, int timeout_ms = 5000)
    {
        const std::uint16_t port = next_port();
        boltccl::CommunicatorOptions opts;
        opts.peers = {{"127.0.0.1", port}, {"127.0.0.1", static_cast<std::uint16_t>(port + 1)}};
        opts.bootstrap_timeout = std::chrono::milliseconds(timeout_ms);
        auto make = [&](int rank, const NativeSetup &s) {
            boltccl::CommunicatorOptions o = opts;
            o.rank = static_cast<std::size_t>(rank);
            g_native_setup_override = &s;
            try
            {
                comm[rank] = Communicator::create(o);
            }
            catch (const std::exception &e)
            {
                error[rank] = e.what();
            }
            g_native_setup_override = nullptr;
        };
        std::thread t([&] { make(1, s1); });
        make(0, s0);
        t.join();
    }
    bool ok() const { return comm[0] && comm[1]; }
    // On a failed creation the reason of each rank goes to the log of the test (a flaky creation must be explicable).
    void explain() const
    {
        if (!ok()) std::fprintf(stderr, "  Ranks: creation failed: rank 0 '%s' | rank 1 '%s'\n", error[0].c_str(), error[1].c_str());
    }
    bool native(int r) const { return comm[r] && boltccl::detail::debug_native_link(*comm[r], r == 0 ? 1 : 0) != nullptr; }
    template <class F>
    void both(F f)
    {
        std::thread t([&] { f(*comm[1], 1); });
        f(*comm[0], 0);
        t.join();
    }
};

bool wait_ok(boltccl::Work w)
{
    w.wait();
    if (w.has_error()) std::fprintf(stderr, "work error: %s\n", w.error().c_str());
    return !w.has_error();
}

BufferView view(std::vector<std::uint8_t> &v) { return BufferView{MemoryKind::Host, v.data(), v.size(), 0}; }

bool starts_with(const std::string &s, const char *prefix) { return s.rfind(prefix, 0) == 0; }

template <class F>
bool eventually(F f, int ms = 3000)
{
    for (int i = 0; i < ms; ++i)
    {
        if (f()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return f();
}

// ----- selection -------------------------------------------------------------------------------------------------------------

void test_mode_matrix()
{
    MockDevice dev;
    const auto T = setup_for(TransportMode::Tcp, nullptr);
    const auto A = setup_for(TransportMode::Auto, &dev);
    const auto N = setup_for(TransportMode::Native, &dev);
    struct Case
    {
        NativeSetup s0, s1;
        bool native;
    };
    for (const Case &c : {Case{T, T, false}, Case{A, A, true}, Case{N, N, true}, Case{A, N, true}, Case{N, A, true}, Case{A, T, false}, Case{T, A, false}})
    {
        Ranks r(c.s0, c.s1);
        INV(r.ok());
        if (!r.ok()) continue;
        INV(r.native(0) == c.native && r.native(1) == c.native);
        // The "native required" bootstrap marker is not a transport and must not reach the application.
        for (int of : {0, 1})
            for (int rank = 0; rank < 2; ++rank)
                for (auto t : r.comm[of]->capabilities().for_rank(static_cast<std::size_t>(rank)).transports) INV(boltccl::transport_kind_name(t) != "unknown");
        INV((r.comm[0]->capabilities().negotiation().transport == boltccl::TransportKind::Rdma) == c.native);
        r.both([](Communicator &com, int rank) {
            std::vector<std::uint8_t> a = pattern(5000, rank == 0 ? 1 : 2);
            INV(wait_ok(com.broadcast(view(a), 0)));
            INV(a == pattern(5000, 1));
        });
    }
    INV(eventually([&] { return dev.fab.region_count() == 0 && dev.endpoints_alive == 0; }));
    // Native required against a TCP rank: both fail at creation.
    for (int native_rank : {0, 1})
    {
        Ranks r(native_rank == 0 ? N : T, native_rank == 1 ? N : T);
        INV(!r.comm[0] && !r.comm[1]);
        INV(starts_with(r.error[0], "unsupported:") && starts_with(r.error[1], "unsupported:"));
    }
}

void test_refusal_and_fallback()
{
    MockDevice dev;
    const auto A = setup_for(TransportMode::Auto, &dev);
    const auto N = setup_for(TransportMode::Native, &dev);
    const auto A_noopen = setup_for(TransportMode::Auto, &dev, true);
    const auto A_nofactory = setup_for(TransportMode::Auto, nullptr);
    const auto N_nofactory = setup_for(TransportMode::Native, nullptr);
    auto expect_tcp = [](const NativeSetup &s0, const NativeSetup &s1) {
        Ranks r(s0, s1);
        INV(r.ok());
        if (!r.ok()) return;
        INV(!r.native(0) && !r.native(1));
        r.both([](Communicator &com, int) { INV(wait_ok(com.barrier())); });
    };
    auto expect_both_fail = [](const NativeSetup &s0, const NativeSetup &s1) {
        Ranks r(s0, s1);
        INV(!r.comm[0] && !r.comm[1]);
        INV(starts_with(r.error[0], "unsupported:") && starts_with(r.error[1], "unsupported:"));
    };
    expect_tcp(A, A_noopen);
    expect_tcp(A_noopen, A);
    expect_tcp(A, A_nofactory);
    expect_both_fail(N, A_noopen);
    expect_both_fail(A_noopen, N);
    expect_both_fail(N_nofactory, A);
    dev.fail_connect = true;
    expect_tcp(A, A);
    expect_both_fail(N, N);
    dev.fail_connect = false;
    NativeSetup slow = A;
    slow.link.heartbeat_interval_ms = 4000; // more than half the peer's 5000 ms timeout
    expect_tcp(A, slow);
    INV(eventually([&] { return dev.fab.region_count() == 0 && dev.endpoints_alive == 0; }));
}

void test_environment()
{
    auto parse_fails = [](const char *name, const char *value) {
        setenv("BOLTCCL_TRANSPORT", "auto", 1);
        setenv(name, value, 1);
        bool threw = false;
        try
        {
            (void)native_setup_from_environment();
        }
        catch (const boltccl::Error &e)
        {
            threw = e.code() == boltccl::ErrorCode::InvalidArgument;
        }
        unsetenv(name);
        unsetenv("BOLTCCL_TRANSPORT");
        return threw;
    };
    INV(native_setup_from_environment().mode == TransportMode::Tcp);
    INV(parse_fails("BOLTCCL_TRANSPORT", "verbs"));
    INV(parse_fails("BOLTCCL_VERBS_HEARTBEAT_MS", "1s"));
    INV(parse_fails("BOLTCCL_VERBS_PEER_TIMEOUT_MS", "5"));
    INV(parse_fails("BOLTCCL_VERBS_GID_INDEX", "-1"));
    setenv("BOLTCCL_TRANSPORT", "native", 1);
    setenv("BOLTCCL_VERBS_DEVICE", "tbrdma0", 1);
    const NativeSetup s = native_setup_from_environment();
    INV(s.mode == TransportMode::Native && s.device.device_name == "tbrdma0" && s.device.gid_index == -1);
    INV(s.link.heartbeat_interval_ms == 1000 && s.link.failure_threshold_ms == 5000 && s.link.no_progress_timeout_ms == 10000);
    unsetenv("BOLTCCL_TRANSPORT");
    unsetenv("BOLTCCL_VERBS_DEVICE");
    // The poll thread's timer slack: off unless set, passed into the link settings, bounded.
    setenv("BOLTCCL_TRANSPORT", "auto", 1);
    unsetenv("BOLTCCL_VERBS_TIMER_SLACK_NS");
    INV(native_setup_from_environment().link.poll_timer_slack_ns == 0);
    setenv("BOLTCCL_VERBS_TIMER_SLACK_NS", "1", 1);
    INV(native_setup_from_environment().link.poll_timer_slack_ns == 1);
    unsetenv("BOLTCCL_VERBS_TIMER_SLACK_NS");
    unsetenv("BOLTCCL_TRANSPORT");
    INV(parse_fails("BOLTCCL_VERBS_TIMER_SLACK_NS", "1000001"));
    INV(parse_fails("BOLTCCL_VERBS_TIMER_SLACK_NS", "-1"));
    // The combined framed receive: on unless set to 0.
    setenv("BOLTCCL_TRANSPORT", "auto", 1);
    unsetenv("BOLTCCL_VERBS_COMBINED_FRAMED_RECV");
    INV(native_setup_from_environment().link.combined_framed_recv);
    setenv("BOLTCCL_VERBS_COMBINED_FRAMED_RECV", "0", 1);
    INV(!native_setup_from_environment().link.combined_framed_recv);
    setenv("BOLTCCL_VERBS_COMBINED_FRAMED_RECV", "1", 1);
    INV(native_setup_from_environment().link.combined_framed_recv);
    unsetenv("BOLTCCL_VERBS_COMBINED_FRAMED_RECV");
    unsetenv("BOLTCCL_TRANSPORT");
    INV(parse_fails("BOLTCCL_VERBS_COMBINED_FRAMED_RECV", "2"));
    // The idle policy of the polling thread: Timed (0) unless set, Spin (1) and Adaptive (2) are opt-in; the spin budget is bounded.
    setenv("BOLTCCL_TRANSPORT", "native", 1); // explicit native keeps the legacy parse defaults (explicit auto takes the shipped profile)
    unsetenv("BOLTCCL_VERBS_IDLE_POLICY");
    unsetenv("BOLTCCL_VERBS_SPIN_US");
    INV(native_setup_from_environment().link.idle_policy == LinkConfig::IdlePolicy::Timed && native_setup_from_environment().link.spin_budget_us == 200);
    setenv("BOLTCCL_VERBS_IDLE_POLICY", "1", 1);
    INV(native_setup_from_environment().link.idle_policy == LinkConfig::IdlePolicy::Spin);
    setenv("BOLTCCL_VERBS_IDLE_POLICY", "2", 1);
    setenv("BOLTCCL_VERBS_SPIN_US", "50", 1);
    INV(native_setup_from_environment().link.idle_policy == LinkConfig::IdlePolicy::Adaptive && native_setup_from_environment().link.spin_budget_us == 50);
    unsetenv("BOLTCCL_VERBS_IDLE_POLICY");
    unsetenv("BOLTCCL_VERBS_SPIN_US");
    unsetenv("BOLTCCL_TRANSPORT");
    INV(parse_fails("BOLTCCL_VERBS_IDLE_POLICY", "4"));
    // BCCL-6D: Events (3) is opt-in with a bounded sleep, and refused with the hub, where it was not qualified
    setenv("BOLTCCL_TRANSPORT", "auto", 1);
    setenv("BOLTCCL_VERBS_IDLE_POLICY", "3", 1);
    unsetenv("BOLTCCL_VERBS_EVENT_TIMEOUT_US");
    INV(native_setup_from_environment().link.idle_policy == LinkConfig::IdlePolicy::Events && native_setup_from_environment().link.event_timeout_us == 1000);
    setenv("BOLTCCL_VERBS_EVENT_TIMEOUT_US", "5000", 1);
    INV(native_setup_from_environment().link.event_timeout_us == 5000);
    unsetenv("BOLTCCL_VERBS_EVENT_TIMEOUT_US");
    INV(parse_fails("BOLTCCL_NATIVE_MULTI", "1"));          // with BOLTCCL_VERBS_IDLE_POLICY=3 still set
    unsetenv("BOLTCCL_VERBS_IDLE_POLICY");
    unsetenv("BOLTCCL_TRANSPORT");
    INV(parse_fails("BOLTCCL_VERBS_EVENT_TIMEOUT_US", "99"));
    INV(parse_fails("BOLTCCL_VERBS_EVENT_TIMEOUT_US", "100001"));
    INV(parse_fails("BOLTCCL_VERBS_SPIN_US", "0"));
    INV(parse_fails("BOLTCCL_VERBS_SPIN_US", "100001"));
    // The polling thread's CPU list (diagnostic): empty unless set; ranges and lists; malformed values refused.
    setenv("BOLTCCL_TRANSPORT", "auto", 1);
    unsetenv("BOLTCCL_VERBS_LINK_CPUS");
    INV(native_setup_from_environment().link.poll_cpus.empty());
    setenv("BOLTCCL_VERBS_LINK_CPUS", "16-18,3", 1);
    INV((native_setup_from_environment().link.poll_cpus == std::vector<int>{16, 17, 18, 3}));
    unsetenv("BOLTCCL_VERBS_LINK_CPUS");
    unsetenv("BOLTCCL_TRANSPORT");
    for (const char *bad : {"a", "3-", "-3", "5-2", "1,,2", "1024", "1,"}) INV(parse_fails("BOLTCCL_VERBS_LINK_CPUS", bad));
    // The slot size: 4096 unless set to one of the four allowed values.
    setenv("BOLTCCL_TRANSPORT", "native", 1);
    unsetenv("BOLTCCL_VERBS_SLOT_BYTES");
    INV(native_setup_from_environment().link.slot_bytes == 4096);
    for (const char *v : {"4096", "16384", "65536", "131072"})
    {
        setenv("BOLTCCL_VERBS_SLOT_BYTES", v, 1);
        INV(native_setup_from_environment().link.slot_bytes == std::strtoul(v, nullptr, 10));
    }
    unsetenv("BOLTCCL_VERBS_SLOT_BYTES");
    unsetenv("BOLTCCL_TRANSPORT");
    for (const char *v : {"8192", "4095", "262144", "16k"}) INV(parse_fails("BOLTCCL_VERBS_SLOT_BYTES", v));
}

// A peer that is stuck while opening its device: the other rank gives up at the bootstrap deadline, in auto mode too.
void test_slow_peer_is_bounded()
{
    MockDevice dev;
    const auto A = setup_for(TransportMode::Auto, &dev);
    dev.second_open_delay_ms = 2500;
    const auto start = std::chrono::steady_clock::now();
    Ranks r(A, A, 1000);
    INV(!r.comm[0] && !r.comm[1]);
    INV(starts_with(r.error[0], "transport_error:") || starts_with(r.error[1], "transport_error:"));
    INV(std::chrono::steady_clock::now() - start < std::chrono::milliseconds(6000));
    INV(eventually([&] { return dev.fab.region_count() == 0 && dev.endpoints_alive == 0; }));
}

// ----- traffic ----------------------------------------------------------------------------------------------------------------

void collectives_and_p2p(bool combined, std::uint32_t slot = 4096)
{
    MockDevice dev;
    auto N = setup_for(TransportMode::Native, &dev);
    N.link.combined_framed_recv = combined;
    N.link.slot_bytes = slot;
    Ranks r(N, N);
    INV(r.ok());
    if (!r.ok()) return;
    r.both([](Communicator &com, int rank) {
        for (std::size_t bytes : {std::size_t{1}, std::size_t{4064}, std::size_t{4065}, std::size_t{300000}})
        {
            std::vector<std::uint8_t> b = pattern(bytes, rank == 1 ? 3 : 4);
            INV(wait_ok(com.broadcast(view(b), 1)));
            INV(b == pattern(bytes, 3));
            std::vector<std::uint8_t> in = pattern(bytes, 10 + rank), out0(bytes), out1(bytes);
            INV(wait_ok(com.all_gather(view(in), {view(out0), view(out1)})));
            INV(out0 == pattern(bytes, 10) && out1 == pattern(bytes, 11));
        }
        std::vector<float> f(100000, rank == 0 ? 1.0f : 2.0f);
        BufferView fv{MemoryKind::Host, f.data(), f.size() * sizeof(float), 0};
        INV(wait_ok(com.all_reduce(fv, fv, f.size(), DataType::Float32, boltccl::ReduceOp::Sum)));
        INV(f.front() == 3.0f && f.back() == 3.0f);
        INV(wait_ok(com.barrier()));
    });
    // P2P and collectives in flight together, posted in opposite orders on the two ranks, several of each.
    r.both([](Communicator &com, int rank) {
        const std::size_t peer = rank == 0 ? 1 : 0, bytes = 120000;
        std::vector<std::vector<std::uint8_t>> tx, rx, coll;
        for (unsigned i = 0; i < 4; ++i)
        {
            tx.push_back(pattern(bytes, 20 + 2 * i + rank));
            rx.emplace_back(bytes);
            coll.push_back(pattern(bytes, rank == 0 ? 40 + i : 99));
        }
        std::vector<boltccl::Work> works;
        auto p2p = [&] {
            for (unsigned i = 0; i < 4; ++i)
            {
                works.push_back(com.send(view(tx[i]), bytes, DataType::UInt8, peer));
                works.push_back(com.recv(view(rx[i]), bytes, DataType::UInt8, peer));
            }
        };
        auto collectives = [&] {
            for (unsigned i = 0; i < 4; ++i) works.push_back(com.broadcast(view(coll[i]), 0));
        };
        if (rank == 0)
        {
            p2p();
            collectives();
        }
        else
        {
            collectives();
            p2p();
        }
        for (auto &w : works) INV(wait_ok(w));
        for (unsigned i = 0; i < 4; ++i)
        {
            INV(rx[i] == pattern(bytes, 20 + 2 * i + (1 - rank)));
            INV(coll[i] == pattern(bytes, 40 + i));
        }
    });
    INV(!r.comm[0]->failed() && !r.comm[1]->failed());
    // One blocking send keeps many physical work requests outstanding.
    INV(dev.most_sends_outstanding > 1);
    const FabricStats fs = dev.fab.stats();
    INV(fs.dropped_no_recv == 0 && fs.len_errors == 0);
}

void test_collectives_and_p2p()
{
    collectives_and_p2p(false);
    collectives_and_p2p(true);
    collectives_and_p2p(false, 16384);
    collectives_and_p2p(true, 131072);
}

// The combined framed receive is a setting of one side. With it on one rank, on both or on neither: traffic of both directions is intact,
// and a p2p size mismatch ends the communicator the same way (same error code and text at the receiver, both ranks failed, buffer untouched).
void test_framed_receive_switch_pairings()
{
    struct Outcome
    {
        std::string recv_error;
        boltccl::ErrorCode recv_code;
        bool send_failed, failed0, failed1;
    };
    std::vector<Outcome> outcomes;
    for (unsigned pairing = 0; pairing < 4; ++pairing)
        for (const int receiver : {0, 1})
        {
            MockDevice dev;
            auto N0 = setup_for(TransportMode::Native, &dev), N1 = N0;
            N0.link.combined_framed_recv = (pairing & 1) != 0;
            N1.link.combined_framed_recv = (pairing & 2) != 0;
            Ranks r(N0, N1);
            INV(r.ok());
            if (!r.ok()) return;
            r.both([](Communicator &com, int rank) {
                const std::size_t peer = rank == 0 ? 1 : 0;
                for (std::size_t n : {std::size_t{1}, std::size_t{4065}, std::size_t{300000}})
                {
                    std::vector<std::uint8_t> out = pattern(n, 60 + rank), in(n);
                    auto rw = com.recv(view(in), n, DataType::UInt8, peer);
                    auto sw = com.send(view(out), n, DataType::UInt8, peer);
                    INV(wait_ok(rw) && wait_ok(sw));
                    INV(in == pattern(n, 60 + static_cast<unsigned>(peer)));
                }
                INV(wait_ok(com.barrier()));
            });
            const int sender = 1 - receiver;
            std::vector<std::uint8_t> a = pattern(100000, 1), b(50000, 0xa5);
            auto ws = r.comm[sender]->send(view(a), a.size(), DataType::UInt8, static_cast<std::size_t>(receiver));
            auto wr = r.comm[receiver]->recv(view(b), b.size(), DataType::UInt8, static_cast<std::size_t>(sender));
            wr.wait();
            ws.wait();
            INV(b == std::vector<std::uint8_t>(50000, 0xa5));
            INV(eventually([&] { return r.comm[0]->failed() && r.comm[1]->failed(); }));
            INV(r.comm[sender]->abort_reason().find(wr.error()) != std::string::npos);
            outcomes.push_back({wr.error(), wr.error_code(), ws.has_error(), r.comm[0]->failed(), r.comm[1]->failed()});
        }
    for (const Outcome &o : outcomes)
    {
        INV(o.recv_error == outcomes.front().recv_error && o.recv_code == outcomes.front().recv_code);
        INV(o.recv_code == boltccl::ErrorCode::ProtocolMismatch && o.failed0 && o.failed1);
    }
    std::size_t send_failures = 0;
    for (const Outcome &o : outcomes) send_failures += o.send_failed;
    std::printf("    pairings: send Work failed in %zu of %zu; receiver: %s\n", send_failures, outcomes.size(), outcomes.front().recv_error.c_str());
}

// Ranks with different slot sizes never reach the native transport. BCCL-7R: when either rank configured a multi-frame slot size, Auto mode raises the explicit error on both ranks
// too (no quiet change of transport); two ranks that both use the 4096-byte slots are unaffected (see test_ring_admission_leaves_4k_alone); native fails both as before.
void test_slot_size_mismatch()
{
    MockDevice dev;
    auto A = setup_for(TransportMode::Auto, &dev), A16 = A;
    A16.link.slot_bytes = 16384;
    {
        Ranks r(A, A16);
        INV(!r.ok());
        for (const std::string &e : r.error) INV(starts_with(e, "unsupported:") && e.find("slot sizes differ") != std::string::npos);
        INV(!r.native(0) && !r.native(1));
    }
    auto N = setup_for(TransportMode::Native, &dev), N16 = N;
    N16.link.slot_bytes = 16384;
    Ranks r(N, N16);
    INV(!r.ok());
    for (const std::string &e : r.error) INV(starts_with(e, "unsupported:") && e.find("slot sizes differ") != std::string::npos);
}

// ----- BCCL-7I: receive-ring admission ------------------------------------------------------------------------------------------

constexpr std::uint32_t kRingUnknown = boltccl::detail::verbs::kRxRingUnknown;
constexpr std::uint32_t kRingNa = boltccl::detail::verbs::kRxRingNotApplicable;

// No receive was posted and no message (so no credit advert) was sent on either queue pair of the device.
bool nothing_posted(MockDevice &dev)
{
    if (dev.qa == nullptr || dev.qb == nullptr) return false;
    return dev.qa->recv_post_calls() == 0 && dev.qb->recv_post_calls() == 0 && dev.qa->send_post_calls() == 0 && dev.qb->send_post_calls() == 0;
}

bool contains(const std::string &s, const std::string &part) { return s.find(part) != std::string::npos; }

// Forced native on both ranks: a Linux rank with `ring` and a peer that is not applicable (the Mac side, as seen by the Linux rank).
void test_ring_admission_refusal()
{
    const std::string need = "16384 byte slots need 160 ring descriptors for 32 messages";
    struct Case
    {
        std::uint32_t ring;
        const char *tail;
    };
    for (const Case &c : {Case{32, "; device has 32"}, Case{159, "; device has 159"}, Case{kRingUnknown, "; size not published"}})
        for (int linux_rank : {0, 1})
        {
            MockDevice dev;
            const auto L = setup_ring(TransportMode::Native, dev, c.ring, 16384), M = setup_ring(TransportMode::Native, dev, kRingNa, 16384);
            Ranks r(linux_rank == 0 ? L : M, linux_rank == 1 ? L : M);
            INV(!r.comm[0] && !r.comm[1]);
            // Both ranks raise the explicit error and both see the reason: the refusing rank's own text, the peer's with its rank in front.
            for (const std::string &e : r.error) INV(starts_with(e, "unsupported:") && contains(e, need + c.tail));
            INV(nothing_posted(dev)); // before any receive and any credit advert
            INV(eventually([&] { return dev.fab.region_count() == 0 && dev.endpoints_alive == 0; }));
            INV(L.link.slot_bytes == 16384 && L.link.recv_data_slots == 28 && L.link.recv_ctl_slots == 4); // never reduced to fit
        }
}

// BCCL-7R: a ring-admission refusal is an explicit error in Auto mode too, on both ranks. A configured multi-frame slot size is never answered by a quiet change of transport.
void test_ring_admission_auto_refuses_explicitly()
{
    MockDevice dev;
    const auto L = setup_ring(TransportMode::Auto, dev, 32, 16384), M = setup_ring(TransportMode::Auto, dev, kRingNa, 16384);
    for (int linux_rank : {0, 1})
    {
        Ranks r(linux_rank == 0 ? L : M, linux_rank == 1 ? L : M);
        INV(!r.comm[0] && !r.comm[1]); // no communicator on TCP: nothing was substituted
        for (const std::string &e : r.error) INV(starts_with(e, "unsupported:") && contains(e, "device has 32"));
        INV(eventually([&] { return dev.fab.region_count() == 0 && dev.endpoints_alive == 0; }));
    }
    INV(nothing_posted(dev));
    // Auto against forced native: the forced rank fails with the explicit error, the Auto rank fails with it too (a forced peer is not a fallback).
    const auto N = setup_ring(TransportMode::Native, dev, kRingNa, 16384);
    Ranks r(setup_ring(TransportMode::Auto, dev, kRingUnknown, 16384), N);
    INV(!r.comm[0] && !r.comm[1]);
    for (const std::string &e : r.error) INV(starts_with(e, "unsupported:") && contains(e, "size not published"));
}

// BCCL-7R: the experimental slot-size variable cannot bypass the admission. The setup is built by the real environment parser (BOLTCCL_VERBS_SLOT_BYTES and BOLTCCL_TRANSPORT),
// only the factory is replaced by the mock; a ring that cannot hold the window refuses every multi-frame size in both modes, and an admitting ring admits 16 KiB only.
void test_ring_admission_cannot_be_bypassed_by_the_slot_variable()
{
    struct Env
    {
        explicit Env(const char *transport, const char *slot) { setenv("BOLTCCL_TRANSPORT", transport, 1); setenv("BOLTCCL_VERBS_SLOT_BYTES", slot, 1); }
        ~Env() { unsetenv("BOLTCCL_TRANSPORT"); unsetenv("BOLTCCL_VERBS_SLOT_BYTES"); }
    };
    for (const char *transport : {"native", "auto"})
        for (const char *slot : {"16384", "65536", "131072"})
            for (std::uint32_t ring : {32u, 159u, 160u, kRingUnknown})
            {
                if (std::string(slot) == "16384" && ring == 160) continue; // the one admitted combination, below
                Env env(transport, slot);
                MockDevice dev;
                NativeSetup L = native_setup_from_environment(), M = native_setup_from_environment();
                L.factory = std::make_shared<MockFactory>(dev, false, ring, true);
                M.factory = std::make_shared<MockFactory>(dev, false, kRingNa, true);
                Ranks r(L, M);
                INV(!r.comm[0] && !r.comm[1]);
                for (const std::string &e : r.error) INV(starts_with(e, "unsupported:") && contains(e, "ring descriptors for"));
                INV(nothing_posted(dev));
            }
    {
        Env env("auto", "16384");
        MockDevice dev;
        NativeSetup L = native_setup_from_environment(), M = native_setup_from_environment();
        L.factory = std::make_shared<MockFactory>(dev, false, 160, true);
        M.factory = std::make_shared<MockFactory>(dev, false, kRingNa, true);
        Ranks r(L, M);
        INV(r.ok());
        if (r.ok()) INV(r.native(0) && r.native(1));
    }
}

// The "open" link report records the capacities the queue pair actually granted and what the configured slots need of them (16 KiB, window 32 = 28 data + 4 control, ring 160): the evidence of the 16 KiB
// hardware validation. The Linux rank reports its ring size; the peer without a Linux ring reports "not applicable"; both report the same requirement.
void test_open_report_records_granted_capacities()
{
    const std::string prefix = (std::filesystem::temp_directory_path() / ("boltccl-open-caps-test-" + std::to_string(static_cast<long>(::getpid())))).string();
    const std::string path = prefix + "." + std::to_string(static_cast<long>(::getpid()));
    std::filesystem::remove(path);
    {
        MockDevice dev;
        dev.frame_depth_evidence = true;   // a frame-counting platform: raw requests are depth x 4 frames, the grant is 8 more
        auto L = setup_ring(TransportMode::Native, dev, 160, 16384), M = setup_ring(TransportMode::Native, dev, kRingNa, 16384);
        L.link.report_prefix = prefix;
        M.link.report_prefix = prefix;
        Ranks r(L, M);
        INV(r.ok());
        if (!r.ok()) return;
        INV(r.native(0) && r.native(1));
    }
    std::ifstream in(path);
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::filesystem::remove(path);
    std::size_t opens = 0, at = 0;
    while ((at = text.find("{\"event\":\"open\"", at)) != std::string::npos) { ++opens; ++at; }
    INV(opens == 2);
    for (const char *want : {"\"slot_bytes\":16384,\"frames_per_msg\":4,", "\"recv_data_slots\":28,\"recv_ctl_slots\":4,", "\"qp_max_send_wr\":256,\"qp_max_recv_wr\":256,", "\"ring_required\":160"})
        INV(text.find(want) != std::string::npos);
    // raw depths in the provider's unit: send_slots (default) x 4 requested, 8 more granted; the receive side needs (28 + 4) x 4 = 128, granted 136; the link needs the same as requested
    INV(text.find("\"depth_unit_frames\":1,") != std::string::npos && text.find("\"req_recv_depth\":128,\"granted_send_depth\":") != std::string::npos);
    INV(text.find("\"granted_recv_depth\":136,\"need_send_depth\":") != std::string::npos && text.find(",\"need_recv_depth\":128") != std::string::npos);
    INV(text.find("\"rx_ring\":160,") != std::string::npos);                    // the Linux rank
    INV(text.find("\"rx_ring\":4294967295,") != std::string::npos);             // the peer: not applicable
}

void test_ring_admission_admits()
{
    // Exactly 160 admits 16 KiB for the default window; the link is native on both ranks and keeps its slot size and credits.
    MockDevice dev;
    const auto L = setup_ring(TransportMode::Native, dev, 160, 16384), M = setup_ring(TransportMode::Native, dev, kRingNa, 16384);
    Ranks r(L, M);
    INV(r.ok());
    if (!r.ok()) return;
    INV(r.native(0) && r.native(1));
    r.both([](Communicator &com, int rank) {
        std::vector<std::uint8_t> a = pattern(70000, rank == 0 ? 1 : 2);
        INV(wait_ok(com.broadcast(view(a), 0)));
        INV(a == pattern(70000, 1));
    });
    INV(dev.qa->recv_post_calls() > 0 || dev.qb->recv_post_calls() > 0);
}

// 4096-byte slots are never checked: any ring, unknown included, on either rank, under both modes; the existing configuration is untouched.
// BCCL-7R: a 16 KiB request in Auto mode never changes transport quietly when the native negotiation runs, whatever the cause of the refusal on either rank (an endpoint that cannot be
// opened, here), and a rank that cannot offer native at all (no factory) or runs plain TCP: native is REQUIRED once a slot size above 4096 is configured.
void test_ring_admission_auto_refuses_for_every_cause_with_multi_frame_slots()
{
    MockDevice dev;
    auto A16 = setup_ring(TransportMode::Auto, dev, 160, 16384);
    auto A16_noopen = A16;
    A16_noopen.factory = std::make_shared<MockFactory>(dev, true, 160, true);       // an endpoint that cannot be opened
    for (int order = 0; order < 2; ++order)
    {
        Ranks r(order == 0 ? A16 : A16_noopen, order == 0 ? A16_noopen : A16);
        INV(!r.comm[0] && !r.comm[1]);
        INV(starts_with(r.error[0], "unsupported:") && starts_with(r.error[1], "unsupported:"));
        INV(nothing_posted(dev));
    }
    // A rank that cannot offer native at all (no factory: a build without native Verbs) or is set to plain TCP: a configured multi-frame slot size makes native REQUIRED, so both ranks
    // fail explicitly instead of one of them quietly using TCP.
    auto A16_nofactory = A16;
    A16_nofactory.factory = nullptr;
    NativeSetup tcp_only;                                                           // BOLTCCL_TRANSPORT=tcp: the default-constructed setup
    tcp_only.mode = TransportMode::Tcp;
    for (const NativeSetup *peer : {&A16_nofactory, &tcp_only})
    {
        Ranks r(A16, *peer);
        INV(!r.comm[0] && !r.comm[1]);
        INV(starts_with(r.error[0], "unsupported:") && starts_with(r.error[1], "unsupported:"));
    }
    // 4096-byte slots keep the Auto semantics: a rank that cannot offer native leaves both on TCP.
    auto A4 = setup_ring(TransportMode::Auto, dev, 160, 4096);
    auto A4_nofactory = A4;
    A4_nofactory.factory = nullptr;
    Ranks r4(A4, A4_nofactory);
    INV(r4.ok());
    if (r4.ok()) INV(!r4.native(0) && !r4.native(1));
}

// More than two ranks: native is two-rank only. A configured multi-frame slot size in Auto mode makes native required, so a three-rank world raises the explicit error with the remedy
// before any connection is made; the supported 4096-byte configuration keeps Auto semantics (it proceeds to the TCP bootstrap, here ending in the bootstrap timeout, not this error).
void test_more_than_two_ranks_with_multi_frame_slots()
{
    MockDevice dev;
    auto create = [&](const NativeSetup &s, std::size_t world) {
        boltccl::CommunicatorOptions o;
        o.rank = 0;
        const std::uint16_t port = next_port();
        for (std::uint16_t i = 0; i < world; ++i)
            o.rank_directory.entries.push_back({i, {"127.0.0.1", static_cast<std::uint16_t>(port + 2 * i)}, {"127.0.0.1", static_cast<std::uint16_t>(port + 2 * i + 1)}});
        o.bootstrap_timeout = std::chrono::milliseconds(300);
        g_native_setup_override = &s;
        std::string err;
        try { auto c = Communicator::create(o); }
        catch (const std::exception &e) { err = e.what(); }
        g_native_setup_override = nullptr;
        return err;
    };
    const std::string refused = create(setup_ring(TransportMode::Auto, dev, 160, 16384), 3);
    INV(starts_with(refused, "unsupported:") && refused.find("exactly two ranks") != std::string::npos);
    INV(refused.find("unset it") != std::string::npos);                                 // the remedy is named
    const std::string forced = create(setup_ring(TransportMode::Native, dev, 160, 4096), 3);
    INV(starts_with(forced, "unsupported:") && forced.find("exactly two ranks") != std::string::npos);
    const std::string supported = create(setup_ring(TransportMode::Auto, dev, 160, 4096), 3);
    INV(supported.find("exactly two ranks") == std::string::npos);                       // 4096-byte Auto is unaffected (it fails later, for lack of peers)
    INV(!supported.empty());
}

// While the Thunderbolt DMA transport is armed on this host (its RDMA device is published) a failure to reach the rank addresses carries the route note, and only then.
void test_unreachable_rank_names_the_tcp_route_when_armed()
{
    namespace fs = std::filesystem;
    const fs::path root = fs::temp_directory_path() / ("boltccl-route-" + std::to_string(getpid()));
    fs::create_directories(root / "armed" / "tbrdma0");
    fs::create_directories(root / "idle");
    MockDevice dev;
    auto create = [&](const fs::path &sysfs) {
        boltccl::CommunicatorOptions o;
        o.rank = 1;                                   // dials rank 0, which does not exist
        const std::uint16_t port = next_port();
        for (std::uint16_t i = 0; i < 2; ++i)
            o.rank_directory.entries.push_back({i, {"127.0.0.1", static_cast<std::uint16_t>(port + 2 * i)}, {"127.0.0.1", static_cast<std::uint16_t>(port + 2 * i + 1)}});
        o.bootstrap_timeout = std::chrono::milliseconds(300);
        const NativeSetup s = setup_ring(TransportMode::Auto, dev, 160, 16384);
        g_native_setup_override = &s;
        boltccl::detail::verbs::g_rdma_sysfs_root_override = sysfs.c_str();
        std::string err;
        try { auto c = Communicator::create(o); }
        catch (const std::exception &e) { err = e.what(); }
        boltccl::detail::verbs::g_rdma_sysfs_root_override = nullptr;
        g_native_setup_override = nullptr;
        return err;
    };
    const std::string armed = create(root / "armed");
    INV(!armed.empty() && armed.find("Thunderbolt-RDMA device is published") != std::string::npos && armed.find("management LAN") != std::string::npos);
    const std::string idle = create(root / "idle");
    INV(!idle.empty() && idle.find("Thunderbolt-RDMA") == std::string::npos);
    fs::remove_all(root);
}

// A refusal of a configured multi-frame size tells the user what to do (the remedy), in Auto and native mode, and a 4096-byte refusal carries no such text.
void test_refusal_text_is_actionable()
{
    MockDevice dev;
    for (TransportMode m : {TransportMode::Auto, TransportMode::Native})
    {
        auto S = setup_ring(m, dev, 32, 16384);
        Ranks r(S, S);
        INV(!r.comm[0] && !r.comm[1]);
        for (const std::string &e : r.error) INV(starts_with(e, "unsupported:") && e.find("rx_ring=160") != std::string::npos && e.find("BOLTCCL_VERBS_SLOT_BYTES") != std::string::npos);
    }
}

void test_ring_admission_leaves_4k_alone()
{
    for (std::uint32_t ring : {32u, 160u, kRingUnknown, kRingNa})
        for (TransportMode mode : {TransportMode::Native, TransportMode::Auto})
        {
            MockDevice dev;
            Ranks r(setup_ring(mode, dev, ring), setup_ring(mode, dev, ring));
            INV(r.ok());
            if (!r.ok()) continue;
            INV(r.native(0) && r.native(1));
        }
}

// Slots above one frame are never refused for an endpoint that is not applicable (the Apple provider, the mock), for any slot size.
void test_ring_admission_not_applicable_never_refused()
{
    for (std::uint32_t slot : {16384u, 65536u, 131072u})
    {
        MockDevice dev;
        const auto N = setup_ring(TransportMode::Native, dev, kRingNa, slot);
        Ranks r(N, N);
        INV(r.ok());
        if (r.ok()) INV(r.native(0) && r.native(1));
    }
}

// A refused rank refuses 64 KiB and 128 KiB at both validated sizes, and the check follows the window from the configuration.
void test_ring_admission_sizes_and_windows()
{
    for (std::uint32_t slot : {65536u, 131072u})
        for (std::uint32_t ring : {32u, 160u})
        {
            MockDevice dev;
            const auto L = setup_ring(TransportMode::Native, dev, ring, slot), M = setup_ring(TransportMode::Native, dev, kRingNa, slot);
            Ranks r(L, M);
            INV(!r.comm[0] && !r.comm[1]);
            for (const std::string &e : r.error) INV(starts_with(e, "unsupported:") && contains(e, std::to_string(slot) + " byte slots need"));
            INV(nothing_posted(dev));
        }
    // Window variants at 16384 on the real negotiation (the unit test pins the arithmetic): ring 160 holds a window of 32 but not 33.
    for (std::uint32_t data : {28u, 29u})
    {
        MockDevice dev;
        auto L = setup_ring(TransportMode::Auto, dev, 160, 16384), M = setup_ring(TransportMode::Auto, dev, kRingNa, 16384);
        L.link.recv_data_slots = M.link.recv_data_slots = data;
        Ranks r(L, M);
        INV(r.ok() == (data == 28)); // a window the ring cannot hold is refused explicitly, with no fallback to TCP
        if (r.ok()) INV(r.native(0) && r.native(1));
        INV(data == 28 || nothing_posted(dev));
    }
}

// ----- teardown and failure ----------------------------------------------------------------------------------------------------

// A receive of the wrong size is a protocol mismatch on the receiving rank and fails both ranks, with the switch off and on.
void test_receive_size_mismatch()
{
    for (const bool combined : {false, true})
        for (int round = 0; round < 10; ++round)
        {
            MockDevice dev;
            auto N = setup_for(TransportMode::Native, &dev);
            N.link.combined_framed_recv = combined;
            Ranks r(N, N);
            INV(r.ok());
            if (!r.ok()) return;
            std::vector<std::uint8_t> a = pattern(100000, 1), b(50000, 0xa5);
            auto w0 = r.comm[0]->send(view(a), a.size(), DataType::UInt8, 1);
            auto w1 = r.comm[1]->recv(view(b), b.size(), DataType::UInt8, 0);
            w1.wait();
            INV(w1.has_error() && starts_with(w1.error(), "protocol_mismatch:"));
            INV(b == std::vector<std::uint8_t>(50000, 0xa5));
            w0.wait();
            INV(eventually([&] { return r.comm[0]->failed() && r.comm[1]->failed(); }));
            // The peer hears it over the control connection or over the link, whichever is first; both carry the receiver's error.
            INV(r.comm[0]->abort_reason().find(w1.error()) != std::string::npos);
        }
}

void test_clean_teardown()
{
    MockDevice dev;
    const auto N = setup_for(TransportMode::Native, &dev);
    Ranks r(N, N);
    INV(r.ok());
    if (!r.ok()) return;
    r.both([](Communicator &com, int) { INV(wait_ok(com.barrier())); });
    const auto start = std::chrono::steady_clock::now();
    r.comm[0].reset();
    // The peer answers the Goodbye: the first rank to leave does not wait out the 2 s shutdown deadline.
    INV(std::chrono::steady_clock::now() - start < std::chrono::milliseconds(1000));
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    INV(!r.comm[1]->failed()); // a clean departure is not a failure
    r.comm[1].reset();
    INV(dev.fab.region_count() == 0 && dev.endpoints_alive == 0);
}

void test_abort()
{
    MockDevice dev;
    const auto N = setup_for(TransportMode::Native, &dev);
    Ranks r(N, N);
    INV(r.ok());
    if (!r.ok()) return;
    std::vector<std::uint8_t> a(100000), b(100000);
    auto w0 = r.comm[0]->recv(view(a), a.size(), DataType::UInt8, 1);
    auto w1 = r.comm[1]->recv(view(b), b.size(), DataType::UInt8, 0);
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    r.comm[0]->abort("test abort");
    w0.wait();
    INV(w0.has_error() && r.comm[0]->aborted());
    w1.wait();
    INV(w1.has_error());
    INV(eventually([&] { return r.comm[1]->failed(); }));
    r.comm[0].reset();
    r.comm[1].reset();
    INV(dev.endpoints_alive == 0);
}

void test_silent_link_fails_communicator_while_idle()
{
    MockDevice dev;
    auto N = setup_for(TransportMode::Native, &dev);
    N.link.heartbeat_interval_ms = 50;
    N.link.failure_threshold_ms = 300;
    Ranks r(N, N);
    INV(r.ok());
    if (!r.ok()) return;
    r.both([](Communicator &com, int) { INV(wait_ok(com.barrier())); });
    {
        std::lock_guard<std::mutex> lock(dev.mutex);
        dev.qa->kill_peer_silently(); // the data path goes quiet; the IP control path stays up
    }
    INV(eventually([&] { return r.comm[0]->failed() && r.comm[1]->failed(); }));
    // Whichever rank notices first tells the other over the control connection.
    INV(r.comm[0]->abort_reason().find("native link failed") != std::string::npos ||
        r.comm[1]->abort_reason().find("native link failed") != std::string::npos);
}

void test_control_heartbeat()
{
    MockDevice dev;
    auto N = setup_for(TransportMode::Native, &dev);
    N.link.heartbeat_interval_ms = 40;
    N.link.failure_threshold_ms = 250;
    {
        Ranks r(N, N);
        INV(r.ok());
        if (!r.ok()) return;
        std::this_thread::sleep_for(std::chrono::milliseconds(800));
        INV(!r.comm[0]->failed() && !r.comm[1]->failed());
    }
    NativeSetup mute = N;
    mute.control_heartbeat = false;
    Ranks r(N, mute); // rank 1 sends nothing over IP, like a stopped host: rank 0 notices although the data path is healthy
    INV(r.ok());
    if (!r.ok()) return;
    INV(eventually([&] { return r.comm[0]->failed(); }));
    INV(r.comm[0]->abort_reason().find("lost the control connection") != std::string::npos);
}

void test_more_than_two_ranks()
{
    MockDevice dev;
    const auto N = setup_for(TransportMode::Native, &dev);
    boltccl::CommunicatorOptions o;
    o.rank = 0;
    for (std::uint16_t i = 0; i < 3; ++i)
        o.rank_directory.entries.push_back({i, {"127.0.0.1", static_cast<std::uint16_t>(31900 + 2 * i)}, {"127.0.0.1", static_cast<std::uint16_t>(31901 + 2 * i)}});
    g_native_setup_override = &N;
    std::string error;
    try
    {
        (void)Communicator::create(o);
    }
    catch (const std::exception &e)
    {
        error = e.what();
    }
    g_native_setup_override = nullptr;
    INV(starts_with(error, "unsupported:"));
}

// ----- bootstrap protocol ------------------------------------------------------------------------------------------------------

BootstrapRecord sample_record()
{
    BootstrapRecord r;
    r.mode = TransportMode::Native;
    r.ok = true;
    r.rank = 1;
    r.world_size = 2;
    r.link = local_link_params(LinkConfig());
    r.conn.qpn = 0x123456;
    r.conn.lid = 1;
    r.conn.psn = 7;
    r.conn.gid = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    r.heartbeat_ms = 1000;
    r.peer_timeout_ms = 5000;
    r.reason = std::string(200, 'x');
    return r;
}

void test_bootstrap_records()
{
    std::uint8_t buf[kBootstrapRecordBytes];
    encode_bootstrap(sample_record(), buf);
    const std::uint8_t head[20] = {0x54, 0x42, 0x4e, 0x42, 0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 1};
    INV(std::memcmp(buf, head, sizeof head) == 0);
    INV(buf[48] == 0 && buf[49] == 0x12 && buf[50] == 0x34 && buf[51] == 0x56 && buf[88] == 1 && buf[103] == 16);
    BootstrapRecord out;
    std::string why;
    INV(decode_bootstrap(buf, out, why));
    INV(out.conn.qpn == 0x123456 && out.conn.gid == sample_record().conn.gid && out.link.recv_data_slots == 28 && out.rank == 1);
    INV(out.reason.size() == kBootstrapReasonBytes - 1);
    for (std::size_t offset : {std::size_t{0}, std::size_t{11}, std::size_t{15}, std::size_t{19}, std::size_t{32}, std::size_t{68}})
    {
        std::uint8_t bad[kBootstrapRecordBytes];
        std::memcpy(bad, buf, sizeof bad);
        bad[offset] ^= 0x7f;
        INV(!decode_bootstrap(bad, out, why));
    }
}

// negotiate_native against a scripted peer on a loopback socket.
std::string run_against_peer(TransportMode mode, const std::function<void(boltccl::Connection &)> &peer, std::string *declined = nullptr)
{
    MockDevice dev;
    auto listener = boltccl::tcp_listen("127.0.0.1", 0, {});
    std::unique_ptr<boltccl::Connection> other;
    std::thread t([&] {
        other = boltccl::tcp_connect("127.0.0.1", listener->local_port(), {});
        try
        {
            peer(*other);
        }
        catch (const std::exception &)
        {
        }
    });
    auto connection = listener->accept();
    connection->set_io_timeout(std::chrono::milliseconds(300));
    std::string error, why;
    try
    {
        auto session = negotiate_native(*connection, {0, 1, 2, {}}, setup_for(mode, &dev), why);
        INV(session == nullptr);
    }
    catch (const std::exception &e)
    {
        error = e.what();
    }
    connection.reset();
    t.join();
    INV(dev.endpoints_alive == 0 && dev.fab.region_count() == 0);
    if (declined != nullptr) *declined = why;
    return error;
}

void send_record(boltccl::Connection &c, const BootstrapRecord &r)
{
    std::uint8_t buf[kBootstrapRecordBytes];
    encode_bootstrap(r, buf);
    c.send(buf, sizeof buf);
}

void test_bootstrap_hard_failures()
{
    auto drain = [](boltccl::Connection &c) {
        std::uint8_t buf[kBootstrapRecordBytes];
        c.recv(buf, sizeof buf);
    };
    auto transport_error = [](const std::string &s) { return starts_with(s, "transport_error: native bootstrap"); };
    // Silent peer, short record, garbage, wrong stage, wrong identity: every one fails, even in auto mode.
    INV(transport_error(run_against_peer(TransportMode::Auto, [&](boltccl::Connection &c) {
        drain(c);
        std::this_thread::sleep_for(std::chrono::milliseconds(600));
    })));
    INV(transport_error(run_against_peer(TransportMode::Auto, [&](boltccl::Connection &c) {
        drain(c);
        c.send("short", 5);
        c.abort("done");
    })));
    INV(transport_error(run_against_peer(TransportMode::Auto, [&](boltccl::Connection &c) {
        std::vector<std::uint8_t> junk(kBootstrapRecordBytes, 0xa5);
        c.send(junk.data(), junk.size());
        drain(c);
    })));
    INV(transport_error(run_against_peer(TransportMode::Auto, [&](boltccl::Connection &c) {
        auto r = sample_record();
        r.type = BootstrapType::Ready;
        send_record(c, r);
        drain(c);
    })));
    INV(transport_error(run_against_peer(TransportMode::Auto, [&](boltccl::Connection &c) {
        auto r = sample_record();
        r.rank = 0;
        send_record(c, r);
        drain(c);
    })));
    // A peer that disappears after OFFER, before READY: no fallback.
    INV(transport_error(run_against_peer(TransportMode::Auto, [&](boltccl::Connection &c) {
        auto r = sample_record();
        r.mode = TransportMode::Auto;
        send_record(c, r);
        drain(c);
        c.abort("gone");
    })));
    // The peer refuses at READY, after this side built its link and posted every receive: coordinated fallback, everything released.
    std::string refused;
    INV(run_against_peer(TransportMode::Auto, [&](boltccl::Connection &c) {
        auto r = sample_record();
        r.mode = TransportMode::Auto;
        send_record(c, r);
        drain(c);
        r.type = BootstrapType::Ready;
        r.ok = false;
        r.reason = "injected";
        send_record(c, r);
        drain(c);
    }, &refused).empty());
    INV(refused.find("injected") != std::string::npos);
    // Another protocol version is a refusal both sides see: fallback only when both are auto.
    auto future = [&](TransportMode peer_mode) {
        return [&, peer_mode](boltccl::Connection &c) {
            auto r = sample_record();
            r.version = 3;   // a version this build does not know (the current one is 2)
            r.mode = peer_mode;
            send_record(c, r);
            drain(c);
        };
    };
    std::string declined;
    INV(run_against_peer(TransportMode::Auto, future(TransportMode::Auto), &declined).empty() && !declined.empty());
    INV(starts_with(run_against_peer(TransportMode::Auto, future(TransportMode::Native)), "unsupported:"));
    INV(starts_with(run_against_peer(TransportMode::Native, future(TransportMode::Auto)), "unsupported:"));
}

} // namespace


// ----- release 16 KiB: the shipped default profile ("native-preferred Auto") --------------------------------------------------------------------------------
// A setup the way the environment parser builds it when BOLTCCL_TRANSPORT is unset: Auto, the 16 KiB slot size taken from the default (slot_bytes_defaulted), on a rank whose endpoints report `ring`.
NativeSetup profile_setup(MockDevice &dev, std::uint32_t ring)
{
    NativeSetup s = setup_ring(TransportMode::Auto, dev, ring, 16384);
    s.profile_default = true;
    s.slot_bytes_defaulted = true;
    return s;
}

void expect_native_both(const NativeSetup &a, const NativeSetup &b, bool profile0, bool profile1)
{
    Ranks r(a, b);
    INV(r.ok());
    if (!r.ok()) return;
    INV(r.native(0) && r.native(1));
    INV(boltccl::detail::debug_allreduce_tuning(*r.comm[0]).shipped_native_profile == profile0);
    INV(boltccl::detail::debug_allreduce_tuning(*r.comm[1]).shipped_native_profile == profile1);
    r.both([](Communicator &com, int rank) {
        std::vector<std::uint8_t> v = pattern(40000, rank == 0 ? 3 : 4);
        INV(wait_ok(com.broadcast(view(v), 0)));
        INV(v == pattern(40000, 3));
    });
}

void expect_tcp_both(const NativeSetup &a, const NativeSetup &b)
{
    Ranks r(a, b);
    INV(r.ok());
    if (!r.ok()) return;
    INV(!r.native(0) && !r.native(1));
    for (int rank : {0, 1}) INV(!boltccl::detail::debug_allreduce_tuning(*r.comm[rank]).shipped_native_profile);
    r.both([](Communicator &com, int) { INV(wait_ok(com.barrier())); });
}

void expect_error_both(const NativeSetup &a, const NativeSetup &b, const char *text)
{
    Ranks r(a, b);
    INV(!r.comm[0] && !r.comm[1]); // no communicator exists: nothing was substituted on either rank
    for (const std::string &e : r.error)
    {
        INV(starts_with(e, "unsupported:") && (text == nullptr || contains(e, text)));
        if (!starts_with(e, "unsupported:")) std::fprintf(stderr, "  expect_error_both: unexpected error text: '%s'\n", e.c_str());
    }
}

void test_default_profile_selection_matrix()
{
    MockDevice dev;
    const auto D = profile_setup(dev, 160);
    expect_native_both(D, D, true, true);                                   // default against default, capacity on both ranks
    INV(eventually([&] { return dev.fab.region_count() == 0 && dev.endpoints_alive == 0; }));
    // Capacity missing on either rank (ring 32), unknown, or a rank without native support: TCP for both, at initial selection, no error.
    for (std::uint32_t ring : {32u, kRingUnknown})
    {
        const auto Short = profile_setup(dev, ring);
        expect_tcp_both(D, Short);
        expect_tcp_both(Short, D);
        INV(nothing_posted(dev) || dev.qa == nullptr);
    }
    auto none = D, noopen = D;
    none.factory = nullptr;
    noopen.factory = std::make_shared<MockFactory>(dev, true, 160, true);
    expect_tcp_both(D, none);
    expect_tcp_both(none, D);
    expect_tcp_both(D, noopen);
    expect_tcp_both(noopen, D);
    NativeSetup tcp_only;                                              // BOLTCCL_TRANSPORT=tcp on one rank: the explicit override; the other rank's default quietly agrees
    expect_tcp_both(D, tcp_only);
    expect_tcp_both(tcp_only, D);
    dev.fail_connect = true;                                          // a failure at the connect/READY stage is still initial selection
    expect_tcp_both(D, D);
    dev.fail_connect = false;
    // The 4096-byte legacy Auto (an explicit setup that never asked for a multi-frame slot): a different slot size than the default's is "not compatible", not an error.
    expect_tcp_both(D, setup_ring(TransportMode::Auto, dev, 160, 4096));
    expect_tcp_both(setup_ring(TransportMode::Auto, dev, 160, 4096), D);
    // A capability limit of the heartbeat (incompatible heartbeat and timeout): TCP.
    NativeSetup slow = D;
    slow.link.heartbeat_interval_ms = 4000;
    expect_tcp_both(D, slow);
    INV(eventually([&] { return dev.fab.region_count() == 0 && dev.endpoints_alive == 0; }));
}

void test_default_profile_explicit_requests_stay_fail_closed()
{
    MockDevice dev;
    const auto D = profile_setup(dev, 160), Dshort = profile_setup(dev, 32);
    const auto N16 = [&](std::uint32_t ring) { auto n = setup_ring(TransportMode::Native, dev, ring, 16384); return n; };
    const auto A16 = [&](std::uint32_t ring) { return setup_ring(TransportMode::Auto, dev, ring, 16384); }; // an EXPLICIT 16 KiB (not defaulted)
    expect_native_both(D, N16(160), true, false);                            // explicit native against a default rank with capacity: native, not the default profile on the explicit rank
    expect_native_both(N16(160), D, false, true);
    expect_error_both(Dshort, N16(160), "device has 32");              // explicit native, the default rank lacks capacity: both fail, none falls back
    expect_error_both(N16(160), Dshort, "device has 32");
    expect_error_both(D, N16(32), "device has 32");
    expect_error_both(A16(32), D, "device has 32");                    // explicit slot size on one rank: fail-closed on both
    expect_error_both(D, A16(32), "device has 32");
    expect_error_both(Dshort, A16(160), "device has 32");
    expect_native_both(D, A16(160), true, false);
    NativeSetup tcp_only;                                              // an explicit slot size against a TCP-override rank is an explicit error on both
    expect_error_both(A16(160), tcp_only, nullptr);
    expect_error_both(tcp_only, A16(160), nullptr);
    auto none = D;
    none.factory = nullptr;
    expect_error_both(N16(160), none, nullptr);                        // explicit native against a default rank with no native support: both fail
    expect_error_both(none, N16(160), nullptr);
    expect_error_both(A16(160), none, nullptr);
    INV(eventually([&] { return dev.fab.region_count() == 0 && dev.endpoints_alive == 0; }));
}

void test_default_profile_more_than_two_ranks_stays_on_tcp()
{
    MockDevice dev;
    const auto D = profile_setup(dev, 160);
    boltccl::CommunicatorOptions o;
    o.rank = 0;
    const std::uint16_t port = next_port();
    next_port(); // a three-rank directory spans six ports: keep the next test's block clear
    for (std::uint16_t i = 0; i < 3; ++i)
        o.rank_directory.entries.push_back({i, {"127.0.0.1", static_cast<std::uint16_t>(port + 2 * i)}, {"127.0.0.1", static_cast<std::uint16_t>(port + 2 * i + 1)}});
    o.bootstrap_timeout = std::chrono::milliseconds(300);
    g_native_setup_override = &D;
    std::string err;
    try { auto c = Communicator::create(o); }
    catch (const std::exception &e) { err = e.what(); }
    g_native_setup_override = nullptr;
    INV(!contains(err, "exactly two ranks"));            // native is not required; the world proceeds to the TCP bootstrap (here ending in the timeout for lack of peers)
    INV(!err.empty());
}

void test_default_profile_failure_after_start_never_switches()
{
    MockDevice dev;
    auto D = profile_setup(dev, 160);
    D.link.heartbeat_interval_ms = 50;
    D.link.failure_threshold_ms = 300;
    Ranks r(D, D);
    r.explain();
    INV(r.ok());
    if (!r.ok()) return;
    INV(r.native(0) && r.native(1));
    r.both([](Communicator &com, int) { INV(wait_ok(com.barrier())); });
    {
        std::lock_guard<std::mutex> lock(dev.mutex);
        dev.qa->kill_peer_silently();
    }
    INV(eventually([&] { return r.comm[0]->failed() && r.comm[1]->failed(); }));
    // The failed native session is never replaced by TCP: the communicator stays failed, still native, and new work is rejected.
    INV(r.native(0) && r.native(1));
    std::vector<std::uint8_t> v = pattern(1000, 1);
    bool rejected = false;
    try
    {
        boltccl::Work w = r.comm[0]->broadcast(view(v), 0);
        w.wait();
        rejected = w.has_error();
    }
    catch (const std::exception &)
    {
        rejected = true; // a failed communicator rejects new work by throwing
    }
    INV(rejected);
}

void test_default_profile_allreduce_defaults_are_scoped_to_the_shipped_profile()
{
    MockDevice dev;
    const char *names[] = {"BOLTCCL_ALLREDUCE_PIPELINE_BYTES", "BOLTCCL_ALLREDUCE_RECV_AHEAD", "BOLTCCL_ALLREDUCE_SEND_AHEAD"};
    for (const char *n : names) unsetenv(n);
    {
        Ranks r(profile_setup(dev, 160), profile_setup(dev, 160));
        INV(r.ok());
        if (!r.ok()) std::fprintf(stderr, "profile pair: [%s] [%s]\n", r.error[0].c_str(), r.error[1].c_str());
        if (r.ok())
            for (int rank : {0, 1})
            {
                const auto t = boltccl::detail::debug_allreduce_tuning(*r.comm[rank]);
                INV(t.shipped_native_profile && t.pipeline_bytes == 2097152 && t.recv_ahead == 1 && t.send_ahead);
            }
    }
    {   // TCP communicators, explicit native and an explicit 16 KiB slot size keep the environment-only behavior (off when unset)
        NativeSetup tcp_only;
        Ranks t(tcp_only, tcp_only);
        INV(t.ok());
        if (!t.ok()) std::fprintf(stderr, "tcp pair: [%s] [%s]\n", t.error[0].c_str(), t.error[1].c_str());
        if (t.ok())
        {
            const auto d = boltccl::detail::debug_allreduce_tuning(*t.comm[0]);
            INV(!d.shipped_native_profile && d.pipeline_bytes == 0 && d.recv_ahead == 0 && !d.send_ahead);
        }
        const auto N16 = setup_ring(TransportMode::Native, dev, 160, 16384);
        Ranks n(N16, N16);
        INV(n.ok());
        if (n.ok())
        {
            const auto d = boltccl::detail::debug_allreduce_tuning(*n.comm[0]);
            INV(!d.shipped_native_profile && d.pipeline_bytes == 0 && d.recv_ahead == 0 && !d.send_ahead);
        }
    }
    // The environment parsers read their variables once per process (function-local statics), so explicit-value precedence is exercised in the standalone case below
    // (tests/communicator_default_profile_env_test.cpp): an explicit 0 and an explicit value both win over the shipped defaults.
}

void test_default_profile_environment_parser()
{
    namespace fs = std::filesystem;
    const fs::path root = fs::temp_directory_path() / ("boltccl-sysfs-" + std::to_string(getpid()));
    const fs::path empty = root / "empty", one = root / "one";
    fs::create_directories(empty);
    fs::create_directories(one / "tbrdma0");
    const char *vars[] = {"BOLTCCL_TRANSPORT", "BOLTCCL_VERBS_SLOT_BYTES", "BOLTCCL_VERBS_IDLE_POLICY", "BOLTCCL_NATIVE_MULTI", "BOLTCCL_VERBS_LINK_CPUS", "BOLTCCL_VERBS_COALESCE_FRAMED_MAX"};
    for (const char *v : vars) unsetenv(v);
    auto parse = [&](const fs::path &sysfs) {
        boltccl::detail::verbs::g_rdma_sysfs_root_override = sysfs.c_str();
        NativeSetup s = native_setup_from_environment();
        boltccl::detail::verbs::g_rdma_sysfs_root_override = nullptr;
        return s;
    };
    {   // no RDMA device directory: TCP, and the RDMA stack is never touched
        const NativeSetup s = parse(empty);
        INV(s.mode == TransportMode::Tcp && !s.profile_default && s.factory == nullptr);
        const NativeSetup missing = parse(root / "does-not-exist");
        INV(missing.mode == TransportMode::Tcp && !missing.profile_default);
    }
    {   // an RDMA adapter that is not a Thunderbolt-RDMA device (InfiniBand, RoCE, iWARP) is no reason to offer native: TCP, the RDMA stack never touched
        const fs::path other = root / "other";
        fs::create_directories(other / "mlx5_0");
        const NativeSetup o = parse(other);
        INV(o.mode == TransportMode::Tcp && !o.profile_default && o.factory == nullptr);
        boltccl::detail::verbs::g_rdma_sysfs_root_override = other.c_str();
        INV(!boltccl::detail::verbs::thunderbolt_rdma_device_published());
        boltccl::detail::verbs::g_rdma_sysfs_root_override = one.c_str();
        INV(boltccl::detail::verbs::thunderbolt_rdma_device_published());
        boltccl::detail::verbs::g_rdma_sysfs_root_override = nullptr;
        const fs::path both = root / "both";
        fs::create_directories(both / "mlx5_0"); fs::create_directories(both / "tbrdma0");
        const NativeSetup b = parse(both);
        INV(b.factory == nullptr || (b.mode == TransportMode::Auto && b.profile_default));   // offered when the Thunderbolt-RDMA device is among others (the adapter then picks it)
    }
    const NativeSetup d = parse(one);
    if (d.factory == nullptr)
    {   // a build without native Verbs support: the default stays TCP
        INV(d.mode == TransportMode::Tcp && !d.profile_default);
    }
    else
    {
        INV(d.mode == TransportMode::Auto && d.profile_default && d.slot_bytes_defaulted && d.link.slot_bytes == 16384);
        INV(d.link.poll_cpus.empty());                                         // no CPU range, no interrupt placement: lab conditions are never defaults
#if defined(__linux__)
        INV(d.link.idle_policy == LinkConfig::IdlePolicy::Events);
        INV(d.link.coalesce_framed_max == 256);                                // K01 mitigation: the Linux rank of the shipped 16 KiB profile joins framed sends up to 256 bytes
#else
        INV(d.link.coalesce_framed_max == 0);                                  // the Apple rank does not coalesce initially
#endif
        setenv("BOLTCCL_VERBS_COALESCE_FRAMED_MAX", "0", 1);                     // an explicit value wins, including 0
        INV(parse(one).link.coalesce_framed_max == 0);
        setenv("BOLTCCL_VERBS_COALESCE_FRAMED_MAX", "128", 1);
        INV(parse(one).link.coalesce_framed_max == 128);
        unsetenv("BOLTCCL_VERBS_COALESCE_FRAMED_MAX");
        setenv("BOLTCCL_VERBS_SLOT_BYTES", "4096", 1);                           // an explicit slot size is never "defaulted"
        const NativeSetup e4 = parse(one);
        INV(e4.profile_default && !e4.slot_bytes_defaulted && e4.link.slot_bytes == 4096);
        INV(e4.link.coalesce_framed_max == 0);                                 // not the qualified 16 KiB configuration: no default coalescing
        setenv("BOLTCCL_VERBS_SLOT_BYTES", "16384", 1);
        const NativeSetup e16 = parse(one);
        INV(e16.profile_default && !e16.slot_bytes_defaulted && e16.link.slot_bytes == 16384);
#if defined(__linux__)
        INV(e16.link.coalesce_framed_max == 256);                              // the same configuration, asked for explicitly
#endif
        unsetenv("BOLTCCL_VERBS_SLOT_BYTES");
        setenv("BOLTCCL_VERBS_IDLE_POLICY", "0", 1);                             // an explicit idle policy wins
        INV(parse(one).link.idle_policy == LinkConfig::IdlePolicy::Timed);
        unsetenv("BOLTCCL_VERBS_IDLE_POLICY");
        setenv("BOLTCCL_NATIVE_MULTI", "1", 1);                                  // the hub cannot use events: the profile does not choose them there
        const NativeSetup hub = parse(one);
        INV(hub.multi && hub.link.idle_policy == LinkConfig::IdlePolicy::Timed);
        INV(hub.link.coalesce_framed_max == 0);                                // the hub is not part of the coalescing evidence
        unsetenv("BOLTCCL_NATIVE_MULTI");
        setenv("BOLTCCL_TRANSPORT", "tcp", 1);                                   // the explicit override
        const NativeSetup t = parse(one);
        INV(t.mode == TransportMode::Tcp && !t.profile_default && t.factory == nullptr);
        setenv("BOLTCCL_TRANSPORT", "auto", 1);                                  // explicit auto without a slot size is the same shipped profile as the unset transport
        const NativeSetup a = parse(one);
        INV(a.mode == TransportMode::Auto && a.profile_default && !a.profile_implicit && a.slot_bytes_defaulted && a.link.slot_bytes == 16384);
        INV(a.link.idle_policy == LinkConfig::IdlePolicy::Events);
        INV(a.factory != nullptr);                                             // not gated by the sysfs check: an explicit request
        setenv("BOLTCCL_VERBS_SLOT_BYTES", "4096", 1);                           // explicit auto with an explicit slot size: the explicit semantics (not the shipped profile)
        const NativeSetup a4 = parse(one);
        INV(a4.mode == TransportMode::Auto && !a4.slot_bytes_defaulted && a4.link.slot_bytes == 4096);
        unsetenv("BOLTCCL_VERBS_SLOT_BYTES");
        setenv("BOLTCCL_TRANSPORT", "native", 1);
        const NativeSetup n = parse(one);
        INV(n.mode == TransportMode::Native && !n.profile_default && n.link.slot_bytes == 4096 && n.link.coalesce_framed_max == 0);
        setenv("BOLTCCL_VERBS_SLOT_BYTES", "16384", 1);                           // explicit native at 16 KiB: the coalescing default applies on Linux too (explicit native stays fail-closed, never TCP)
        const NativeSetup n16 = parse(one);
        INV(n16.mode == TransportMode::Native && !n16.profile_default && n16.link.slot_bytes == 16384);
#if defined(__linux__)
        INV(n16.link.coalesce_framed_max == 256);
#else
        INV(n16.link.coalesce_framed_max == 0);                                // the Apple rank never coalesces by default
#endif
        setenv("BOLTCCL_VERBS_COALESCE_FRAMED_MAX", "0", 1);                     // switching it off for diagnosis is honoured, and is visible in the link report
        INV(parse(one).link.coalesce_framed_max == 0);
        unsetenv("BOLTCCL_VERBS_COALESCE_FRAMED_MAX");
        setenv("BOLTCCL_NATIVE_MULTI", "1", 1);                                  // hub: unchanged, uncoalesced
        INV(parse(one).link.coalesce_framed_max == 0);
        unsetenv("BOLTCCL_NATIVE_MULTI");
        setenv("BOLTCCL_VERBS_SLOT_BYTES", "65536", 1);                          // another slot size: unchanged
        INV(parse(one).link.coalesce_framed_max == 0);
        unsetenv("BOLTCCL_VERBS_SLOT_BYTES");
        unsetenv("BOLTCCL_TRANSPORT");
    }
    fs::remove_all(root);
}

// K01 mitigation inside the shipped profile's communicator: rank 0 plays the Linux rank (coalescing limit 256), rank 1 the Apple rank (0). Small host p2p messages in both directions are exact, and the
// Data-segment counts of the links prove the coalescing where the framed path is used: rank 0 sends ONE Data segment per message of at most 240 payload bytes, rank 1 sends two; above the limit both send two.
void test_default_profile_coalescing_is_one_sided_and_exact()
{
    for (const bool peer_combined : {true, false})
    {
        MockDevice dev;
        auto D0 = profile_setup(dev, 160), D1 = profile_setup(dev, 160);
        D0.link.coalesce_framed_max = 256;
        D1.link.coalesce_framed_max = 0;
        D1.link.combined_framed_recv = peer_combined;
        Ranks r(D0, D1);
        r.explain();
    INV(r.ok());
        if (!r.ok()) return;
        INV(r.native(0) && r.native(1));
        const auto l0 = boltccl::detail::debug_native_link(*r.comm[0], 1), l1 = boltccl::detail::debug_native_link(*r.comm[1], 0);
        INV(l0 && l1 && l0->coalesce_framed_limit() == 256 && l1->coalesce_framed_limit() == 0);
        auto exchange = [&](std::size_t n, int count) {
            const auto s0 = l0->stats(), s1 = l1->stats();
            r.both([&](Communicator &com, int rank) {
                const std::size_t peer = rank == 0 ? 1 : 0;
                for (int i = 0; i < count; ++i)
                {
                    std::vector<std::uint8_t> out = pattern(n, 70 + rank + i), in(n, 0);
                    auto rw = com.recv(view(in), n, DataType::UInt8, peer);
                    auto sw = com.send(view(out), n, DataType::UInt8, peer);
                    INV(wait_ok(rw) && wait_ok(sw));
                    INV(in == pattern(n, 70 + static_cast<unsigned>(peer) + i));
                }
            });
            const auto e0 = l0->stats(), e1 = l1->stats();
            return std::pair<std::uint64_t, std::uint64_t>{e0.data_segments_sent - s0.data_segments_sent, e1.data_segments_sent - s1.data_segments_sent};
        };
        for (const std::size_t n : {std::size_t{1}, std::size_t{64}, std::size_t{224}})
        {
            const auto seg = exchange(n, 20);
            INV(seg.first == (peer_combined ? 20u : 40u)); // one joined Data segment per message from the coalescing rank when the receiver announced both (combined receive); otherwise cut at the header, still exact
            INV(seg.second == 40);  // header and payload separately from the other
        }
        const auto big = exchange(4065, 5);
        INV(big.first == 10 && big.second == 10); // above the limit: unchanged for both (header, payload; counted as the link counts them)
        r.both([](Communicator &com, int) { INV(wait_ok(com.barrier())); });
    }
}

// A version 1 peer (a build before the profile) answers a version 2 record with a header-only record of its own version. Compatibility matrix of a version 2 rank against it (the old rank
// reaches the mirror-image decision on its side, because it too sees only a version difference): a rank that did not ask for native or for a slot size (the shipped profile, or a legacy
// 4096-byte Auto) declines at initial selection (TCP, no error); a rank with an explicit multi-frame slot size, or explicit native, or an old peer that is explicitly native, raises the explicit
// error and never falls back. No case ever leaves one rank native and the other on TCP, and none opens a native endpoint.
void test_default_profile_against_an_old_bootstrap_version()
{
    enum Outcome { Declines, Throws };
    struct Case { const char *name; bool explicit_slot; bool legacy_auto_4096; bool native_mode; TransportMode peer_mode; Outcome want; };
    const Case cases[] = {
        {"shipped profile v. old auto", false, false, false, TransportMode::Auto, Declines},
        {"explicit multi-frame slot v. old auto", true, false, false, TransportMode::Auto, Throws},
        {"legacy 4096 auto v. old auto", false, true, false, TransportMode::Auto, Declines},
        {"explicit native v. old auto", false, false, true, TransportMode::Auto, Throws},
        {"shipped profile v. old explicit native", false, false, false, TransportMode::Native, Throws},
        {"explicit native v. old explicit native", false, false, true, TransportMode::Native, Throws},
    };
    for (const Case &c : cases)
    {
        MockDevice dev;
        auto listener = boltccl::tcp_listen("127.0.0.1", 0, {});
        std::unique_ptr<boltccl::Connection> other;
        std::thread t([&] {
            other = boltccl::tcp_connect("127.0.0.1", listener->local_port(), {});
            try
            {
                BootstrapRecord old = sample_record();
                old.version = 1;
                old.mode = c.peer_mode;
                old.type = BootstrapType::Offer;
                send_record(*other, old);
            }
            catch (const std::exception &) {}
        });
        auto connection = listener->accept();
        connection->set_io_timeout(std::chrono::milliseconds(300));
        NativeSetup setup = profile_setup(dev, 160);
        if (c.explicit_slot) setup.slot_bytes_defaulted = false;
        if (c.legacy_auto_4096) setup = setup_ring(TransportMode::Auto, dev, 160, 4096);
        if (c.native_mode) setup = setup_ring(TransportMode::Native, dev, 160, 4096);
        std::string why, error;
        bool declined = false;
        try { declined = negotiate_native(*connection, {0, 1, 2, {}}, setup, why) == nullptr; }
        catch (const std::exception &e) { error = e.what(); }
        connection.reset();
        t.join();
        if (c.want == Throws) INV(starts_with(error, "unsupported:"));
        else INV(declined && error.empty() && contains(why, "version"));
        if (c.want == Declines && !(declined && error.empty())) std::fprintf(stderr, "old-version case [%s]: declined=%d error=[%s] why=[%s]\n", c.name, int(declined), error.c_str(), why.c_str());
        INV(dev.endpoints_alive == 0 && dev.fab.region_count() == 0);
    }
}

void test_bootstrap_record_slot_provenance_flag()
{
    BootstrapRecord r = sample_record();
    r.slot_defaulted = true;
    std::uint8_t buf[kBootstrapRecordBytes];
    encode_bootstrap(r, buf);
    INV(buf[68] == 0 && buf[69] == 0 && buf[70] == 0 && buf[71] == 1 && buf[7] == 2);
    BootstrapRecord out;
    std::string why;
    INV(decode_bootstrap(buf, out, why) && out.slot_defaulted);
    r.slot_defaulted = false;
    encode_bootstrap(r, buf);
    INV(decode_bootstrap(buf, out, why) && !out.slot_defaulted);
    buf[71] = 2; // an undefined flag bit is refused, as the reserved word always was
    INV(!decode_bootstrap(buf, out, why));
}

int main(int argc, char **argv)
{
    const Test tests[] = {
        {"mode_matrix", test_mode_matrix},
        {"refusal_and_fallback", test_refusal_and_fallback},
        {"environment", test_environment},
        {"slow_peer_is_bounded", test_slow_peer_is_bounded},
        {"collectives_and_p2p", test_collectives_and_p2p},
        {"slot_size_mismatch", test_slot_size_mismatch},
        {"ring_admission_refusal", test_ring_admission_refusal},
        {"ring_admission_auto_refuses_explicitly", test_ring_admission_auto_refuses_explicitly},
        {"ring_admission_cannot_be_bypassed_by_the_slot_variable", test_ring_admission_cannot_be_bypassed_by_the_slot_variable},
        {"ring_admission_admits", test_ring_admission_admits},
        {"open_report_records_granted_capacities", test_open_report_records_granted_capacities},
        {"ring_admission_leaves_4k_alone", test_ring_admission_leaves_4k_alone},
        {"more_than_two_ranks_with_multi_frame_slots", test_more_than_two_ranks_with_multi_frame_slots},
        {"refusal_text_is_actionable", test_refusal_text_is_actionable},
        {"ring_admission_auto_refuses_for_every_cause_with_multi_frame_slots", test_ring_admission_auto_refuses_for_every_cause_with_multi_frame_slots},
        {"ring_admission_not_applicable_never_refused", test_ring_admission_not_applicable_never_refused},
        {"ring_admission_sizes_and_windows", test_ring_admission_sizes_and_windows},
        {"framed_receive_switch_pairings", test_framed_receive_switch_pairings},
        {"clean_teardown", test_clean_teardown},
        {"abort", test_abort},
        {"receive_size_mismatch", test_receive_size_mismatch},
        {"silent_link_fails_idle_communicator", test_silent_link_fails_communicator_while_idle},
        {"control_heartbeat", test_control_heartbeat},
        {"more_than_two_ranks", test_more_than_two_ranks},
        {"bootstrap_records", test_bootstrap_records},
        {"bootstrap_hard_failures", test_bootstrap_hard_failures},
        {"default_profile_selection_matrix", test_default_profile_selection_matrix},
        {"default_profile_explicit_requests_stay_fail_closed", test_default_profile_explicit_requests_stay_fail_closed},
        {"default_profile_more_than_two_ranks_stays_on_tcp", test_default_profile_more_than_two_ranks_stays_on_tcp},
        {"default_profile_failure_after_start_never_switches", test_default_profile_failure_after_start_never_switches},
        {"default_profile_allreduce_defaults_are_scoped", test_default_profile_allreduce_defaults_are_scoped_to_the_shipped_profile},
        {"default_profile_environment_parser", test_default_profile_environment_parser},
        {"unreachable_rank_names_the_tcp_route_when_armed", test_unreachable_rank_names_the_tcp_route_when_armed},
        {"default_profile_coalescing_is_one_sided_and_exact", test_default_profile_coalescing_is_one_sided_and_exact},
        {"default_profile_against_old_bootstrap_version", test_default_profile_against_an_old_bootstrap_version},
        {"bootstrap_record_slot_provenance_flag", test_bootstrap_record_slot_provenance_flag},
    };
    return run_tests(tests, sizeof tests / sizeof tests[0], argc, argv);
}
