// VerbsStreamTransport (boltccl::Transport over a VerbsLink channel) with threads, against the real TensorCommWorker, over the mock fabric.
#include "test_support.hpp"

#include "../../src/core/communicator_debug.hpp"
#include "../../src/transport/verbs/stream_transport.hpp"

#include <boltccl/async_transfer.hpp>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <optional>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <thread>

#include <unistd.h>

#ifdef __linux__
#include <sched.h>
#include <sys/prctl.h>
#endif

using namespace verbs_test;

namespace
{
// A host pair of links driven by real threads: a fabric thread and one LinkRunner per link.
struct Pair
{
    TestFabric fab;
    TestQp *qa, *qb;
    std::shared_ptr<VerbsLink> a, b;
    std::atomic<bool> stop{false};
    std::thread fabric;
    std::unique_ptr<LinkRunner> ra, rb;

    explicit Pair(LinkConfig c = default_cfg()) : Pair(c, c) {}
    Pair(LinkConfig c, LinkConfig d) : fab(1)
    {
        c.max_pending_ops = d.max_pending_ops = 4096;
        auto p = fab.make_pair();
        qa = p.first;
        qb = p.second;
        NegotiatedLink n;
        std::string why;
        negotiate_link(local_link_params(c), local_link_params(d), n, why);
        a = std::make_shared<VerbsLink>(*qa, fab, c, n);
        b = std::make_shared<VerbsLink>(*qb, fab, d, n);
        fabric = std::thread([this] {
            while (!stop)
            {
                fab.step();
                std::this_thread::sleep_for(std::chrono::microseconds(30));
            }
        });
        ra.reset(new LinkRunner(a));
        rb.reset(new LinkRunner(b));
    }
    ~Pair()
    {
        if (ra) ra->stop();
        if (rb) rb->stop();
        stop = true;
        fabric.join();
    }
};

// Host-pointer backend with direct transport access (the built-in host/MetalShared provider's behaviour).
class DirectBackend final : public boltccl::AsyncMemoryBackend
{
public:
    DirectBackend(void *p, std::size_t n) : p_(static_cast<std::uint8_t *>(p)), n_(n) {}
    void stage_source_chunk(const boltccl::Chunk &c, void *staging) override { std::memcpy(staging, p_ + c.offset, c.size); }
    void commit_destination_chunk(const boltccl::Chunk &c, const void *staging) override { std::memcpy(p_ + c.offset, staging, c.size); }
    bool supports_direct_transport_access() const noexcept override { return true; }
    const void *direct_source_data() const noexcept override { return p_; }
    void *direct_destination_data() noexcept override { return p_; }

private:
    std::uint8_t *p_;
    std::size_t n_;
};
// Same buffer, but staged (the CUDA provider's shape): chunk-wise copies through the staging pool.
class StagedBackend final : public boltccl::AsyncMemoryBackend
{
public:
    StagedBackend(void *p, std::size_t n) : p_(static_cast<std::uint8_t *>(p)), n_(n) {}
    void stage_source_chunk(const boltccl::Chunk &c, void *staging) override { std::memcpy(staging, p_ + c.offset, c.size); }
    void commit_destination_chunk(const boltccl::Chunk &c, const void *staging) override { std::memcpy(p_ + c.offset, staging, c.size); }

private:
    std::uint8_t *p_;
    std::size_t n_;
};

boltccl::TransferWork enqueue(boltccl::TensorCommWorker &w, boltccl::TransferDirection dir, boltccl::AsyncMemoryBackend &be, boltccl::Transport &t,
                            std::size_t bytes, std::size_t chunk_hint, bool framed, std::uint64_t id)
{
    boltccl::TransferRequest r;
    r.transfer_id = id;
    r.direction = dir;
    r.backend = &be;
    r.transport = &t;
    r.total_bytes = bytes;
    r.chunk_hint = chunk_hint;
    r.framed = framed;
    return w.enqueue(std::move(r));
}
} // namespace

// The mixed pairing that motivated the byte-stream adaptation: one side uses the direct path (one call), the other the staged path
// (header call + one call per chunk). Real TensorCommWorkers on both ranks.
static void test_mixed_direct_and_staged_workers()
{
    // Variants 4 to 7 repeat 0 to 3 with the combined framed receive on both ends.
    for (int run = 0; run < 8; ++run)
    {
        const int variant = run % 4;
        g_current = "mixed direct/staged variant " + std::to_string(run);
        LinkConfig cfg = default_cfg();
        cfg.combined_framed_recv = run >= 4;
        Pair p(cfg);
        VerbsStreamTransport ta(p.a, 0, "verbs:a0"), tb(p.b, 0, "verbs:b0");
        boltccl::TensorCommWorker wa(2, 8, true), wb(2, 8, true);
        const std::size_t n = (variant < 2) ? 700000 : 1500000;
        const bool framed = (variant % 2) == 0;
        auto src = pattern(n, 40 + variant);
        std::vector<std::uint8_t> dst(n, 0);
        DirectBackend dsrc(src.data(), n), ddst(dst.data(), n);
        StagedBackend ssrc(src.data(), n), sdst(dst.data(), n);
        // variants 0,1: direct sender -> staged receiver; 2,3: staged sender -> direct receiver
        boltccl::TransferWork s = (variant < 2) ? enqueue(wa, boltccl::TransferDirection::Send, dsrc, ta, n, 0, framed, 1)
                                              : enqueue(wa, boltccl::TransferDirection::Send, ssrc, ta, n, 65536, framed, 1);
        boltccl::TransferWork rv = (variant < 2) ? enqueue(wb, boltccl::TransferDirection::Recv, sdst, tb, n, 65536, framed, 1)
                                               : enqueue(wb, boltccl::TransferDirection::Recv, ddst, tb, n, 0, framed, 1);
        LIVE(s.wait_for(std::chrono::seconds(30)) && rv.wait_for(std::chrono::seconds(30)));
        INV(!s.has_error() && !rv.has_error());
        INV(dst == src);
        INV(!p.a->failed() && !p.b->failed());
    }
}

static void test_concurrent_p2p_and_collective_transports()
{
    Pair p;
    // Two transports per rank (P2P channel 0, collective channel 1), each used full duplex from its own pair of lane threads.
    VerbsStreamTransport a_p2p(p.a, 0, "a-p2p"), a_coll(p.a, 1, "a-coll"), b_p2p(p.b, 0, "b-p2p"), b_coll(p.b, 1, "b-coll");
    std::atomic<int> bad{0};
    auto sender = [&](boltccl::Transport &t, unsigned seed, int count) {
        for (int i = 0; i < count; ++i)
        {
            auto d = pattern(1 + (seed * 977 + i * 31337) % 40000, seed * 1000 + i);
            t.send(d.data(), d.size());
        }
    };
    auto receiver = [&](boltccl::Transport &t, unsigned seed, int count) {
        for (int i = 0; i < count; ++i)
        {
            const std::size_t n = 1 + (seed * 977 + i * 31337) % 40000;
            std::vector<std::uint8_t> got(n);
            // Receive in two calls of different sizes than the sender used.
            const std::size_t first = n / 3;
            if (first > 0) t.recv(got.data(), first);
            t.recv(got.data() + first, n - first);
            if (got != pattern(n, seed * 1000 + i)) ++bad;
        }
    };
    std::vector<std::thread> th;
    th.emplace_back(sender, std::ref(a_p2p), 1, 25);
    th.emplace_back(receiver, std::ref(b_p2p), 1, 25);
    th.emplace_back(sender, std::ref(b_p2p), 2, 25);
    th.emplace_back(receiver, std::ref(a_p2p), 2, 25);
    th.emplace_back(sender, std::ref(a_coll), 3, 25);
    th.emplace_back(receiver, std::ref(b_coll), 3, 25);
    th.emplace_back(sender, std::ref(b_coll), 4, 25);
    th.emplace_back(receiver, std::ref(a_coll), 4, 25);
    for (auto &t : th) t.join();
    INV(bad == 0);
    INV(!p.a->failed() && !p.b->failed());
    const boltccl::TransportCapabilities c = a_p2p.capabilities();
    INV(c.reliable && c.ordered && c.supports_registered_memory && !c.supports_direct_device_memory);
    INV(a_p2p.peer_name() == "a-p2p");
}

// The combined framed receive switched off (it is on by default): the payload receive is posted only after the header passed.
static LinkConfig separate_cfg()
{
    LinkConfig c = default_cfg();
    c.combined_framed_recv = false;
    return c;
}

static void test_framed_validation_gates_payload()
{
    Pair p(separate_cfg());
    VerbsStreamTransport ta(p.a, 0, "a"), tb(p.b, 0, "b");
    auto payload = pattern(100000, 1);
    std::uint8_t header[16] = {1, 2, 3};
    std::atomic<bool> sender_threw{false};
    std::thread sender([&] {
        try
        {
            ta.send_framed(header, sizeof(header), payload.data(), payload.size());
        }
        catch (const boltccl::Error &e)
        {
            sender_threw = std::string(e.what()).rfind("aborted:", 0) == 0 && e.code() == boltccl::ErrorCode::Aborted;
        }
    });
    std::vector<std::uint8_t> hdr(16), got(payload.size());
    bool validate_threw = false;
    try
    {
        tb.recv_framed(hdr.data(), 16, got.data(), got.size(), [](const void *) { throw std::runtime_error("bad header"); });
    }
    catch (const std::runtime_error &)
    {
        validate_threw = true;
    }
    INV(validate_threw);
    // The payload receive was never posted, so no payload byte was accepted: the sender is still blocked on its payload send.
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    INV(p.a->stats().data_bytes_sent == 16);
    tb.abort("receiver rejected the frame"); // wakes the blocked sender with "aborted: ..."
    sender.join();
    INV(sender_threw);
}

static LinkConfig combined_cfg()
{
    LinkConfig c = default_cfg();
    c.combined_framed_recv = true;
    return c;
}

// The switch is local: every combination of the two ends exchanges framed messages, in both directions at once.
static void test_combined_framed_receive_mixed_ends()
{
    for (const int ends : {1, 2, 3})
    {
        Pair p(ends & 1 ? combined_cfg() : separate_cfg(), ends & 2 ? combined_cfg() : separate_cfg());
        VerbsStreamTransport a0(p.a, 0, "a"), b0(p.b, 0, "b"), a1(p.a, 1, "a"), b1(p.b, 1, "b");
        std::atomic<int> bad{0};
        auto send = [&](VerbsStreamTransport &t, unsigned seed) {
            for (unsigned i = 0; i < 50; ++i)
            {
                const auto v = pattern(1 + i * 397, seed + i);
                const std::uint64_t n = v.size();
                t.send_framed(&n, sizeof(n), v.data(), v.size());
            }
        };
        auto recv = [&](VerbsStreamTransport &t, unsigned seed) {
            for (unsigned i = 0; i < 50; ++i)
            {
                std::vector<std::uint8_t> v(1 + i * 397);
                std::uint64_t n = 0;
                t.recv_framed(&n, sizeof(n), v.data(), v.size(), [&](const void *) {
                    if (n != v.size()) ++bad;
                });
                if (v != pattern(v.size(), seed + i)) ++bad;
            }
        };
        std::thread t1([&] { send(a0, 100); }), t2([&] { recv(b0, 100); }), t3([&] { send(b1, 200); }), t4([&] { recv(a1, 200); });
        t1.join();
        t2.join();
        t3.join();
        t4.join();
        INV(bad == 0 && !p.a->failed() && !p.b->failed());
    }
}

// The caller gets the validator's own exception; the destination is untouched; the sender ends once the receiver aborts.
static void test_combined_framed_receive_rejection()
{
    Pair p(separate_cfg(), combined_cfg());
    VerbsStreamTransport ta(p.a, 0, "a"), tb(p.b, 0, "b");
    auto payload = pattern(100000, 1);
    std::uint8_t header[16] = {1, 2, 3};
    std::thread sender([&] {
        try
        {
            ta.send_framed(header, sizeof(header), payload.data(), payload.size());
        }
        catch (const boltccl::Error &)
        {
        }
    });
    std::vector<std::uint8_t> hdr(16), got(payload.size(), 0xa5);
    bool own_error = false;
    try
    {
        tb.recv_framed(hdr.data(), 16, got.data(), got.size(), [](const void *) { throw std::out_of_range("bad header"); });
    }
    catch (const std::out_of_range &e)
    {
        own_error = std::string(e.what()) == "bad header";
    }
    INV(own_error);
    tb.abort("receiver rejected the frame");
    sender.join();
    INV(std::all_of(got.begin(), got.end(), [](std::uint8_t x) { return x == 0xa5; }));
    bool later_refused = false;
    try
    {
        tb.recv_framed(hdr.data(), 16, got.data(), got.size(), [](const void *) {});
    }
    catch (const boltccl::Error &)
    {
        later_refused = true;
    }
    INV(later_refused);
}

static void test_combined_framed_receive_abort()
{
    for (int after_header = 0; after_header < 2; ++after_header)
    {
        Pair p(separate_cfg(), combined_cfg());
        VerbsStreamTransport ta(p.a, 0, "a"), tb(p.b, 0, "b");
        std::vector<std::uint8_t> hdr(16), got(5000);
        std::atomic<bool> checked{false}, aborted{false};
        std::thread receiver([&] {
            try
            {
                tb.recv_framed(hdr.data(), 16, got.data(), got.size(), [&](const void *) { checked = true; });
            }
            catch (const boltccl::Error &e)
            {
                aborted = e.code() == boltccl::ErrorCode::Aborted;
            }
        });
        if (after_header)
        {
            ta.send(hdr.data(), hdr.size());
            for (int i = 0; i < 5000 && !checked; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            INV(checked); // the header alone is enough for the check
        }
        else
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        tb.abort("stop");
        receiver.join();
        INV(aborted && checked == (after_header != 0));
    }
}

static void test_abort_wakes_blocked_calls()
{
    Pair p;
    VerbsStreamTransport ta(p.a, 0, "a"), tb(p.b, 1, "b");
    std::vector<std::uint8_t> buf(64);
    std::atomic<int> woke{0};
    auto blocked = [&](VerbsStreamTransport &t) {
        try
        {
            t.recv(buf.data(), buf.size());
        }
        catch (const boltccl::Error &e)
        {
            if (std::string(e.what()).rfind("aborted:", 0) == 0) ++woke;
        }
    };
    std::thread t1(blocked, std::ref(ta)); // a different channel than the aborter's: the abort is link-wide
    std::vector<std::uint8_t> buf2(64);
    std::thread t2([&] {
        try { tb.recv(buf2.data(), buf2.size()); } catch (const boltccl::Error &e) { if (std::string(e.what()).rfind("aborted:", 0) == 0) ++woke; }
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    ta.abort("communicator abort");
    t1.join();
    t2.join(); // the peer learns through the in-band Abort
    INV(woke == 2);
    INV(p.a->failure() == LinkErr::LocalAbort && p.b->failure() == LinkErr::PeerAborted);
    bool threw = false;
    try { ta.send(buf.data(), 1); } catch (const boltccl::Error &e) { threw = e.code() == boltccl::ErrorCode::Aborted; }
    INV(threw);
}

// The failure callback runs on the driving thread, so it can read that thread's own timer slack.
void test_poll_thread_timer_slack()
{
#ifdef __linux__
    const int process_slack = ::prctl(PR_GET_TIMERSLACK, 0, 0, 0, 0);
    for (const std::uint32_t asked : {0u, 1u})
    {
        LinkConfig c = default_cfg();
        c.poll_timer_slack_ns = asked;
        TestFabric fab(1);
        auto p = fab.make_pair();
        NegotiatedLink n;
        std::string why;
        INV(negotiate_link(local_link_params(c), local_link_params(c), n, why));
        auto link = std::make_shared<VerbsLink>(*p.first, fab, c, n);
        std::atomic<int> seen{-1};
        LinkRunner runner(link, nullptr, [&](LinkErr, const std::string &) { seen = ::prctl(PR_GET_TIMERSLACK, 0, 0, 0, 0); });
        link->fail_external("test");
        for (int i = 0; i < 2000 && seen < 0; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        runner.stop();
        INV(seen == (asked != 0 ? static_cast<int>(asked) : process_slack));
    }
    INV(::prctl(PR_GET_TIMERSLACK, 0, 0, 0, 0) == process_slack); // only the driving thread is changed
#endif
}

// The idle policy of the polling thread (BCCL-6B-3): Timed is the unchanged default (never spins), Spin never sleeps, Adaptive spins for at
// most its budget after the last activity and then sleeps again. Data is intact under each, and the counters tell them apart.
// The polling thread can be restricted to a CPU list of its own (a diagnostic): only that thread, not the process.
static void test_poll_thread_cpu_list()
{
#ifdef __linux__
    cpu_set_t process;
    CPU_ZERO(&process);
    INV(::sched_getaffinity(0, sizeof process, &process) == 0);
    int cpu = -1;
    for (int i = 0; i < CPU_SETSIZE && cpu < 0; ++i)
        if (CPU_ISSET(i, &process)) cpu = i;
    INV(cpu >= 0);
    LinkConfig c = default_cfg();
    c.poll_cpus = {cpu};
    TestFabric fab(1);
    auto p = fab.make_pair();
    NegotiatedLink n;
    std::string why;
    INV(negotiate_link(local_link_params(c), local_link_params(c), n, why));
    auto link = std::make_shared<VerbsLink>(*p.first, fab, c, n);
    std::atomic<int> only{-1};
    LinkRunner runner(link, nullptr, [&](LinkErr, const std::string &) {
        cpu_set_t mine;
        CPU_ZERO(&mine);
        ::sched_getaffinity(0, sizeof mine, &mine);
        only = (CPU_COUNT(&mine) == 1 && CPU_ISSET(cpu, &mine)) ? 1 : 0;
    });
    link->fail_external("test");
    for (int i = 0; i < 2000 && only < 0; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    runner.stop();
    INV(only == 1);
    cpu_set_t after;
    CPU_ZERO(&after);
    INV(::sched_getaffinity(0, sizeof after, &after) == 0 && CPU_COUNT(&after) == CPU_COUNT(&process)); // this thread (the caller) is unchanged
#endif
}

static void test_idle_policies()
{
    for (const LinkConfig::IdlePolicy policy : {LinkConfig::IdlePolicy::Timed, LinkConfig::IdlePolicy::Spin, LinkConfig::IdlePolicy::Adaptive})
    {
        LinkConfig c = default_cfg();
        c.poll_counters = true;
        c.idle_policy = policy;
        c.spin_budget_us = 2000;
        Pair p(c);
        for (int round = 0; round < 3; ++round)
        {
            auto src = pattern(100000, 5 + round);
            std::vector<std::uint8_t> dst(src.size());
            StreamOpPtr s, r;
            INV(p.b->post_recv(0, dst.data(), dst.size(), r) == LinkErr::Ok);
            INV(p.a->post_send(0, src.data(), src.size(), s) == LinkErr::Ok);
            INV(p.a->wait(s, 10000) && p.b->wait(r, 10000));
            INV(s->status() == OpStatus::Done && r->status() == OpStatus::Done && dst == src);
            std::this_thread::sleep_for(std::chrono::milliseconds(150)); // idle: a burst ends at the next activity, a budget runs out
        }
        const LinkStats st = p.a->stats();
        const std::uint64_t per = st.spin_episodes ? st.spin_ns / st.spin_episodes : 0;
        if (policy == LinkConfig::IdlePolicy::Timed)
            INV(st.spin_episodes == 0 && st.spin_passes == 0 && st.idle_waits > 0);
        else if (policy == LinkConfig::IdlePolicy::Spin)
            INV(st.spin_episodes >= 1 && st.spin_passes > 1000 && st.idle_waits == 0);
        else
        {
            INV(st.spin_episodes >= 1 && st.spin_passes > 0 && st.idle_waits > 0); // it spun, ran out of budget and went back to sleeping
            INV(per < 40000000);                                                    // a burst is bounded by the budget (2 ms) plus scheduling
        }
    }
}

// BCCL-6B-3 stage stamps: off, nothing is stamped; on, every stage of a round trip is counted and the parts stay within their wholes.
static void test_stage_stamps()
{
    for (const bool on : {false, true})
    {
        LinkConfig c = combined_cfg();
        c.poll_counters = on;
        Pair p(c);
        VerbsStreamTransport ta(p.a, 0, "a"), tb(p.b, 0, "b");
        std::atomic<int> bad{0};
        const int rounds = 40;
        std::thread peer([&] {
            for (int i = 0; i < rounds; ++i)
            {
                std::vector<std::uint8_t> v(4096 + (i % 2) * 65536);
                std::uint64_t n = 0;
                tb.recv_framed(&n, sizeof n, v.data(), v.size(), [&](const void *) {});
                tb.send_framed(&n, sizeof n, v.data(), v.size());
            }
        });
        for (int i = 0; i < rounds; ++i)
        {
            auto v = pattern(4096 + (i % 2) * 65536, 9 + i);
            std::vector<std::uint8_t> back(v.size());
            std::uint64_t n = v.size(), m = 0;
            ta.send_framed(&n, sizeof n, v.data(), v.size());
            ta.recv_framed(&m, sizeof m, back.data(), back.size(), [&](const void *) {});
            if (back != v || m != n) ++bad;
        }
        peer.join();
        INV(bad == 0);
        const LinkStats st = p.a->stats();
        INV(st.framed_recvs_posted == static_cast<std::uint64_t>(rounds)); // counted always: the combined path ran on every receive
        if (!on)
        {
            INV(st.post_calls == 0 && st.send_ops == 0 && st.recv_ops == 0 && st.tx_copies == 0 && st.rx_copies == 0 && st.wakes == 0 && st.ready_waits == 0 &&
                st.busy_passes == 0 && st.post_lock_wait_ns == 0 && st.wake_ns == 0 && st.head_checks == 0 &&
                st.send_pickup_ns == 0 && st.send_gate_peer_ns == 0 && st.send_gate_local_ns == 0 && st.send_gated_ops == 0 && st.window_grants == 0 && st.window_grant_ns == 0 &&
                st.detect_passes == 0 && st.detect_gap_ns == 0 && st.detect_timer_passes == 0 && st.detect_timer_gap_ns == 0 &&
                st.window_send_dones == 0 && st.window_send_done_ns == 0 && st.data_send_dones == 0 && st.data_send_done_ns == 0 && st.ctl_send_dones == 0 && st.ctl_send_done_ns == 0 &&
                st.detect_send_passes == 0 && st.detect_recv_passes == 0);
            continue;
        }
        INV(st.post_calls >= static_cast<std::uint64_t>(rounds) * 3); // one header and one payload send and one framed receive per round
        INV(st.send_ops >= static_cast<std::uint64_t>(rounds) * 2 && st.recv_ops >= static_cast<std::uint64_t>(rounds));
        INV(st.tx_copies >= st.send_ops && st.rx_copies >= st.recv_ops && st.head_checks == static_cast<std::uint64_t>(rounds));
        INV(st.wakes + st.ready_waits >= static_cast<std::uint64_t>(rounds) * 3);
        INV(st.busy_passes > 0 && st.busy_pass_ns > 0);
        // the parts are inside their wholes
        INV(st.tx_copy_ns <= st.send_wire_ns);
        INV(st.rx_copy_ns + st.head_check_ns <= st.recv_deliver_ns);
        INV(st.tx_copy_ns > 0 && st.rx_copy_ns > 0);
        INV(st.wakes == 0 || st.wake_ns > 0);
        // BCCL-6C: the handoff of a send is exactly its pickup plus the time a window held it back (peer part, then local part); the window grants are a subset of the announcements
        INV(st.send_pickup_ns + st.send_gate_peer_ns + st.send_gate_local_ns == st.send_handoff_ns);
        INV(st.send_gated_ops <= st.send_ops);
        INV(st.send_gated_ops == 0 || st.send_gate_peer_ns > 0);
        const LinkStats sb = p.b->stats();
        INV(sb.window_grants > 0 && sb.window_grants <= sb.window_msgs_sent && sb.window_grant_ns > 0);
        INV(st.window_grants <= st.window_msgs_sent);
        // BCCL-6C: completions were found after passes that found none, the timer-ended part is a part of the whole, and a bound is longer than nothing
        INV(st.detect_passes > 0 && st.detect_gap_ns > 0);
        INV(st.detect_timer_passes <= st.detect_passes && st.detect_timer_gap_ns <= st.detect_gap_ns);
        // BCCL-6D: every send that completed was counted once, by kind; the data and window sends of this traffic completed; a bound split by kind is within the whole
        INV(st.window_send_dones + st.data_send_dones + st.ctl_send_dones == st.send_wcs);
        INV(st.data_send_dones >= static_cast<std::uint64_t>(rounds) * 2 && st.window_send_dones > 0);
        INV(st.data_send_done_ns > 0 && st.window_send_done_ns > 0);
        INV(st.detect_send_passes <= st.detect_passes && st.detect_recv_passes <= st.detect_passes && st.detect_send_gap_ns <= st.detect_gap_ns && st.detect_recv_gap_ns <= st.detect_gap_ns);
    }
}

// BCCL-6C: both send operations of a framed message that waits for a late receiver are gated by the peer's window, and neither is booked as picked up late (the payload sits behind the
// header in the queue; stamping only the head of the queue books its whole wait as pickup).
static void test_send_gate_split()
{
    LinkConfig c = combined_cfg();
    c.poll_counters = true;
    Pair p(c);
    VerbsStreamTransport ta(p.a, 0, "a"), tb(p.b, 0, "b");
    std::vector<std::uint8_t> v = pattern(4096, 5), back(4096);
    std::uint64_t n = v.size(), m = 0;
    std::thread sender([&] { ta.send_framed(&n, sizeof n, v.data(), v.size()); });
    std::this_thread::sleep_for(std::chrono::milliseconds(80)); // nothing is posted to receive yet: no window
    tb.recv_framed(&m, sizeof m, back.data(), back.size(), [&](const void *) {});
    sender.join();
    INV(back == v && m == n);
    const LinkStats st = p.a->stats();
    INV(st.send_ops == 2);
    INV(st.send_gated_ops == 2);                       // the header and the payload were both held back by the window
    INV(st.send_gate_peer_ns >= 2 * 50'000'000ull);    // each waited for most of the 80 ms
    INV(st.send_pickup_ns < 2 * 20'000'000ull);        // and was seen by the polling thread at once
    INV(st.send_pickup_ns + st.send_gate_peer_ns + st.send_gate_local_ns == st.send_handoff_ns);
}

// BCCL-6C: completion detection under the timed policy. A receiver whose polling thread sleeps by its timer between messages that arrive 3 ms apart finds each message after a timer-ended
// idle wait, and the bound it records is a few timer periods, far below the 3 ms spacing it would be if the bound ignored the passes in between.
static void test_detect_bound()
{
    LinkConfig c = combined_cfg();
    c.poll_counters = true;
    c.idle_policy = LinkConfig::IdlePolicy::Timed;
    Pair p(c);
    VerbsStreamTransport ta(p.a, 0, "a"), tb(p.b, 0, "b");
    const int rounds = 30;
    std::thread rx([&] {
        std::vector<std::uint8_t> v(1024);
        std::uint64_t n = 0;
        for (int i = 0; i < rounds; ++i) tb.recv_framed(&n, sizeof n, v.data(), v.size(), [&](const void *) {});
    });
    auto v = pattern(1024, 3);
    std::uint64_t n = v.size();
    for (int i = 0; i < rounds; ++i)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
        ta.send_framed(&n, sizeof n, v.data(), v.size());
    }
    rx.join();
    const LinkStats st = p.b->stats();
    INV(st.idle_waits > 0);
    INV(st.detect_timer_passes > 0 && st.detect_timer_passes <= st.detect_passes);
    INV(st.detect_timer_gap_ns <= st.detect_gap_ns);
    INV(st.detect_passes >= static_cast<std::uint64_t>(rounds) / 2);
    INV(st.detect_gap_ns / st.detect_passes < 2'000'000ull); // the mean bound is under 2 ms: the previous pass is the reference, not the previous message
}

// BCCL-6D: the Events idle policy. The polling thread arms the completion queue, makes one more pass, and sleeps until an event, a post or the timeout.
static LinkConfig events_cfg(std::uint32_t timeout_us)
{
    LinkConfig c = combined_cfg();
    c.poll_counters = true;
    c.idle_policy = LinkConfig::IdlePolicy::Events;
    c.event_timeout_us = timeout_us;
    return c;
}

// Ping-pong with random pauses, the timeout (100 ms) so long that a completion that did not wake a sleeping thread would stall the run; both queue pairs of the mock refuse to report entries that
// were already queued when the arm was made (the worst case), so only the pass after the arm can find a completion that landed between the last poll and the arm.
static void test_events_pingpong()
{
    for (const bool report_unread : {true, false})
    {
        Pair p(events_cfg(100000));
        p.qa->set_events_report_unread(report_unread);
        p.qb->set_events_report_unread(report_unread);
        VerbsStreamTransport ta(p.a, 0, "a"), tb(p.b, 0, "b");
        const int rounds = 300;
        std::atomic<int> bad{0};
        const auto t0 = std::chrono::steady_clock::now();
        std::thread peer([&] {
            for (int i = 0; i < rounds; ++i)
            {
                std::vector<std::uint8_t> v(1024 + (i % 3) * 8192);
                std::uint64_t n = 0;
                tb.recv_framed(&n, sizeof n, v.data(), v.size(), [&](const void *) {});
                tb.send_framed(&n, sizeof n, v.data(), v.size());
            }
        });
        std::mt19937 rng(7);
        for (int i = 0; i < rounds; ++i)
        {
            auto v = pattern(1024 + (i % 3) * 8192, 11 + i);
            std::vector<std::uint8_t> back(v.size());
            std::uint64_t n = v.size(), m = 0;
            if (rng() % 3 == 0) std::this_thread::sleep_for(std::chrono::microseconds(rng() % 400));
            ta.send_framed(&n, sizeof n, v.data(), v.size());
            ta.recv_framed(&m, sizeof m, back.data(), back.size(), [&](const void *) {});
            if (back != v || m != n) ++bad;
        }
        peer.join();
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        INV(bad == 0);
        INV(secs < 2.0); // one completion that did not wake its thread costs 100 ms
        for (const LinkStats st : {p.a->stats(), p.b->stats()})
        {
            INV(st.event_arms > 0 && st.event_waits > 0);
            INV(st.events_taken > 0);
            INV(st.event_timeouts_with_work == 0);
            INV(st.event_errors == 0);
            INV(st.event_cq_send_work > 0 && st.event_cq_recv_work > 0); // events wake the thread for send completions and for receives
            INV(st.event_timeout_send_work + st.event_timeout_recv_work == 0);
        }
        INV(p.qa->events_fired() > 0 && p.qb->events_fired() > 0);
    }
}

// A post by a caller wakes a sleeping thread at once (the timeout is 2 s), and a thread asleep for the whole timeout is woken for the shutdown.
static void test_events_post_and_shutdown()
{
    const auto t0 = std::chrono::steady_clock::now();
    {
        Pair p(events_cfg(2000000));
        VerbsStreamTransport ta(p.a, 0, "a"), tb(p.b, 0, "b");
        std::this_thread::sleep_for(std::chrono::milliseconds(60)); // both threads are asleep, armed
        const auto t1 = std::chrono::steady_clock::now();
        auto v = pattern(2048, 4);
        std::vector<std::uint8_t> back(v.size());
        std::uint64_t n = v.size(), m = 0;
        std::thread peer([&] { tb.recv_framed(&m, sizeof m, back.data(), back.size(), [&](const void *) {}); });
        ta.send_framed(&n, sizeof n, v.data(), v.size());
        peer.join();
        INV(back == v && m == n);
        INV(std::chrono::steady_clock::now() - t1 < std::chrono::milliseconds(500));
        const LinkStats sa = p.a->stats(), sb = p.b->stats();
        INV(sa.event_timeouts == 0 && sb.event_timeouts == 0); // nothing waited for a timeout
        INV(sa.event_wakeups_kick > 0); // the post of the sender woke it (an event could not have)
        std::this_thread::sleep_for(std::chrono::milliseconds(60));
    } // the runners stop here: asleep with a 2 s timeout
    INV(std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(1500));
}

// Mixed policies on the two ends (the policy is local: nothing of it is exchanged or compared), both ways round, with data in both directions.
static void test_events_mixed_ends()
{
    for (const bool events_first : {true, false})
    {
        LinkConfig ev = events_cfg(100000), timed = combined_cfg();
        timed.poll_counters = true;
        {   // nothing of the idle policy is exchanged: the negotiation answers the same in both directions, as the bootstrap asks it
            NegotiatedLink n1, n2;
            std::string why;
            INV(negotiate_link(local_link_params(ev), local_link_params(timed), n1, why) && negotiate_link(local_link_params(timed), local_link_params(ev), n2, why));
        }
        Pair p(events_first ? ev : timed, events_first ? timed : ev);
        VerbsStreamTransport ta(p.a, 0, "a"), tb(p.b, 0, "b");
        std::atomic<int> bad{0};
        std::thread peer([&] {
            for (int i = 0; i < 100; ++i)
            {
                std::vector<std::uint8_t> v(2048);
                std::uint64_t n = 0;
                tb.recv_framed(&n, sizeof n, v.data(), v.size(), [&](const void *) {});
                tb.send_framed(&n, sizeof n, v.data(), v.size());
            }
        });
        for (int i = 0; i < 100; ++i)
        {
            auto v = pattern(2048, 5 + i);
            std::vector<std::uint8_t> back(v.size());
            std::uint64_t n = v.size(), m = 0;
            ta.send_framed(&n, sizeof n, v.data(), v.size());
            ta.recv_framed(&m, sizeof m, back.data(), back.size(), [&](const void *) {});
            if (back != v || m != n) ++bad;
        }
        peer.join();
        INV(bad == 0);
        const LinkStats se = (events_first ? p.a : p.b)->stats(), st = (events_first ? p.b : p.a)->stats();
        INV(se.event_arms > 0 && se.event_waits > 0 && st.event_arms == 0 && st.event_waits == 0);
    }
}

// An event descriptor that reports an error would end every wait at once: the link counts it once and goes on with the timed sleep, with the traffic unharmed.
static void test_events_broken_descriptor()
{
    Pair p(events_cfg(100000));
    p.qa->set_events_broken();
    VerbsStreamTransport ta(p.a, 0, "a"), tb(p.b, 0, "b");
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    auto v = pattern(2048, 9);
    std::vector<std::uint8_t> back(v.size());
    std::uint64_t n = v.size(), m = 0;
    std::thread peer([&] { tb.recv_framed(&m, sizeof m, back.data(), back.size(), [&](const void *) {}); });
    ta.send_framed(&n, sizeof n, v.data(), v.size());
    peer.join();
    INV(back == v && m == n);
    const LinkStats sa = p.a->stats();
    INV(sa.event_errors == 1);          // counted once, not once per wait
    INV(sa.event_waits <= 3);           // and no wait loop on the broken descriptor
    INV(!p.a->events_available() && p.b->events_available());
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    INV(p.a->stats().event_waits == sa.event_waits); // the thread does not come back to the events
}

// An arm that fails is counted once and is not tried again: the thread goes on as the timed policy, the transfer completes, and the other end still has its events.
static void test_events_arm_failure()
{
    Pair p(events_cfg(100000));
    p.qa->set_arm_failure(38);
    VerbsStreamTransport ta(p.a, 0, "a"), tb(p.b, 0, "b");
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    for (int round = 0; round < 3; ++round)
    {
        auto v = pattern(2048, static_cast<std::uint8_t>(9 + round));
        std::vector<std::uint8_t> back(v.size());
        std::uint64_t n = v.size(), m = 0;
        std::thread peer([&] { tb.recv_framed(&m, sizeof m, back.data(), back.size(), [&](const void *) {}); });
        ta.send_framed(&n, sizeof n, v.data(), v.size());
        peer.join();
        INV(back == v && m == n);
    }
    const LinkStats sa = p.a->stats();
    // the runner is already going when the failure is set, so one arm may have worked first; every later pass finds events unavailable: one error, however many passes
    INV(sa.event_errors == 1 && sa.event_arms <= 1);
    const std::uint64_t waits = sa.event_waits;
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    INV(p.a->stats().event_errors == 1 && p.a->stats().event_waits <= waits + 1);
    INV(!p.a->events_available() && p.b->events_available());
    INV(p.b->stats().event_errors == 0);
}

// Without the Events policy the new counters stay zero; an endpoint without events is not given the policy.
static void test_events_off_and_unsupported()
{
    for (const auto policy : {LinkConfig::IdlePolicy::Timed, LinkConfig::IdlePolicy::Spin})
    {
        LinkConfig c = combined_cfg();
        c.poll_counters = true;
        c.idle_policy = policy;
        Pair p(c);
        VerbsStreamTransport ta(p.a, 0, "a"), tb(p.b, 0, "b");
        auto v = pattern(1024, 2);
        std::vector<std::uint8_t> back(v.size());
        std::uint64_t n = v.size(), m = 0;
        std::thread peer([&] { tb.recv_framed(&m, sizeof m, back.data(), back.size(), [&](const void *) {}); });
        ta.send_framed(&n, sizeof n, v.data(), v.size());
        peer.join();
        const LinkStats st = p.a->stats();
        INV(st.event_arms == 0 && st.event_waits == 0 && st.events_taken == 0 && st.event_timeouts == 0);
        INV(!p.a->events_available());
    }
}

// BCCL-7A: the "close" report line states how the link ended: destroyed without a close (active), closed by the Goodbye exchange, and closed by the shutdown deadline because
// the peer never answered (the abrupt peer exit, which must stay visible: failure = shutdown_timeout, peer_goodbye = 0).
static std::string close_line(const std::string &path)
{
    std::ifstream in(path);
    std::string line, last;
    while (std::getline(in, line))
        if (line.find("\"event\":\"close\"") != std::string::npos) last = line;
    return last;
}
static bool has(const std::string &s, const char *x) { return s.find(x) != std::string::npos; }

static void test_link_close_outcome()
{
    const std::string prefix = (std::filesystem::temp_directory_path() / ("boltccl-link-close-test-" + std::to_string(static_cast<long>(::getpid())))).string();
    const std::string path = prefix + "." + std::to_string(static_cast<long>(::getpid()));
    // 1. destroyed without any close
    std::filesystem::remove(path);
    {
        LinkConfig c = default_cfg();
        c.report_prefix = prefix;
        Pair p(c, default_cfg());
    }
    std::string l = close_line(path);
    INV(has(l, "\"state\":\"active\"") && has(l, "\"goodbye_sent\":0") && has(l, "\"peer_goodbye\":0") && has(l, "\"failure\":\"ok\"") && has(l, "\"quiescent\":1"));
    // 2. an orderly close on both sides: the Goodbye exchange completed
    std::filesystem::remove(path);
    {
        LinkConfig c = default_cfg();
        c.report_prefix = prefix;
        Pair p(c, default_cfg());
        p.a->close(steady_ms());
        p.b->close(steady_ms());
        for (int i = 0; i < 400 && !(p.a->closed() && p.b->closed()); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        INV(p.a->closed() && p.b->closed());
    }
    l = close_line(path);
    INV(has(l, "\"state\":\"closed\"") && has(l, "\"goodbye_sent\":1") && has(l, "\"peer_goodbye\":1") && has(l, "\"failure\":\"ok\""));
    // 3. the peer's side stops answering: this side's close ends at the shutdown deadline, and says so
    std::filesystem::remove(path);
    {
        LinkConfig c = default_cfg();
        c.report_prefix = prefix;
        c.shutdown_timeout_ms = 200;
        Pair p(c, default_cfg());
        p.rb->stop();   // the peer's link is no longer driven: no Goodbye comes back
        p.a->close(steady_ms());
        for (int i = 0; i < 400 && !p.a->closed(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        INV(p.a->closed());
    }
    l = close_line(path);
    INV(has(l, "\"state\":\"closed\"") && has(l, "\"peer_goodbye\":0") && has(l, "\"failure\":\"shutdown_timeout\""));
    // 4. the send completions never arrive (a device that does not complete): the record shows work the device still owned when the link was destroyed
    std::filesystem::remove(path);
    {
        LinkConfig c = default_cfg();
        c.report_prefix = prefix;
        c.shutdown_timeout_ms = 200;
        Pair p(c, default_cfg());
        p.qa->hold_completions(true, /*sends=*/true, /*recvs=*/false);
        p.a->close(steady_ms());   // the Goodbye is posted and its completion is withheld
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    l = close_line(path);
    INV(!has(l, "\"posted_sends_at_destroy\":0") && has(l, "\"state\":\"closing\"") && has(l, "\"goodbye_sent\":1"));
    std::filesystem::remove(path);
}

// TN3205 audit, memory deregistration: a registration that cannot be removed is reported to the owner of the memory, the memory is never freed while it is registered, and the close
// record says whether the pools were released. Normal teardown (control and failure), partial initialisation (control and failure).
static void test_deregistration_failure()
{
    const std::string prefix = (std::filesystem::temp_directory_path() / ("boltccl-dereg-test-" + std::to_string(static_cast<long>(::getpid())))).string();
    const std::string path = prefix + "." + std::to_string(static_cast<long>(::getpid()));
    for (bool fail : {false, true})
    {
        std::filesystem::remove(path);
        LinkConfig c = default_cfg();
        c.report_prefix = prefix;
        Pair p(c, default_cfg());
        INV(p.fab.region_count() == 4);
        if (fail) p.fab.fail_unregister(2);                  // the first link's two deregistrations fail
        p.ra.reset();
        p.a.reset();                                         // the first link is destroyed: its close record is written
        const std::string l = close_line(path);
        if (!fail)
        {
            INV(has(l, "\"pools_released\":1") && has(l, "\"dereg_error\":0"));
            INV(p.fab.region_count() == 2 && p.fab.unregister_failures() == 0);
        }
        else
        {
            INV(has(l, "\"pools_released\":0") && has(l, "\"dereg_error\":16") && has(l, "\"quiescent\":1")); // EBUSY: the pools were kept
            INV(p.fab.region_count() == 4 && p.fab.unregister_failures() == 2);                                  // both registrations are still active, so the memory was not freed
        }
    }
    std::filesystem::remove(path);
    // Partial initialisation: the receive pool cannot be registered (the fabric holds one region); the send pool's registration is removed, or, when that fails, it stays.
    for (bool fail : {false, true})
    {
        TestFabric fab(1, 1);
        auto qp = fab.make_pair();
        LinkConfig c = default_cfg();
        NegotiatedLink n;
        std::string why;
        negotiate_link(local_link_params(c), local_link_params(c), n, why);
        if (fail) fab.fail_unregister(1);
        bool threw = false;
        try { VerbsLink l(*qp.first, fab, c, n); }
        catch (const boltccl::Error &e) { threw = e.code() == boltccl::ErrorCode::ResourceExhausted; }
        INV(threw);
        INV(fab.region_count() == (fail ? 1u : 0u)); // control: nothing registered is left; failure: the registration is still active and its pool was not freed
    }
}

// BOLTCCL_VERBS_LINK_REPORT: a link that is destroyed writes which path it ran, once, as one JSON line per process.
static void test_link_report()
{
    const std::string prefix = (std::filesystem::temp_directory_path() / ("boltccl-link-report-test-" + std::to_string(static_cast<long>(::getpid())))).string();
    const std::string path = prefix + "." + std::to_string(static_cast<long>(::getpid()));
    std::filesystem::remove(path);
    for (const bool combined : {true, false})
    {
        {
            LinkConfig c = default_cfg();
            c.combined_framed_recv = combined;
            c.report_prefix = prefix;
            c.idle_policy = LinkConfig::IdlePolicy::Adaptive;
            c.spin_budget_us = 123;
            Pair p(c, default_cfg()); // only the first link reports
            VerbsStreamTransport ta(p.a, 0, "a"), tb(p.b, 0, "b");
            std::thread t([&] { // the reporting link is the receiving one
                const auto v = pattern(1000, 3);
                const std::uint64_t n = v.size();
                tb.send_framed(&n, sizeof n, v.data(), v.size());
            });
            std::vector<std::uint8_t> v(1000);
            std::uint64_t n = 0;
            ta.recv_framed(&n, sizeof n, v.data(), v.size(), [&](const void *) {});
            t.join();
        }
        std::ifstream in(path);
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        INV(!text.empty());
        INV(text.find("{\"event\":\"open\",\"leased\":0") != std::string::npos);
        INV(text.find(combined ? "\"combined_framed_recv\":1" : "\"combined_framed_recv\":0") != std::string::npos);
        INV(text.find("\"idle_policy\":2,\"spin_us\":123") != std::string::npos);
        INV(text.find("{\"event\":\"close\"") != std::string::npos);
        // the combined path announces itself at the first framed receive and counts them at the close; the plain path does neither
        INV((text.find("\"event\":\"first_framed_recv\"") != std::string::npos) == combined);
        INV(text.find(combined ? "\"framed_recvs_posted\":1," : "\"framed_recvs_posted\":0,") != std::string::npos);
        std::filesystem::remove(path);
    }
    // no prefix: no file
    {
        Pair p(default_cfg());
    }
    INV(!std::filesystem::exists(path));
}

// BCCL-7K, under the REAL progress thread (the link tests tick progress() by hand): a link that failed after answering the peer's Goodbye and is then closed by its owner waits for the answer's completion
// (the queue pair is NOT moved to error with it posted), and finishes promptly when it arrives: the runner keeps driving a Failed link until closed(), under the timed and the Events idle policy alike.
static void failed_link_close_real_runner(const LinkConfig &cfg)
{
    Pair p(cfg, cfg);
    p.qa->hold_completions(true, /*sends=*/true, /*recvs=*/false); // the device holds the completion of the answer
    p.b->close(steady_ms());                                         // the peer says Goodbye first: this side answers and fails with peer_closed
    for (int i = 0; i < 400 && !p.a->failed(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    INV(p.a->failed() && p.a->failure() == LinkErr::PeerClosed);
    p.a->close(steady_ms());                                         // the application's close of the failed link
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    INV(!p.a->closed());                                             // it waits: the answer is still posted
    INV(!p.qa->in_error());                                          // and the queue pair was not moved to error under it
    const auto t0 = std::chrono::steady_clock::now();
    p.qa->hold_completions(false);
    for (int i = 0; i < 1000 && !p.a->closed(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(2));
    INV(p.a->closed());
    INV(std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(1000)); // promptly: well inside the 2 s shutdown bound (not a deadline close)
    INV(p.a->pools_quiescent());
}
static void test_failed_link_close_real_runner_timed() { failed_link_close_real_runner(default_cfg()); }
static void test_failed_link_close_real_runner_events() { failed_link_close_real_runner(events_cfg(50000)); }

// Communicator destruction with operations pending: blocked receives on both channels end with an error when the owner closes the link, none hangs, and the link is quiescent.
static void test_close_with_pending_operations_real_runner()
{
    const std::string prefix = (std::filesystem::temp_directory_path() / ("boltccl-7k-pending-" + std::to_string(static_cast<long>(::getpid())))).string();
    const std::string path = prefix + "." + std::to_string(static_cast<long>(::getpid()));
    std::filesystem::remove(path);
    {
        LinkConfig c = default_cfg();
        c.report_prefix = prefix;
        Pair p(c, default_cfg());
        VerbsStreamTransport ta(p.a, 0, "a"), ta1(p.a, 1, "a1");
        std::vector<std::uint8_t> b0(64), b1(64);
        std::atomic<int> ended{0};
        auto blocked = [&](VerbsStreamTransport &t, std::vector<std::uint8_t> &b) {
            try { t.recv(b.data(), b.size()); } catch (const boltccl::Error &) { ++ended; }
        };
        std::thread t0(blocked, std::ref(ta), std::ref(b0)), t1(blocked, std::ref(ta1), std::ref(b1));
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        p.a->close(steady_ms());
        for (int i = 0; i < 400 && ended < 2; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        INV(ended == 2);
        t0.join();
        t1.join();
        for (int i = 0; i < 400 && !p.a->closed(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        INV(p.a->closed());
    }
    const std::string l = close_line(path);
    INV(has(l, "\"quiescent\":1") && has(l, "\"posted_sends_at_destroy\":0"));
    std::filesystem::remove(path);
}

// Repeated create, exchange and destroy, with every close order (one side first, the other first, both): every close record says quiescent with nothing posted, and the byte totals of the two sides agree.
static void test_repeated_create_destroy_real_runner()
{
    const std::string prefix = (std::filesystem::temp_directory_path() / ("boltccl-7k-repeat-" + std::to_string(static_cast<long>(::getpid())))).string();
    const std::string path = prefix + "." + std::to_string(static_cast<long>(::getpid()));
    std::filesystem::remove(path);
    const int rounds = 30;
    for (int r = 0; r < rounds; ++r)
    {
        LinkConfig c = default_cfg();
        c.report_prefix = prefix;
        Pair p(c, c);
        VerbsStreamTransport ta(p.a, 0, "a"), tb(p.b, 0, "b");
        auto v = pattern(3000 + r * 97, r);
        std::vector<std::uint8_t> back(v.size());
        std::uint64_t n = v.size(), m = 0;
        std::thread peer([&] { tb.recv_framed(&m, sizeof m, back.data(), back.size(), [&](const void *) {}); });
        ta.send_framed(&n, sizeof n, v.data(), v.size());
        peer.join();
        INV(back == v);
        switch (r % 3)
        {
        case 0: p.a->close(steady_ms()); break;
        case 1: p.b->close(steady_ms()); break;
        default: p.a->close(steady_ms()); p.b->close(steady_ms()); break;
        }
        for (int i = 0; i < 1000 && !(p.a->closed() && p.b->closed()); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(2));
        p.a->close(steady_ms()); // the second to close, whatever its state (Failed after the peer's Goodbye)
        p.b->close(steady_ms());
        for (int i = 0; i < 1500 && !(p.a->closed() && p.b->closed()); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(2));
        INV(p.a->closed() && p.b->closed());
        for (int i = 0; i < 250 && !(p.a->pools_quiescent() && p.b->pools_quiescent()); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(2)); // the flushed receives are collected after the close (the session waits for them the same way)
        INV(p.a->pools_quiescent() && p.b->pools_quiescent());
    }
    std::ifstream in(path);
    std::string line;
    int closes = 0, quiescent = 0, posted0 = 0;
    while (std::getline(in, line))
        if (has(line, "\"event\":\"close\""))
        {
            ++closes;
            quiescent += has(line, "\"quiescent\":1");
            posted0 += has(line, "\"posted_sends_at_destroy\":0");
        }
    INV(closes == 2 * rounds && quiescent == closes && posted0 == closes);
    std::filesystem::remove(path);
}

// Peer loss during a staged send over the real link: the peer's link fails while a large send is in flight; the send request ends with an error (no hang), and this side's link closes quiescent.
static void test_peer_loss_during_staged_send_real_runner()
{
    Pair p;
    VerbsStreamTransport ta(p.a, 0, "a");
    boltccl::TensorCommWorker wa(2, 8, true);
    const std::size_t n = 24u << 20;
    auto src = pattern(n, 5);
    StagedBackend ssrc(src.data(), n);
    boltccl::TransferWork s = enqueue(wa, boltccl::TransferDirection::Send, ssrc, ta, n, 65536, true, 1); // nobody receives: the window fills and the send blocks
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    p.b->fail_external("peer lost");
    LIVE(s.wait_for(std::chrono::seconds(10)));
    INV(s.has_error());
    p.a->close(steady_ms());
    for (int i = 0; i < 1500 && !p.a->closed(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(2));
    INV(p.a->closed());
    for (int i = 0; i < 250 && !p.a->pools_quiescent(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(2));
    INV(p.a->pools_quiescent());
}


// R1+P: the posted-receive capability over the mock fabric. Two receives are posted before anything is sent; the data of two sends lands in post order; a blocking recv() after
// the posts receives the bytes after them; and with two receives outstanding an abort ends both (terminal) before the buffers may be reused.
static void test_posted_recv_fifo_and_abort()
{
    {
        Pair p;
        VerbsStreamTransport ta(p.a, 0, "a"), tb(p.b, 0, "b");
        std::vector<std::uint8_t> r1(3000, 0), r2(5000, 0), r3(700, 0), s1(3000), s2(5000), s3(700);
        for (std::size_t i = 0; i < s1.size(); ++i) s1[i] = static_cast<std::uint8_t>(i * 7 + 1);
        for (std::size_t i = 0; i < s2.size(); ++i) s2[i] = static_cast<std::uint8_t>(i * 11 + 5);
        for (std::size_t i = 0; i < s3.size(); ++i) s3[i] = static_cast<std::uint8_t>(i * 13 + 9);
        auto a1 = tb.post_recv(r1.data(), r1.size());
        auto a2 = tb.post_recv(r2.data(), r2.size());
        INV(a1 && a2);
        ta.send(s1.data(), s1.size());
        ta.send(s2.data(), s2.size());
        std::thread sender3([&] { ta.send(s3.data(), s3.size()); }); // its window is granted by the blocking receive below, so it cannot be sent from this thread first
        tb.recv(r3.data(), r3.size()); // a blocking receive after the posts takes the bytes after them
        sender3.join();
        a1->wait();
        a2->wait();
        INV(r1 == s1 && r2 == s2 && r3 == s3);
    }
    {
        Pair p;
        VerbsStreamTransport ta(p.a, 0, "a"), tb(p.b, 0, "b");
        std::vector<std::uint8_t> r1(3000, 0), r2(5000, 0);
        auto a1 = tb.post_recv(r1.data(), r1.size());
        auto a2 = tb.post_recv(r2.data(), r2.size());
        std::this_thread::sleep_for(std::chrono::milliseconds(50)); // nothing was sent: both are outstanding
        tb.abort("the owner gives up");
        a1->wait_terminal();
        a2->wait_terminal(); // terminal: the buffers are no longer written
        bool threw1 = false, threw2 = false;
        try { a1->wait(); } catch (const boltccl::Error &e) { threw1 = e.code() == boltccl::ErrorCode::Aborted; }
        try { a2->wait(); } catch (const boltccl::Error &e) { threw2 = e.code() == boltccl::ErrorCode::Aborted; }
        INV(threw1 && threw2);
        (void)ta;
    }
}

// R1+P through the real workers over the mock fabric: a staged receiver with its receive posted ahead (three slots, the real chunk geometry: 2 MiB chunks and a tail) against an
// unmodified blocking sender. Wire compatibility is that the sender needs nothing new and the bytes arrive exactly; the failure variants end both sides without a hang and leave the
// link (or, on a leased channel, the other channel) in the state the same failure leaves it in today.
namespace
{
constexpr std::size_t kAheadChunk = 2u << 20;
constexpr std::size_t kAheadBytes = 3 * kAheadChunk + 28672;

class FailingStagedBackend final : public boltccl::AsyncMemoryBackend
{
public:
    FailingStagedBackend(void *p, std::size_t fail_at) : p_(static_cast<std::uint8_t *>(p)), fail_at_(fail_at) {}
    void stage_source_chunk(const boltccl::Chunk &, void *) override { std::abort(); }
    void commit_destination_chunk(const boltccl::Chunk &c, const void *staging) override
    {
        if (fail_at_ >= c.offset && fail_at_ < c.offset + c.size) throw boltccl::Error(boltccl::ErrorCode::DeviceError, "injected commit failure");
        std::memcpy(p_ + c.offset, staging, c.size);
    }

private:
    std::uint8_t *p_;
    std::size_t fail_at_;
};

boltccl::TransferWork enqueue_ahead(boltccl::TensorCommWorker &w, boltccl::AsyncMemoryBackend &be, boltccl::Transport &t, std::shared_ptr<boltccl::detail::RecvProgress> progress)
{
    boltccl::TransferRequest r;
    r.transfer_id = 7;
    r.direction = boltccl::TransferDirection::Recv;
    r.backend = &be;
    r.transport = &t;
    r.total_bytes = kAheadBytes;
    r.chunk_hint = kAheadChunk;
    r.progress = std::move(progress);
    r.pool_depth = 3;
    r.recv_ahead = true;
    return w.enqueue(std::move(r));
}
} // namespace

static void posted_ahead_native(bool leased, int variant) // variant 0: success, 1: commit fails at chunk 1, 2: the owner aborts with two receives outstanding and nothing sent
{
    LinkConfig cfg = default_cfg();
    if (leased)
    {
        cfg.link_version = kLinkVersionLeased;
        cfg.channels = 32;
    }
    Pair p(cfg);
    if (leased)
    {
        INV(p.a->lease_open(0, 1) == LinkErr::Ok);
        INV(p.b->lease_open(0, 1) == LinkErr::Ok);
    }
    VerbsStreamTransport ta(p.a, 0, "a", leased), tb(p.b, 0, "b", leased);
    boltccl::TensorCommWorker wa(2, 8, true), wb(2, 8, true);
    auto src = pattern(kAheadBytes, 91);
    std::vector<std::uint8_t> dst(kAheadBytes, 0);
    DirectBackend dsrc(src.data(), kAheadBytes);
    StagedBackend sdst(dst.data(), kAheadBytes);
    FailingStagedBackend fdst(dst.data(), kAheadChunk + 5);
    auto progress = std::make_shared<boltccl::detail::RecvProgress>();
    boltccl::AsyncMemoryBackend &receiver = variant == 1 ? static_cast<boltccl::AsyncMemoryBackend &>(fdst) : static_cast<boltccl::AsyncMemoryBackend &>(sdst);
    boltccl::TransferWork rv = enqueue_ahead(wb, receiver, tb, progress);
    std::optional<boltccl::TransferWork> sw;
    if (variant != 2) sw = enqueue(wa, boltccl::TransferDirection::Send, dsrc, ta, kAheadBytes, 0, false, 1);
    if (variant == 0)
    {
        LIVE(sw->wait_for(std::chrono::seconds(30)) && rv.wait_for(std::chrono::seconds(30)));
        INV(!sw->has_error() && !rv.has_error());
        INV(dst == src);
        INV(progress->committed() == kAheadBytes);
        INV(!p.a->failed() && !p.b->failed());
        return;
    }
    if (variant == 1)
    {
        // The staging stage failed; the receive its network stage waits in is interrupted by the owner (here: the test, as the collective does).
        LIVE(progress->wait_for(kAheadBytes, std::chrono::seconds(30)) && progress->failed());
        tb.abort("the owner interrupts the exchange");
    }
    else
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(100)); // both receives are outstanding, nothing was sent
        tb.abort("the owner gives up");
    }
    LIVE(rv.wait_for(std::chrono::seconds(30)));
    INV(rv.has_error());
    if (variant == 1) INV(rv.error_code() == boltccl::ErrorCode::DeviceError); // the commit failure, not the abort that followed
    if (sw) LIVE(sw->wait_for(std::chrono::seconds(30))); // the peer learns of the abort and its send ends
    if (leased)
    {
        INV(p.b->channel_info(0).local_closed && !p.b->failed()); // only the channel was closed
    }
    else
        INV(p.b->failed());
}

static void test_posted_ahead_native_success() { posted_ahead_native(false, 0); }
static void test_posted_ahead_native_commit_failure() { posted_ahead_native(false, 1); }
static void test_posted_ahead_native_abort() { posted_ahead_native(false, 2); }
static void test_posted_ahead_leased_success() { posted_ahead_native(true, 0); }
static void test_posted_ahead_leased_commit_failure() { posted_ahead_native(true, 1); }
static void test_posted_ahead_leased_abort() { posted_ahead_native(true, 2); }

// R1+P in the product's own setting: the real two-rank pipelined all_reduce (detail::run_n2_all_reduce_pipeline) over the mock fabric, both ranks on real workers and real
// VerbsStreamTransports of one link: the staged root at level 2 of BOLTCCL_ALLREDUCE_RECV_AHEAD (two receives posted on the channel while its results are sent back on the same channel),
// an unmodified non-root (its sends and its in-place result receives), both bucket geometries of the T3L workload, repeated, exact results. The commit-failure variant ends both ranks.
namespace
{
constexpr std::size_t kElem4 = 4;

std::int32_t word4(const std::uint8_t *p, std::size_t i)
{
    std::int32_t v;
    std::memcpy(&v, p + i * kElem4, kElem4);
    return v;
}

struct AllReduceCase
{
    std::size_t total, chunk;
};

// Returns the pair (root code, non-root code); Success = no exception.
std::pair<boltccl::ErrorCode, boltccl::ErrorCode> run_allreduce_over_link(bool leased, const AllReduceCase &c, int rounds, std::size_t fail_commit_at)
{
    LinkConfig cfg = default_cfg();
    if (leased)
    {
        cfg.link_version = kLinkVersionLeased;
        cfg.channels = 32;
    }
    Pair p(cfg);
    if (leased)
    {
        INV(p.a->lease_open(0, 1) == LinkErr::Ok);
        INV(p.b->lease_open(0, 1) == LinkErr::Ok);
    }
    VerbsStreamTransport ta(p.a, 0, "root", leased), tb(p.b, 0, "peer", leased);
    boltccl::TensorCommWorker wa(2, boltccl::TensorCommWorker::kUnboundedAdmission, true), wb(2, boltccl::TensorCommWorker::kUnboundedAdmission, true);
    const std::size_t n = c.total / kElem4;
    std::pair<boltccl::ErrorCode, boltccl::ErrorCode> codes{boltccl::ErrorCode::Success, boltccl::ErrorCode::Success};
    for (int round = 0; round < rounds; ++round)
    {
        std::vector<std::uint8_t> root_primary(c.total), root_scratch(c.total, 0), peer_buf(c.total), expect(c.total);
        for (std::size_t i = 0; i < n; ++i)
        {
            const std::int32_t r = static_cast<std::int32_t>(i * 2654435761u + static_cast<unsigned>(round)), q = static_cast<std::int32_t>(i * 40503u + 7u * static_cast<unsigned>(round) + 1u);
            const std::int32_t sum = static_cast<std::int32_t>(static_cast<std::uint32_t>(r) + static_cast<std::uint32_t>(q));
            std::memcpy(root_primary.data() + i * kElem4, &r, kElem4);
            std::memcpy(peer_buf.data() + i * kElem4, &q, kElem4);
            std::memcpy(expect.data() + i * kElem4, &sum, kElem4);
        }
        FailingStagedBackend root_scratch_be(root_scratch.data(), fail_commit_at);
        StagedBackend root_primary_be(root_primary.data(), c.total), peer_be(peer_buf.data(), c.total);
        auto reduce = [&](std::size_t off, std::size_t elements) {
            for (std::size_t i = 0; i < elements; ++i)
            {
                const std::int32_t r = word4(root_primary.data() + off, i), q = word4(root_scratch.data() + off, i);
                const std::int32_t sum = static_cast<std::int32_t>(static_cast<std::uint32_t>(r) + static_cast<std::uint32_t>(q));
                std::memcpy(root_primary.data() + off + i * kElem4, &sum, kElem4);
            }
        };
        std::atomic<int> fatal_a{0}, fatal_b{0};
        const std::function<void(const std::string &)> fa = [&](const std::string &why) { fatal_a.fetch_add(1); wa.abort(why); ta.abort(why); };
        const std::function<void(const std::string &)> fb = [&](const std::string &why) { fatal_b.fetch_add(1); wb.abort(why); tb.abort(why); };
        boltccl::ErrorCode ra = boltccl::ErrorCode::Success, rb = boltccl::ErrorCode::Success;
        std::thread peer([&] {
            try { boltccl::detail::run_n2_all_reduce_pipeline(wb, tb, false, peer_be, peer_be, c.total, c.chunk, kElem4, nullptr, "all_reduce", fb); }
            catch (const boltccl::Error &e) { rb = e.code(); }
        });
        try { boltccl::detail::run_n2_all_reduce_pipeline(wa, ta, true, root_scratch_be, root_primary_be, c.total, c.chunk, kElem4, reduce, "all_reduce", fa); }
        catch (const boltccl::Error &e) { ra = e.code(); }
        peer.join();
        codes = {ra, rb};
        if (fail_commit_at != static_cast<std::size_t>(-1)) return codes;
        INV(ra == boltccl::ErrorCode::Success && rb == boltccl::ErrorCode::Success);
        INV(root_primary == expect);
        INV(peer_buf == expect);
        INV(fatal_a == 0 && fatal_b == 0);
    }
    INV(!p.a->failed() && !p.b->failed());
    return codes;
}
} // namespace

static void test_all_reduce_recv_ahead_over_link()
{
    ::setenv("BOLTCCL_ALLREDUCE_RECV_AHEAD", "2", 1); // read once, at the first all_reduce of the process
    const std::size_t none = static_cast<std::size_t>(-1);
    const AllReduceCase a{3 * (2u << 20) + 28672, 2u << 20}, b{8 * 524800, 524800};
    for (bool leased : {false, true})
    {
        g_current = std::string("all_reduce over the link, geometry A, leased=") + (leased ? "1" : "0");
        run_allreduce_over_link(leased, a, 3, none);
        g_current = std::string("all_reduce over the link, geometry B, leased=") + (leased ? "1" : "0");
        run_allreduce_over_link(leased, b, 3, none);
    }
}

// R1+P together with send-ahead (S1a): the root's result goes back as ONE staged send request while two receives are posted on the same channel, at the default 4096-byte slots. The
// switches are read once per process at the first all_reduce, so this test needs its own process with BOLTCCL_ALLREDUCE_SEND_AHEAD=1 in the environment (a ctest entry does that); in the
// ordinary sweep it declines, so that it cannot pass without the switch having taken effect.
static void test_all_reduce_send_ahead_over_link()
{
    const char *v = std::getenv("BOLTCCL_ALLREDUCE_SEND_AHEAD");
    if (v == nullptr || std::string(v) != "1")
    {
        std::printf("all_reduce_send_ahead_over_link: skipped (needs its own process with BOLTCCL_ALLREDUCE_SEND_AHEAD=1)\n");
        return;
    }
    ::setenv("BOLTCCL_ALLREDUCE_RECV_AHEAD", "2", 1);
    const std::size_t none = static_cast<std::size_t>(-1);
    const AllReduceCase a{3 * (2u << 20) + 28672, 2u << 20}, b{8 * 524800, 524800};
    for (bool leased : {false, true})
    {
        g_current = std::string("all_reduce with send-ahead, geometry A, leased=") + (leased ? "1" : "0");
        run_allreduce_over_link(leased, a, 3, none);
        g_current = std::string("all_reduce with send-ahead, geometry B, leased=") + (leased ? "1" : "0");
        run_allreduce_over_link(leased, b, 3, none);
    }
}

static void test_all_reduce_recv_ahead_commit_failure_over_link()
{
    ::setenv("BOLTCCL_ALLREDUCE_RECV_AHEAD", "2", 1);
    const AllReduceCase a{3 * (2u << 20) + 28672, 2u << 20};
    for (bool leased : {false, true})
    {
        g_current = std::string("all_reduce commit failure over the link, leased=") + (leased ? "1" : "0");
        const auto codes = run_allreduce_over_link(leased, a, 1, (2u << 20) + 5); // the second chunk's commit fails at the root
        INV(codes.first == boltccl::ErrorCode::DeviceError); // the root reports the device failure, not the abort that followed
        INV(codes.second != boltccl::ErrorCode::Success);    // the peer's call ended with an error (the abort reached it), it did not hang
    }
}

static const Test kTests[] = {
    {"all_reduce_recv_ahead_over_link", test_all_reduce_recv_ahead_over_link},
    {"all_reduce_send_ahead_over_link", test_all_reduce_send_ahead_over_link},
    {"all_reduce_recv_ahead_commit_failure_over_link", test_all_reduce_recv_ahead_commit_failure_over_link},
    {"posted_ahead_native_success", test_posted_ahead_native_success},
    {"posted_ahead_native_commit_failure", test_posted_ahead_native_commit_failure},
    {"posted_ahead_native_abort", test_posted_ahead_native_abort},
    {"posted_ahead_leased_success", test_posted_ahead_leased_success},
    {"posted_ahead_leased_commit_failure", test_posted_ahead_leased_commit_failure},
    {"posted_ahead_leased_abort", test_posted_ahead_leased_abort},
    {"posted_recv_fifo_and_abort", test_posted_recv_fifo_and_abort},
    {"stage_stamps", test_stage_stamps},
    {"send_gate_split", test_send_gate_split},
    {"detect_bound", test_detect_bound},
    {"events_pingpong", test_events_pingpong},
    {"events_post_and_shutdown", test_events_post_and_shutdown},
    {"events_mixed_ends", test_events_mixed_ends},
    {"events_broken_descriptor", test_events_broken_descriptor},
    {"events_arm_failure", test_events_arm_failure},
    {"events_off_and_unsupported", test_events_off_and_unsupported},
    {"deregistration_failure", test_deregistration_failure},
    {"link_report", test_link_report},
    {"link_close_outcome", test_link_close_outcome},
    {"idle_policies", test_idle_policies},
    {"poll_thread_cpu_list", test_poll_thread_cpu_list},
    {"poll_thread_timer_slack", test_poll_thread_timer_slack},
    {"mixed_direct_and_staged_workers", test_mixed_direct_and_staged_workers},
    {"concurrent_p2p_and_collective_transports", test_concurrent_p2p_and_collective_transports},
    {"framed_validation_gates_payload", test_framed_validation_gates_payload},
    {"abort_wakes_blocked_calls", test_abort_wakes_blocked_calls},
    {"combined_framed_receive_mixed_ends", test_combined_framed_receive_mixed_ends},
    {"combined_framed_receive_rejection", test_combined_framed_receive_rejection},
    {"combined_framed_receive_abort", test_combined_framed_receive_abort},
    {"failed_link_close_real_runner_timed", test_failed_link_close_real_runner_timed},
    {"failed_link_close_real_runner_events", test_failed_link_close_real_runner_events},
    {"close_with_pending_operations_real_runner", test_close_with_pending_operations_real_runner},
    {"repeated_create_destroy_real_runner", test_repeated_create_destroy_real_runner},
    {"peer_loss_during_staged_send_real_runner", test_peer_loss_during_staged_send_real_runner},
};

int main(int argc, char **argv)
{
    return run_tests(kTests, sizeof(kTests) / sizeof(kTests[0]), argc, argv);
}
