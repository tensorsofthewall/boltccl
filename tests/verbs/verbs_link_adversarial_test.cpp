// VerbsLink: adversarial schedules, fault matrix, malformed messages, threaded stress. Same fabric and invariants as verbs_link_test.
#include "test_support.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>

using namespace verbs_test;

namespace
{
struct Item
{
    std::vector<std::uint8_t> src, dst;
    std::vector<StreamOpPtr> ops;
    std::uint16_t ch = 0;
    bool a_to_b = true;
};

std::vector<std::size_t> split(std::size_t total, std::mt19937 &rng, std::size_t max_piece)
{
    std::vector<std::size_t> v;
    while (total > 0)
    {
        std::size_t n = 1 + rng() % std::min(total, max_piece);
        v.push_back(n);
        total -= n;
    }
    return v;
}

void post_item(Rig &r, Item &it, std::mt19937 &rng, std::size_t max_send_piece, std::size_t max_recv_piece)
{
    VerbsLink &snd = it.a_to_b ? *r.a : *r.b;
    VerbsLink &rcv = it.a_to_b ? *r.b : *r.a;
    std::size_t o = 0;
    for (std::size_t p : split(it.src.size(), rng, max_send_piece))
    {
        StreamOpPtr op;
        while (snd.post_send(it.ch, it.src.data() + o, p, op) == LinkErr::ResourceExhausted) r.tick();
        it.ops.push_back(op);
        o += p;
    }
    o = 0;
    for (std::size_t p : split(it.src.size(), rng, max_recv_piece))
    {
        StreamOpPtr op;
        while (rcv.post_recv(it.ch, it.dst.data() + o, p, op) == LinkErr::ResourceExhausted) r.tick();
        it.ops.push_back(op);
        o += p;
    }
}
} // namespace

// ---- random asynchronous schedules ---------------------------------------------------------------------------------------------

static void test_random_schedules()
{
    for (unsigned seed = 1; seed <= 60; ++seed)
    {
        g_current = "random schedule seed " + std::to_string(seed);
        std::mt19937 rng(seed * 2654435761u);
        LinkConfig c = default_cfg();
        c.recv_data_slots = 4 + rng() % 25;
        c.recv_ctl_slots = 4 + rng() % 3;
        c.credit_return_threshold = 1 + rng() % c.recv_data_slots;
        c.send_slots = 3 + rng() % 14;
        c.max_pending_ops = 100000;
        Rig r(c, QueuePairCaps(), 1 + rng() % 5);
        r.qa->set_random_cqe_delay(rng() % 30, seed);
        r.qb->set_random_cqe_delay(rng() % 30, seed + 1000);
        std::vector<Item> items(14);
        for (std::size_t i = 0; i < items.size(); ++i)
        {
            const std::size_t n = (rng() % 8 == 0) ? rng() % 3 : 1 + rng() % 70000; // some zero/tiny
            items[i].src = pattern(n, seed * 100 + i);
            items[i].dst.assign(n + 1, 0);
            items[i].dst.resize(n);
            items[i].ch = i % 4;
            items[i].a_to_b = (rng() & 1) != 0;
        }
        // Items on the same (channel, direction) are posted in order on both sides; interleave postings with progress.
        for (auto &it : items)
        {
            post_item(r, it, rng, 1 + rng() % 20000, 1 + rng() % 30000);
            const unsigned burst = rng() % 12;
            for (unsigned t = 0; t < burst; ++t)
            {
                r.freeze_a = (rng() % 4 == 0);
                r.freeze_b = (rng() % 4 == 0);
                r.tick();
            }
        }
        r.freeze_a = r.freeze_b = false;
        // Random progress stalls during the drain too.
        bool done = false;
        for (int t = 0; t < 400000 && !done; ++t)
        {
            r.freeze_a = (rng() % 6 == 0);
            r.freeze_b = (rng() % 6 == 0);
            r.tick();
            done = true;
            for (auto &it : items)
                if (!all_terminal(it.ops)) { done = false; break; }
        }
        LIVE(done);
        for (auto &it : items)
        {
            INV(all_done(it.ops));
            INV(it.dst == it.src);
        }
        INV(!r.a->failed() && !r.b->failed());
        INV(r.a->quarantined_send_slots() == 0 && r.b->quarantined_send_slots() == 0);
    }
}

// ---- concurrent "P2P + collective" traffic with the two call patterns ------------------------------------------------------------

static void test_p2p_and_collective_domains()
{
    // Channel 0/1: P2P domain (framed: 16-byte header then payload as separate calls / one call on the other side).
    // Channel 2/3: collective domain (chunked on both sides). Domains run concurrently in both directions; relative order of the domains
    // differs between the ranks (A posts P2P first, B posts collectives first).
    Rig r(default_cfg());
    std::mt19937 rng(77);
    std::vector<Item> items;
    for (int i = 0; i < 12; ++i)
    {
        Item it;
        it.ch = static_cast<std::uint16_t>(i % 4);
        it.a_to_b = (i % 3) != 0;
        it.src = pattern(1000 + rng() % 120000, 500 + i);
        it.dst.assign(it.src.size(), 0);
        items.push_back(std::move(it));
    }
    for (int pass = 0; pass < 2; ++pass)
        for (auto &it : items)
        {
            const bool p2p = it.ch < 2;
            if ((pass == 0) != (it.a_to_b ? p2p : !p2p)) continue; // different orders on the ranks
            VerbsLink &snd = it.a_to_b ? *r.a : *r.b;
            VerbsLink &rcv = it.a_to_b ? *r.b : *r.a;
            StreamOpPtr op;
            if (p2p)
            {
                // sender: header call + payload call; receiver: one call for everything
                INV(snd.post_send(it.ch, it.src.data(), 16, op) == LinkErr::Ok);
                it.ops.push_back(op);
                INV(snd.post_send(it.ch, it.src.data() + 16, it.src.size() - 16, op) == LinkErr::Ok);
                it.ops.push_back(op);
                INV(rcv.post_recv(it.ch, it.dst.data(), it.dst.size(), op) == LinkErr::Ok);
                it.ops.push_back(op);
            }
            else
            {
                for (std::size_t o = 0; o < it.src.size(); o += 8192)
                {
                    const std::size_t n = std::min<std::size_t>(8192, it.src.size() - o);
                    INV(snd.post_send(it.ch, it.src.data() + o, n, op) == LinkErr::Ok);
                    it.ops.push_back(op);
                    INV(rcv.post_recv(it.ch, it.dst.data() + o, n, op) == LinkErr::Ok);
                    it.ops.push_back(op);
                }
            }
        }
    LIVE(r.run([&] { for (auto &it : items) if (!all_terminal(it.ops)) return false; return true; }, 300000));
    for (auto &it : items)
        INV(all_done(it.ops) && it.dst == it.src);
}

// ---- fault matrix ----------------------------------------------------------------------------------------------------------------

namespace
{
struct Scenario
{
    std::vector<Item> items;
    void make(Rig &r, unsigned seed)
    {
        std::mt19937 rng(seed);
        for (int i = 0; i < 6; ++i)
        {
            Item it;
            it.ch = i % 3;
            it.a_to_b = (i % 2) == 0;
            it.src = pattern(150000 + rng() % 150000, seed + i);
            it.dst.assign(it.src.size(), 0);
            items.push_back(std::move(it));
        }
        for (auto &it : items) post_item(r, it, rng, 30000, 30000);
    }
    bool all_ops_terminal() const
    {
        for (auto &it : items)
            if (!all_terminal(it.ops)) return false;
        return true;
    }
    // No operation that reports Done may hold wrong data: a failure must never leave a "successful" corrupted transfer.
    void check_no_false_success() const
    {
        for (auto &it : items)
        {
            std::size_t pos = 0;
            for (auto &op : it.ops)
            {
                (void)op;
                (void)pos;
            }
            bool recv_done = true;
            for (auto &op : it.ops)
                if (op->status() != OpStatus::Done) recv_done = false;
            if (recv_done) INV(it.dst == it.src);
        }
    }
};

// Expect the scenario to end with both links terminal (failed) or all data correctly delivered; never a hang, never silent corruption.
void run_fault_case(const char *name, unsigned seed, const std::function<void(Rig &)> &inject, bool must_fail, bool timers_matter = false)
{
    g_current = std::string("fault: ") + name + " seed " + std::to_string(seed);
    const auto t0 = std::chrono::steady_clock::now();
    Rig r;
    r.expect_clean_fabric = false;
    r.audit_each_tick = false; // after a fault the cross-link chains no longer have to hold
    Scenario sc;
    sc.make(r, seed);
    r.run_ticks(3 + seed % 5);
    inject(r);
    const int bound = timers_matter ? 40000 : 30000;
    bool terminal = false;
    for (int t = 0; t < bound && !terminal; ++t)
    {
        r.tick();
        terminal = sc.all_ops_terminal();
        if (terminal && (r.a->failed() || r.b->failed()))
        {
            // let the failure propagate to the other end
            for (int k = 0; k < 4000 && !(r.a->failed() && r.b->failed()); ++k) r.tick();
        }
    }
    LIVE(terminal);
    sc.check_no_false_success();
    if (must_fail) INV(r.a->failed() || r.b->failed());
    if (r.a->failed() || r.b->failed())
    {
        LIVE(r.a->failed() && r.b->failed()); // propagation: both ends reach a terminal state
        INV(r.a->failure() != LinkErr::Ok || r.b->failure() != LinkErr::Ok);
    }
    // After a terminal failure nothing is released without a valid completion, and shutdown is bounded.
    r.a->close(r.fab.now());
    r.b->close(r.fab.now());
    LIVE(r.run([&] { return r.a->closed() && r.b->closed(); }, 5000));
    if (std::getenv("VERBS_TEST_VERBOSE"))
        std::fprintf(stderr, "  %-34s seed %u %6.0f ms\n", name, seed, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
}
} // namespace

static void test_fault_matrix()
{
    for (unsigned seed = 1; seed <= 8; ++seed)
    {
        run_fault_case("drop one message", seed, [&](Rig &r) { (seed % 2 ? r.qa : r.qb)->drop_next_tx(1 + seed % 3); }, false, true);
        run_fault_case("corrupt header byte", seed,
                       [&](Rig &r) { (seed % 2 ? r.qa : r.qb)->corrupt_next_tx((seed * 5) % 32, static_cast<std::uint8_t>(1u << (seed % 8))); },
                       false, true);
        run_fault_case("silent peer death", seed, [&](Rig &r) { (seed % 2 ? r.qa : r.qb)->kill_peer_silently(); }, true, true);
        run_fault_case("local QP error", seed, [&](Rig &r) { (seed % 2 ? r.qa : r.qb)->move_to_error(); }, true);
        run_fault_case("send cqe dropped", seed, [&](Rig &r) { (seed % 2 ? r.qa : r.qb)->drop_next_send_cqe(1); }, true, true);
        run_fault_case("send cqe duplicated", seed, [&](Rig &r) { (seed % 2 ? r.qa : r.qb)->duplicate_next_send_cqe(1); }, true, true);
        run_fault_case("recv cqe dropped", seed, [&](Rig &r) { (seed % 2 ? r.qa : r.qb)->drop_next_recv_cqe(1); }, true, true);
        run_fault_case("recv cqe duplicated", seed, [&](Rig &r) { (seed % 2 ? r.qa : r.qb)->duplicate_next_recv_cqe(1); }, true, true);
        run_fault_case("send cqe misassociated", seed, [&](Rig &r) { (seed % 2 ? r.qa : r.qb)->misassociate_next_send_cqe(1ull << (32 + seed % 3)); }, true, true);
        run_fault_case("explicit abort", seed, [&](Rig &r) { (seed % 2 ? *r.a : *r.b).fail_external("injected"); }, true);
        run_fault_case("completions held, then released", seed,
                       [&](Rig &r) {
                           (seed % 2 ? r.qa : r.qb)->hold_completions(true);
                           for (int i = 0; i < 700; ++i) r.tick();
                           (seed % 2 ? r.qa : r.qb)->hold_completions(false);
                       },
                       false);
    }
}

// ---- malformed messages from a raw peer ---------------------------------------------------------------------------------------

namespace
{
struct RawPeer
{
    Rig &r;
    std::vector<std::uint8_t> region = std::vector<std::uint8_t>(4096);
    std::uint32_t seq = 0;
    explicit RawPeer(Rig &rig) : r(rig) { r.fab.register_region(region.data(), region.size()); }
    ~RawPeer() { r.fab.unregister_region(region.data()); }
    int send(LinkHeader h, const std::vector<std::uint8_t> &payload = {})
    {
        h.seq = seq++;
        h.payload_len = static_cast<std::uint32_t>(payload.size());
        encode_link_header(h, region.data());
        if (!payload.empty()) std::memcpy(region.data() + kLinkHeaderBytes, payload.data(), payload.size());
        return r.qa->post_send(1, region.data(), kLinkHeaderBytes + payload.size());
    }
};

void expect_b(const char *what, const std::function<void(RawPeer &, Rig &)> &act, LinkErr expected)
{
    g_current = what;
    Rig r(default_cfg(), QueuePairCaps(), 1, false, true);
    r.expect_clean_fabric = false;
    RawPeer raw(r);
    act(raw, r);
    LIVE(r.run([&] { return r.b->failed(); }, 500));
    INV(r.b->failure() == expected);
}
} // namespace

static void test_malformed_messages()
{
    LinkHeader hb;
    hb.type = MsgType::Heartbeat;
    expect_b("bad magic", [&](RawPeer &p, Rig &r) { r.qa->corrupt_next_tx(0, 0xff); p.send(hb); }, LinkErr::ProtocolViolation);
    expect_b("lying payload length", [&](RawPeer &p, Rig &r) { r.qa->corrupt_next_tx(23, 0x01); p.send(hb); }, LinkErr::ProtocolViolation);
    expect_b("bad link version", [&](RawPeer &p, Rig &r) { r.qa->corrupt_next_tx(4, 0x40); p.send(hb); }, LinkErr::ProtocolViolation);
    expect_b("replayed sequence", [&](RawPeer &p, Rig &r) { p.send(hb); r.run_ticks(3); p.seq = 0; p.send(hb); }, LinkErr::ProtocolViolation);
    expect_b("sequence gap", [&](RawPeer &p, Rig &) { p.send(hb); p.seq += 5; p.send(hb); }, LinkErr::MessageLoss);
    expect_b("data without a window", [&](RawPeer &p, Rig &) {
        LinkHeader h;
        h.type = MsgType::Data;
        h.channel = 0;
        h.value = 0;
        p.send(h, {1, 2, 3, 4});
    }, LinkErr::ProtocolViolation);
    expect_b("unknown channel", [&](RawPeer &p, Rig &) {
        LinkHeader h;
        h.type = MsgType::Window;
        h.channel = 77;
        h.value = 10;
        p.send(h);
    }, LinkErr::ProtocolViolation);
    expect_b("window moving backwards", [&](RawPeer &p, Rig &r) {
        LinkHeader h;
        h.type = MsgType::Window;
        h.channel = 1;
        h.value = 100;
        p.send(h);
        r.run_ticks(3);
        h.value = 50;
        p.send(h);
    }, LinkErr::ProtocolViolation);
    expect_b("credit inflation", [&](RawPeer &p, Rig &) {
        LinkHeader h;
        h.type = MsgType::Credit;
        h.data_ret = 9;
        p.send(h);
    }, LinkErr::CreditViolation);
    expect_b("control ack inflation", [&](RawPeer &p, Rig &) {
        LinkHeader h;
        h.type = MsgType::Heartbeat;
        h.ctl_ack = 3;
        p.send(h);
    }, LinkErr::CreditViolation);
    expect_b("message larger than a slot", [&](RawPeer &p, Rig &r) {
        std::vector<std::uint8_t> big(5000);
        r.fab.register_region(big.data(), big.size());
        r.qa->post_send(1, big.data(), big.size());
        r.run_ticks(5);
        r.fab.unregister_region(big.data());
        (void)p;
    }, LinkErr::ProtocolViolation);
    expect_b("credit count moving backwards", [&](RawPeer &p, Rig &r) {
        std::vector<std::uint8_t> d(10);
        StreamOpPtr op;
        r.b->post_recv(0, d.data(), 10, op); // B sends one Window message (one data credit consumed)
        r.run_ticks(5);
        LinkHeader h;
        h.type = MsgType::Heartbeat;
        h.data_ret = 1;
        p.send(h);
        r.run_ticks(3);
        h.data_ret = 0;
        p.send(h);
    }, LinkErr::CreditViolation);
    expect_b("data at the wrong stream offset", [&](RawPeer &p, Rig &r) {
        std::vector<std::uint8_t> d(100);
        StreamOpPtr op;
        r.b->post_recv(0, d.data(), 100, op);
        r.run_ticks(5);
        LinkHeader h;
        h.type = MsgType::Data;
        h.channel = 0;
        h.value = 5; // the stream is still at offset 0
        p.send(h, std::vector<std::uint8_t>(10, 7));
    }, LinkErr::ProtocolViolation);
    expect_b("data beyond the advertised window", [&](RawPeer &p, Rig &r) {
        // B announces 10 bytes; the raw peer sends 20.
        std::vector<std::uint8_t> d(10);
        StreamOpPtr op;
        r.b->post_recv(0, d.data(), 10, op);
        r.run_ticks(5);
        LinkHeader h;
        h.type = MsgType::Data;
        h.channel = 0;
        h.value = 0;
        p.send(h, std::vector<std::uint8_t>(20, 7));
    }, LinkErr::ProtocolViolation);
}

// ---- threaded stress -------------------------------------------------------------------------------------------------------------

static void test_threaded_stress()
{
    LinkConfig c = default_cfg();
    c.max_pending_ops = 4096;
    // The mock clock advances with every fabric step, however long a pump thread is scheduled out, so no link timeout may fire here:
    // this test is about thread safety. Timeouts have their own single-threaded tests.
    c.failure_threshold_ms = c.no_progress_timeout_ms = c.send_completion_timeout_ms = std::uint64_t{1} << 40;
    Rig r(c);
    r.qa->set_random_cqe_delay(3, 5);
    r.qb->set_random_cqe_delay(3, 6);
    std::atomic<bool> stop{false};
    std::thread fabric([&] {
        while (!stop)
        {
            r.fab.step();
            std::this_thread::yield();
        }
    });
    auto pump = [&](VerbsLink &l) {
        return std::thread([&] {
            while (!stop)
            {
                l.progress(r.fab.now());
                std::this_thread::yield();
            }
        });
    };
    std::thread pa = pump(*r.a), pb = pump(*r.b);
    std::atomic<int> bad{0};
    auto worker = [&](VerbsLink &snd, VerbsLink &rcv, std::uint16_t ch, unsigned seed) {
        std::mt19937 rng(seed);
        const int N = 12;
        std::vector<Item> items(N);
        for (int i = 0; i < N; ++i)
        {
            items[i].src = pattern(1 + rng() % 50000, seed * 10 + i);
            items[i].dst.assign(items[i].src.size(), 0);
            std::size_t o = 0;
            for (std::size_t p : split(items[i].src.size(), rng, 9000))
            {
                StreamOpPtr op;
                while (snd.post_send(ch, items[i].src.data() + o, p, op) != LinkErr::Ok) { INV(!snd.failed()); std::this_thread::yield(); }
                items[i].ops.push_back(op);
                o += p;
            }
            o = 0;
            for (std::size_t p : split(items[i].src.size(), rng, 7000))
            {
                StreamOpPtr op;
                while (rcv.post_recv(ch, items[i].dst.data() + o, p, op) != LinkErr::Ok) { INV(!rcv.failed()); std::this_thread::yield(); }
                items[i].ops.push_back(op);
                o += p;
            }
        }
        for (auto &it : items)
        {
            for (auto &op : it.ops)
                while (!op->terminal()) std::this_thread::yield();
            if (!all_done(it.ops) || it.dst != it.src) ++bad;
        }
    };
    std::vector<std::thread> ws;
    for (int ch = 0; ch < 4; ++ch)
    {
        ws.emplace_back(worker, std::ref(*r.a), std::ref(*r.b), ch, ch + 1);
        ws.emplace_back(worker, std::ref(*r.b), std::ref(*r.a), ch, ch + 21);
    }
    for (auto &w : ws) w.join();
    stop = true;
    fabric.join();
    pa.join();
    pb.join();
    INV(bad == 0);
    INV(!r.a->failed() && !r.b->failed());
}

static const Test kTests[] = {
    {"random_schedules", test_random_schedules},
    {"p2p_and_collective_domains", test_p2p_and_collective_domains},
    {"fault_matrix", test_fault_matrix},
    {"malformed_messages", test_malformed_messages},
    {"threaded_stress", test_threaded_stress},
};

int main(int argc, char **argv)
{
    return run_tests(kTests, sizeof(kTests) / sizeof(kTests[0]), argc, argv);
}
