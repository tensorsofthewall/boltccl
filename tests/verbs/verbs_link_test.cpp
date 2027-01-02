// VerbsLink core: functional behaviour, byte-stream adaptation, credit accounting (B2), slot ownership (B2).
#include "test_support.hpp"

#include <thread>

using namespace verbs_test;

namespace
{
StreamOpPtr post_send(VerbsLink &l, std::uint16_t ch, const void *p, std::size_t n)
{
    StreamOpPtr op;
    INV(l.post_send(ch, p, n, op) == LinkErr::Ok);
    return op;
}
StreamOpPtr post_recv(VerbsLink &l, std::uint16_t ch, void *p, std::size_t n)
{
    StreamOpPtr op;
    INV(l.post_recv(ch, p, n, op) == LinkErr::Ok);
    return op;
}
std::vector<std::size_t> random_split(std::size_t total, std::mt19937 &rng, std::size_t max_piece)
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
} // namespace

// ---------------------------------------------------------------------------------------------------------------------------------
static void test_wire_and_negotiation()
{
    LinkHeader h;
    h.type = MsgType::Data;
    h.channel = 3;
    h.seq = 0xdeadbeef;
    h.data_ret = 5;
    h.ctl_ack = 6;
    h.value = 0x0102030405060708ull;
    h.payload_len = 20;
    std::uint8_t buf[kLinkHeaderBytes + 20] = {};
    encode_link_header(h, buf);
    LinkHeader d;
    std::string why;
    INV(decode_link_header(buf, sizeof(buf), d, why));
    INV(d.seq == h.seq && d.channel == 3 && d.data_ret == 5 && d.ctl_ack == 6 && d.value == h.value && d.payload_len == 20);
    INV(!decode_link_header(buf, sizeof(buf) - 1, d, why));
    INV(!decode_link_header(buf, 10, d, why));
    buf[4] = 9;
    INV(!decode_link_header(buf, sizeof(buf), d, why));
    buf[4] = kLinkVersion;
    buf[5] = 0;
    INV(!decode_link_header(buf, sizeof(buf), d, why));
    std::mt19937 rng(1);
    int accepted = 0;
    for (int i = 0; i < 20000; ++i)
    {
        std::vector<std::uint8_t> r(rng() % 80);
        for (auto &x : r) x = static_cast<std::uint8_t>(rng());
        if (decode_link_header(r.data(), r.size(), d, why)) ++accepted;
    }
    INV(accepted == 0);
    // Per-type field rules.
    std::uint8_t m[kLinkHeaderBytes] = {};
    LinkHeader w;
    w.type = MsgType::Data; // zero-length data is invalid
    w.payload_len = 0;
    encode_link_header(w, m);
    INV(!decode_link_header(m, sizeof(m), d, why));
    w.type = MsgType::Credit;
    w.channel = 2;
    encode_link_header(w, m);
    INV(!decode_link_header(m, sizeof(m), d, why));
    w.channel = 0;
    w.type = MsgType::Window;
    w.value = 77;
    encode_link_header(w, m);
    INV(decode_link_header(m, sizeof(m), d, why) && d.value == 77);

    LinkConfig c = default_cfg();
    LinkParams lp = local_link_params(c), rp = lp;
    NegotiatedLink n;
    INV(negotiate_link(lp, rp, n, why) && n.peer_data_credits == 28 && n.peer_ctl_slots == 4 && n.channels == 4);
    LinkParams bad = rp;
    bad.link_version = 2;
    INV(!negotiate_link(lp, bad, n, why));
    bad = rp;
    bad.slot_bytes = 8192;
    INV(!negotiate_link(lp, bad, n, why));
    bad = rp;
    bad.recv_ctl_slots = 3;
    INV(!negotiate_link(lp, bad, n, why));
    bad = rp;
    bad.channels = 2;
    INV(negotiate_link(lp, bad, n, why) && n.channels == 2);
}

static void test_window_gates_data()
{
    Rig r;
    auto src = pattern(100, 1);
    std::vector<std::uint8_t> dst(100);
    auto s = post_send(*r.a, 0, src.data(), src.size());
    r.run_ticks(50);
    INV(!s->terminal());
    INV(r.a->stats().data_bytes_sent == 0); // no window announced: nothing may be sent
    auto rv = post_recv(*r.b, 0, dst.data(), dst.size());
    LIVE(r.run([&] { return s->terminal() && rv->terminal(); }));
    INV(s->status() == OpStatus::Done && rv->status() == OpStatus::Done && dst == src && rv->bytes() == 100 && s->bytes() == 100);
}

// BCCL-6B instrumentation: with poll_counters the link counts polls, empty polls, idle waits and the sizes of posted operations; without it nothing is counted.
static void test_poll_counters()
{
    for (const bool on : {false, true})
    {
        LinkConfig c = default_cfg();
        c.poll_counters = on;
        Rig r(c);
        INV(r.a->poll_counters() == on);
        auto src = pattern(5000, 3);
        std::vector<std::uint8_t> dst(5000), tiny_src = pattern(1, 4), tiny_dst(1);
        auto rv = post_recv(*r.b, 0, dst.data(), dst.size());
        auto s = post_send(*r.a, 0, src.data(), src.size());
        auto rv2 = post_recv(*r.b, 0, tiny_dst.data(), 1);
        auto s2 = post_send(*r.a, 0, tiny_src.data(), 1);
        LIVE(r.run([&] { return s->terminal() && rv->terminal() && s2->terminal() && rv2->terminal(); }));
        INV(dst == src && tiny_dst == tiny_src);
        r.a->idle_wait(50);
        INV(r.a->stats().segments_per_channel.empty() && r.b->stats().segments_per_channel.empty()); // not leased: the runner's "leased" marker is 0
        const LinkStats sa = r.a->stats(), sb = r.b->stats();
        if (on)
        {
            INV(sa.polls > 0 && sa.empty_polls <= sa.polls);
            INV(sa.idle_waits == 1 && sa.idle_wait_ns > 0);
            INV(sa.idle_req_waits[1] == 1 && sa.idle_req_waits[0] == 0 && sa.idle_req_waits[2] == 0); // the 50 us request falls in the 20..200 bucket
            INV(sa.idle_req_ns[1] == sa.idle_wait_ns && sa.idle_req_early[1] <= 1);
            INV(sa.send_size_hist[12] == 1 && sa.send_size_hist[0] == 1); // 5000 B is in [4096, 8192), 1 B in bucket 0
            INV(sb.recv_size_hist[12] == 1 && sb.recv_size_hist[0] == 1);
        }
        else
        {
            INV(sa.polls == 0 && sa.empty_polls == 0 && sa.idle_waits == 0 && sa.idle_wait_ns == 0);
            for (std::size_t i = 0; i < LinkStats::kIdleBuckets; ++i) INV(sa.idle_req_waits[i] == 0 && sa.idle_req_ns[i] == 0 && sa.idle_req_overruns[i] == 0);
            for (std::size_t i = 0; i < LinkStats::kSizeBuckets; ++i) INV(sa.send_size_hist[i] == 0 && sb.recv_size_hist[i] == 0);
        }
    }
}

static void test_differing_call_sizes()
{
    LinkConfig cfg = default_cfg();
    cfg.max_pending_ops = 4096;
    // The Transport byte-stream contract: unrelated call sizes on the two sides. Host direct sender (one call) vs staged receiver
    // (16-byte header + chunks), and the reverse, plus random splits on every channel at once.
    Rig r(cfg);
    std::mt19937 rng(11);
    const std::size_t total = 300000;
    auto src = pattern(total, 5);
    std::vector<std::uint8_t> dst(total);
    std::vector<StreamOpPtr> ops;
    ops.push_back(post_send(*r.a, 0, src.data(), total)); // one call
    std::size_t off = 0;
    ops.push_back(post_recv(*r.b, 0, dst.data(), 16));
    off = 16;
    while (off < total)
    {
        const std::size_t n = std::min<std::size_t>(65536, total - off);
        ops.push_back(post_recv(*r.b, 0, dst.data() + off, n));
        off += n;
    }
    // Reverse on channel 1: many small sends, one receive.
    auto src2 = pattern(50000, 6);
    std::vector<std::uint8_t> dst2(50000);
    ops.push_back(post_recv(*r.a, 1, dst2.data(), dst2.size()));
    for (std::size_t o = 0, i = 0; o < src2.size(); ++i)
    {
        const std::size_t n = std::min<std::size_t>(1 + (i * 37) % 1000, src2.size() - o);
        ops.push_back(post_send(*r.b, 1, src2.data() + o, n));
        o += n;
    }
    LIVE(r.run([&] { return all_terminal(ops); }));
    INV(all_done(ops));
    INV(dst == src && dst2 == src2);

    // Random splits on both sides, all four channels, both directions.
    struct Item { std::vector<std::uint8_t> src, dst; std::vector<StreamOpPtr> ops; };
    std::vector<Item> items(8);
    for (int i = 0; i < 8; ++i)
    {
        const std::size_t n = 1 + rng() % 90000;
        items[i].src = pattern(n, 100 + i);
        items[i].dst.assign(n, 0);
        VerbsLink &snd = (i % 2) ? *r.b : *r.a;
        VerbsLink &rcv = (i % 2) ? *r.a : *r.b;
        std::size_t o = 0;
        for (std::size_t p : random_split(n, rng, 20000))
        {
            items[i].ops.push_back(post_send(snd, i % 4, items[i].src.data() + o, p));
            o += p;
        }
        o = 0;
        for (std::size_t p : random_split(n, rng, 33333))
        {
            items[i].ops.push_back(post_recv(rcv, i % 4, items[i].dst.data() + o, p));
            o += p;
        }
    }
    // Two items share a channel and direction (i and i+4 are on the same channel and direction): the SECOND stream's bytes follow the first's.
    LIVE(r.run([&] { for (auto &it : items) if (!all_terminal(it.ops)) return false; return true; }, 400000));
    for (int i = 0; i < 8; ++i)
    {
        INV(all_done(items[i].ops));
        INV(items[i].dst == items[i].src);
    }
    INV(!r.a->failed() && !r.b->failed());
}

static void test_zero_length_and_order()
{
    Rig r;
    auto s1 = pattern(10, 1);
    std::vector<std::uint8_t> d1(10);
    std::uint8_t dummy = 0;
    auto z0 = post_send(*r.a, 0, &dummy, 0);
    auto s = post_send(*r.a, 0, s1.data(), 10);
    auto z1 = post_send(*r.a, 0, &dummy, 0);
    auto zr = post_recv(*r.b, 0, &dummy, 0);
    auto rv = post_recv(*r.b, 0, d1.data(), 10);
    auto zr2 = post_recv(*r.b, 0, &dummy, 0);
    LIVE(r.run([&] { return all_terminal({z0, s, z1, zr, rv, zr2}); }));
    INV(all_done({z0, s, z1, zr, rv, zr2}) && d1 == s1);
}

static void test_fair_multiplexing()
{
    Rig r;
    const std::size_t n = 600000;
    auto s0 = pattern(n, 1), s1 = pattern(n, 2);
    std::vector<std::uint8_t> d0(n), d1(n);
    auto o0 = post_send(*r.a, 0, s0.data(), n);
    auto o1 = post_send(*r.a, 1, s1.data(), n);
    auto r0 = post_recv(*r.b, 0, d0.data(), n);
    auto r1 = post_recv(*r.b, 1, d1.data(), n);
    bool sampled = false;
    for (int i = 0; i < 200000 && !(r0->terminal() && r1->terminal()); ++i)
    {
        r.tick();
        const std::size_t a = r0->bytes(), b = r1->bytes();
        if (!sampled && a + b >= 200000)
        {
            sampled = true;
            INV(a > 0 && b > 0);
            INV(a * 2 >= b && b * 2 >= a); // within a factor 2 while both are active
        }
    }
    LIVE(r0->terminal() && r1->terminal());
    INV(sampled && d0 == s0 && d1 == s1 && all_done({o0, o1, r0, r1}));
}

static void test_backpressure_and_bounded_buffering()
{
    Rig r;
    auto big = pattern(500000, 3);
    std::vector<std::uint8_t> d(500000);
    auto s = post_send(*r.a, 0, big.data(), big.size());
    auto small = post_recv(*r.b, 0, d.data(), 4000);
    r.run_ticks(300);
    // The sender never goes beyond the receiver's announced room, however long it waits, and uses no extra buffering.
    INV(small->status() == OpStatus::Done);
    INV(r.a->stats().data_bytes_sent == 4000);
    INV(!s->terminal() && s->bytes() == 4000);
    INV(r.a->stats().posted_recv_slots == 32 && r.b->stats().posted_recv_slots == 32);
    auto rest = post_recv(*r.b, 0, d.data() + 4000, 496000);
    LIVE(r.run([&] { return s->terminal() && rest->terminal(); }));
    INV(d == big);
}

static void test_resource_limits_and_registration()
{
    LinkConfig c = default_cfg();
    c.max_pending_ops = 3;
    Rig r(c);
    std::vector<std::uint8_t> buf(10, 1);
    StreamOpPtr o;
    for (int i = 0; i < 3; ++i) INV(r.a->post_send(0, buf.data(), 10, o) == LinkErr::Ok);
    INV(r.a->post_send(0, buf.data(), 10, o) == LinkErr::ResourceExhausted);
    INV(r.a->post_send(9, buf.data(), 10, o) == LinkErr::InvalidArgument);
    INV(r.a->post_send(0, nullptr, 10, o) == LinkErr::InvalidArgument);
    INV(r.a->post_recv(0, nullptr, 10, o) == LinkErr::InvalidArgument);
    INV(!r.a->failed()); // a rejected submission never fails the link

    // Pools: 16 KiB aligned, length a multiple of 16 KiB, registered once each.
    const auto regs = r.fab.regions();
    INV(regs.size() == 4); // two links, two pools each
    for (const auto &reg : regs)
    {
        INV(reinterpret_cast<std::uintptr_t>(reg.first) % 16384 == 0);
        INV(reg.second % 16384 == 0);
    }
    // Registration limit: nothing stays registered.
    {
        TestFabric fab(1, 1);
        auto p = fab.make_pair();
        NegotiatedLink n;
        std::string why;
        negotiate_link(local_link_params(c), local_link_params(c), n, why);
        bool threw = false;
        try { VerbsLink l(*p.first, fab, c, n); } catch (const boltccl::Error &e) { threw = e.code() == boltccl::ErrorCode::ResourceExhausted; }
        INV(threw);
        INV(fab.region_count() == 0);
    }
    // Queue depth beyond the QP capability.
    {
        TestFabric fab(1);
        QueuePairCaps small;
        small.max_recv_wr = 8;
        auto p = fab.make_pair(small);
        NegotiatedLink n;
        std::string why;
        negotiate_link(local_link_params(c), local_link_params(c), n, why);
        bool threw = false;
        try { VerbsLink l(*p.first, fab, c, n); } catch (const boltccl::Error &) { threw = true; }
        INV(threw);
        INV(fab.region_count() == 0);
    }
    // Invalid configuration.
    {
        TestFabric fab(1);
        auto p = fab.make_pair();
        LinkConfig bad = c;
        bad.credit_return_threshold = 0;
        NegotiatedLink n;
        std::string why;
        negotiate_link(local_link_params(c), local_link_params(c), n, why);
        bool threw = false;
        try { VerbsLink l(*p.first, fab, bad, n); } catch (const boltccl::Error &e) { threw = e.code() == boltccl::ErrorCode::InvalidArgument; }
        INV(threw);
    }
    // Drain the admitted operations so the rig can be destroyed cleanly.
}

static void test_cancellation()
{
    {
        Rig r;
        auto s1 = pattern(60, 1), s2 = pattern(70, 2);
        std::vector<std::uint8_t> d(70);
        auto a1 = post_send(*r.a, 0, s1.data(), 60);
        auto a2 = post_send(*r.a, 0, s2.data(), 70);
        INV(r.a->cancel(a1));
        INV(a1->status() == OpStatus::Cancelled && !r.a->failed());
        auto rv = post_recv(*r.b, 0, d.data(), 70);
        LIVE(r.run([&] { return a2->terminal() && rv->terminal(); }));
        INV(d == s2); // the cancelled operation left no hole in the stream
        INV(!r.a->cancel(a2)); // terminal
        // Receive cancelled before its window was announced.
        std::vector<std::uint8_t> d2(10);
        auto rc = post_recv(*r.b, 1, d2.data(), 10);
        INV(r.b->cancel(rc) && rc->status() == OpStatus::Cancelled && !r.b->failed());
        // Then a later receive on the same channel still works (the granted total was rolled back).
        auto s3 = pattern(10, 3);
        auto rv3 = post_recv(*r.b, 1, d2.data(), 10);
        auto sv3 = post_send(*r.a, 1, s3.data(), 10);
        LIVE(r.run([&] { return rv3->terminal() && sv3->terminal(); }));
        INV(d2 == s3);
    }
    {
        // Cancel after wire effect: fatal for both ends.
        Rig r;
        auto big = pattern(400000, 3);
        std::vector<std::uint8_t> bd(400000);
        auto bs = post_send(*r.a, 0, big.data(), big.size());
        auto br = post_recv(*r.b, 0, bd.data(), bd.size());
        r.run([&] { return r.a->stats().data_segments_sent >= 2; }, 1000);
        INV(!bs->terminal());
        INV(!r.a->cancel(bs));
        INV(r.a->failure() == LinkErr::CancelledMidTransfer && bs->status() == OpStatus::Failed);
        LIVE(r.run([&] { return br->terminal(); }, 2000));
        INV(br->status() == OpStatus::Failed && r.b->failure() == LinkErr::PeerAborted);
    }
    {
        // Cancel of a receive whose window was already announced is fatal too (the sender may already be sending into it).
        Rig r;
        std::vector<std::uint8_t> d(100);
        auto rv = post_recv(*r.b, 0, d.data(), 100);
        r.run_ticks(5); // window announced
        INV(!r.b->cancel(rv));
        INV(r.b->failure() == LinkErr::CancelledMidTransfer);
        LIVE(r.run([&] { return r.a->failed(); }, 2000));
        INV(r.a->failure() == LinkErr::PeerAborted);
    }
}

static void test_terminal_failure_propagation()
{
    Rig r;
    std::vector<std::uint8_t> d(10), s(10);
    std::vector<StreamOpPtr> ops;
    for (int ch = 0; ch < 4; ++ch)
    {
        ops.push_back(post_recv(*r.a, ch, d.data(), 10));
        ops.push_back(post_recv(*r.b, ch, d.data(), 10));
    }
    r.run_ticks(5);
    r.a->fail_external("test abort");
    LIVE(r.run([&] { return all_terminal(ops) && r.b->failed(); }, 2000));
    for (auto &o : ops) INV(o->status() == OpStatus::Failed);
    INV(r.a->failure() == LinkErr::LocalAbort && r.b->failure() == LinkErr::PeerAborted);
    StreamOpPtr late;
    INV(r.a->post_send(0, s.data(), 10, late) == LinkErr::Closed);
    INV(r.b->post_recv(0, d.data(), 10, late) == LinkErr::Closed);
    INV(link_error_code(LinkErr::PeerAborted) == boltccl::ErrorCode::Aborted);
    INV(link_error_code(LinkErr::MessageLoss) == boltccl::ErrorCode::TransportError);
    INV(link_error_code(LinkErr::PeerTimeout) == boltccl::ErrorCode::Timeout);
}

static void test_shutdown()
{
    {
        Rig r;
        auto s = pattern(5000, 1);
        std::vector<std::uint8_t> d(5000);
        auto so = post_send(*r.a, 0, s.data(), s.size());
        auto ro = post_recv(*r.b, 0, d.data(), d.size());
        r.a->close(r.fab.now());
        r.b->close(r.fab.now());
        LIVE(r.run([&] { return r.a->closed() && r.b->closed(); }, 5000));
        INV(so->status() == OpStatus::Done && ro->status() == OpStatus::Done && d == s);
        INV(!r.a->failed() && !r.b->failed());
        INV(r.qa->in_error());
        StreamOpPtr late;
        INV(r.a->post_send(0, s.data(), 1, late) == LinkErr::Closed);
    }
    {
        // An unmatched receive: bounded by shutdown_timeout, the peer stays open and silent about closing.
        Rig r;
        std::vector<std::uint8_t> d(10);
        auto ro = post_recv(*r.a, 0, d.data(), 10);
        r.a->close(r.fab.now());
        const auto start = r.fab.now();
        LIVE(r.run([&] { return r.a->closed(); }, 5000));
        INV(r.fab.now() - start <= r.ca.shutdown_timeout_ms + 5);
        INV(ro->status() == OpStatus::Failed && ro->err() == LinkErr::ShutdownTimeout);
    }
    {
        Rig r;
        r.qa->kill_peer_silently();
        r.a->close(r.fab.now());
        const auto start = r.fab.now();
        LIVE(r.run([&] { return r.a->closed(); }, 5000));
        INV(r.fab.now() - start <= r.ca.shutdown_timeout_ms + 5);
    }
    {
        Rig r;
        std::vector<std::uint8_t> d(10);
        auto ro = post_recv(*r.a, 0, d.data(), 10);
        r.b->close(r.fab.now());
        LIVE(r.run([&] { return ro->terminal(); }, 5000));
        INV(ro->err() == LinkErr::PeerClosed);
    }
}

// ----- completion rules of real Verbs ------------------------------------------------------------------------------------------

static void test_native_completion_rules()
{
    {
        // The opcode of a failed completion is undefined: flushed receives must still be returned to the link.
        Rig r;
        r.expect_clean_fabric = false;
        r.audit_each_tick = false;
        r.qa->set_garbage_error_opcode();
        r.run_ticks(5);
        r.a->fail_external("test");
        r.a->close(r.fab.now());
        LIVE(r.run([&] { return r.a->pools_quiescent(); }, 2000));
    }
    {
        // A revoked device: polling fails, and the link says so at once instead of waiting for a timer.
        Rig r;
        r.expect_clean_fabric = false;
        r.audit_each_tick = false;
        r.run_ticks(5);
        r.qa->set_poll_error(5);
        r.run_ticks(3);
        INV(r.a->failed() && r.a->failure() == LinkErr::LocalFailure);
    }
    {
        // The peer received everything and closed before this side saw its own send completions: the send succeeded.
        Rig r;
        r.audit_each_tick = false;
        auto s = pattern(9000, 5);
        std::vector<std::uint8_t> d(9000);
        r.qa->hold_completions(true, true, false);
        auto so = post_send(*r.a, 0, s.data(), s.size());
        auto ro = post_recv(*r.b, 0, d.data(), d.size());
        LIVE(r.run([&] { return ro->terminal(); }, 2000));
        r.b->close(r.fab.now());
        LIVE(r.run([&] { return r.a->failed(); }, 2000));
        INV(r.a->failure() == LinkErr::PeerClosed && !so->terminal());
        r.qa->hold_completions(false);
        LIVE(r.run([&] { return so->terminal(); }, 2000));
        INV(so->status() == OpStatus::Done && d == s);
        LIVE(r.run([&] { return r.b->closed(); }, 2000));
        INV(!r.b->failed()); // the Goodbye was answered
    }
}

// ----- B2: credit accounting -------------------------------------------------------------------------------------------------

static void test_owed_credit_return_and_conservation()
{
    Rig r;
    // Send exactly 7 (the threshold) data-class messages one way: the receiver owes 7 and returns them with ONE explicit Credit.
    // A->B: Data segments; B->A: Window messages (data class on B's side).
    std::vector<std::uint8_t> d(7 * kLinkMaxPayload), s = pattern(7 * kLinkMaxPayload, 4);
    auto rv = post_recv(*r.b, 0, d.data(), d.size());
    auto so = post_send(*r.a, 0, s.data(), s.size());
    LIVE(r.run([&] { return so->terminal() && rv->terminal(); }));
    r.run_ticks(20);
    const CreditLedger la = r.a->ledger(), lb = r.b->ledger();
    INV(la.sent == 7); // 7 Data
    INV(lb.processed == 1 + 7 - 1 || lb.processed == 7); // B processed the 7 Data (Window came from B)
    INV(la.peer_returned == lb.advertised);
    INV(lb.pending_return() == 0); // everything owed was returned (explicit Credit, or piggybacked)
    INV(la.available() == la.limit);
    INV(r.b->stats().credit_msgs_sent >= 1);
}

static void test_credit_exhaustion_and_recovery()
{
    LinkConfig c = default_cfg();
    Rig r(c, QueuePairCaps(), 3);
    const std::size_t n = 40 * kLinkMaxPayload;
    auto s = pattern(n, 9);
    std::vector<std::uint8_t> d(n);
    auto rv = post_recv(*r.b, 0, d.data(), n);
    r.run_ticks(10); // B announces the window
    r.freeze_b = true; // B stops processing: nothing is returned
    auto so = post_send(*r.a, 0, s.data(), n);
    r.run_ticks(200);
    const CreditLedger la = r.a->ledger();
    INV(la.available() == 0);             // data credits exhausted
    INV(la.unreturned() == la.limit);     // consumed == limit, none pending at the receiver (it processed nothing)
    INV(!so->terminal() && !r.a->failed());
    const std::uint64_t sent_before = r.a->stats().data_segments_sent;
    r.run_ticks(100);
    INV(r.a->stats().data_segments_sent == sent_before); // no overrun: the sender really stopped at the limit
    INV(r.fab.stats().dropped_no_recv == 0);
    r.freeze_b = false; // B processes and returns credits over the CONTROL path
    LIVE(r.run([&] { return so->terminal() && rv->terminal(); }, 20000));
    INV(d == s && r.a->stats().credit_stalls > 0);
    INV(r.b->stats().credit_msgs_sent >= 1);
}

static void test_control_progress_with_exhausted_data_credits()
{
    // Both directions exhausted at the same time, then both resume: no deadlock between the credit returns.
    Rig r(default_cfg(), QueuePairCaps(), 20);
    const std::size_t n = 200 * kLinkMaxPayload;
    auto sa = pattern(n, 1), sb = pattern(n, 2);
    std::vector<std::uint8_t> da(n), db(n);
    auto r1 = post_recv(*r.b, 0, db.data(), n);
    auto r2 = post_recv(*r.a, 1, da.data(), n);
    r.run_ticks(60);
    auto s1 = post_send(*r.a, 0, sa.data(), n);
    auto s2 = post_send(*r.b, 1, sb.data(), n);
    r.run([&] { return r.a->ledger().available() == 0 && r.b->ledger().available() == 0; }, 400);
    r.freeze_a = r.freeze_b = true;
    r.run_ticks(150);
    r.freeze_a = r.freeze_b = false;
    LIVE(r.run([&] { return all_terminal({s1, s2, r1, r2}); }, 100000));
    INV(all_done({s1, s2, r1, r2}) && db == sa && da == sb);
}

static void test_control_only_messages_are_bounded()
{
    Rig r;
    auto s = pattern(20 * kLinkMaxPayload, 1);
    std::vector<std::uint8_t> d(s.size());
    auto rv = post_recv(*r.b, 0, d.data(), d.size());
    auto so = post_send(*r.a, 0, s.data(), s.size());
    LIVE(r.run([&] { return so->terminal() && rv->terminal(); }));
    r.run_ticks(50);
    const std::uint64_t base_a = r.a->stats().msgs_sent, base_b = r.b->stats().msgs_sent;
    // An idle link exchanges only heartbeats: about one per side per interval, never a credit-return loop.
    r.run_ticks(20000);
    const std::uint64_t da = r.a->stats().msgs_sent - base_a, db = r.b->stats().msgs_sent - base_b;
    INV(da <= 22 && db <= 22);
    INV(r.a->stats().credit_msgs_sent + r.b->stats().credit_msgs_sent <= 6);
    INV(r.a->ledger().ctl_unacked() <= kMaxUnackedPureControl && r.b->ledger().ctl_unacked() <= kMaxUnackedPureControl);
    INV(!r.a->failed() && !r.b->failed());
}

static void test_credit_violation_injection()
{
    LinkConfig c = default_cfg();
    Rig r(c, QueuePairCaps(), 1, false, true);
    std::vector<std::uint8_t> region(4096);
    r.fab.register_region(region.data(), region.size());
    auto raw = [&](LinkHeader h, std::uint32_t seq) {
        h.seq = seq;
        encode_link_header(h, region.data());
        return r.qa->post_send(1, region.data(), kLinkHeaderBytes + h.payload_len);
    };
    LinkHeader h;
    h.type = MsgType::Credit;
    h.data_ret = 5; // the peer never sent anything: cannot have returned 5
    INV(raw(h, 0) == 0);
    LIVE(r.run([&] { return r.b->failed(); }, 500));
    INV(r.b->failure() == LinkErr::CreditViolation);
    r.fab.unregister_region(region.data());
}

// ----- B2: slot ownership and adversarial completions -----------------------------------------------------------------------

static void test_slot_not_recycled_before_completion()
{
    Rig r;
    const std::size_t n = 30 * kLinkMaxPayload;
    auto s = pattern(n, 7);
    std::vector<std::uint8_t> d(n);
    auto rv = post_recv(*r.b, 0, d.data(), n);
    r.run_ticks(10);
    r.qa->hold_completions(true, true, false); // A's send completions are withheld
    auto so = post_send(*r.a, 0, s.data(), n);
    r.run_ticks(300);
    // With every slot owned by the device, A must stop at the reserved control slot and reuse nothing.
    INV(r.a->stats().free_send_slots >= 1);
    INV(r.a->stats().data_segments_sent <= r.ca.send_slots - 1);
    INV(!r.a->failed()); // still inside send_completion_timeout
    r.qa->hold_completions(false);
    LIVE(r.run([&] { return so->terminal() && rv->terminal(); }, 20000));
    INV(d == s); // lazy DMA in the fabric: a recycled slot would have corrupted this
    INV(r.a->quarantined_send_slots() == 0);
}

static void test_missing_send_completion_is_bounded_and_quarantined()
{
    LinkConfig c = default_cfg();
    c.heartbeat_interval_ms = 0; // no later send can reveal the missing completion by order: only the timeout can
    c.failure_threshold_ms = 0;
    Rig r(c);
    const std::size_t n = 4000;
    auto s = pattern(n, 7);
    std::vector<std::uint8_t> d(n);
    auto rv = post_recv(*r.b, 0, d.data(), n);
    r.run_ticks(10);
    r.qa->hold_completions(true, true, false);
    auto so = post_send(*r.a, 0, s.data(), n);
    LIVE(r.run([&] { return r.a->failed(); }, 7000));
    INV(r.a->failure() == LinkErr::SendCompletionTimeout);
    INV(so->status() == OpStatus::Failed);
    INV(r.a->quarantined_send_slots() >= 1);
    const std::uint32_t free_before = r.a->stats().free_send_slots;
    r.run_ticks(3000);
    INV(r.a->quarantined_send_slots() >= 1);          // never released without a valid completion
    INV(r.a->stats().free_send_slots <= free_before);  // and never reused
    LIVE(r.run([&] { return r.b->failed(); }, 3000));  // the peer learns of the failure (Abort)
    const std::size_t regions_before = r.fab.region_count();
    r.a.reset(); // destruction with a slot the device may still own: the pool is neither unregistered nor freed
    INV(r.fab.region_count() == regions_before);
}

static void adversarial_send_completion(const char *what, std::function<void(TestQp &)> inject, LinkErr expected)
{
    g_current = what;
    Rig r;
    r.expect_clean_fabric = false;
    const std::size_t n = 20 * kLinkMaxPayload;
    auto s = pattern(n, 7);
    std::vector<std::uint8_t> d(n);
    auto rv = post_recv(*r.b, 0, d.data(), n);
    r.run_ticks(10);
    inject(*r.qa);
    auto so = post_send(*r.a, 0, s.data(), n);
    LIVE(r.run([&] { return r.a->failed(); }, 8000));
    INV(r.a->failure() == expected);
    INV(so->status() == OpStatus::Failed);
    LIVE(r.run([&] { return r.b->failed(); }, 3000));
}

static void test_adversarial_send_completions()
{
    adversarial_send_completion("send cqe dropped (later completions arrive)", [](TestQp &q) { q.drop_next_send_cqe(1); }, LinkErr::SendCompletionTimeout);
    adversarial_send_completion("send cqe duplicated", [](TestQp &q) { q.duplicate_next_send_cqe(1); }, LinkErr::UnexpectedCompletion);
    adversarial_send_completion("send cqe misassociated slot", [](TestQp &q) { q.misassociate_next_send_cqe(0x3); }, LinkErr::UnexpectedCompletion);
    adversarial_send_completion("send cqe misassociated generation", [](TestQp &q) { q.misassociate_next_send_cqe(1ull << 33); }, LinkErr::UnexpectedCompletion);
    adversarial_send_completion("send cqe wrong kind", [](TestQp &q) { q.misassociate_next_send_cqe(3ull << 56); }, LinkErr::UnexpectedCompletion);
}

static void adversarial_recv_completion(const char *what, std::function<void(TestQp &)> inject, std::vector<LinkErr> expected)
{
    g_current = what;
    Rig r;
    r.expect_clean_fabric = false;
    const std::size_t n = 20 * kLinkMaxPayload;
    auto s = pattern(n, 7);
    std::vector<std::uint8_t> d(n);
    auto rv = post_recv(*r.b, 0, d.data(), n);
    r.run_ticks(10);
    inject(*r.qb);
    auto so = post_send(*r.a, 0, s.data(), n);
    LIVE(r.run([&] { return r.b->failed(); }, 8000));
    INV(std::find(expected.begin(), expected.end(), r.b->failure()) != expected.end());
    INV(rv->status() == OpStatus::Failed);
    LIVE(r.run([&] { return r.a->failed(); }, 3000));
}

static void test_adversarial_recv_completions()
{
    // A lost receive completion means a received message was never seen: the next message exposes the sequence gap.
    adversarial_recv_completion("recv cqe dropped", [](TestQp &q) { q.drop_next_recv_cqe(1); }, {LinkErr::MessageLoss});
    adversarial_recv_completion("recv cqe duplicated", [](TestQp &q) { q.duplicate_next_recv_cqe(1); }, {LinkErr::UnexpectedCompletion});
    adversarial_recv_completion("recv cqe misassociated", [](TestQp &q) { q.misassociate_next_recv_cqe(0x5); },
                              {LinkErr::UnexpectedCompletion, LinkErr::ProtocolViolation, LinkErr::MessageLoss});
}

static void test_out_of_order_send_completions_are_safe()
{
    // The Mac side's completion order is only observed, never guaranteed. A slot is released by its own valid completion; the link must
    // neither fail nor reuse a slot early when completions arrive out of post order. The fabric reorders send completions here.
    for (unsigned seed = 1; seed <= 6; ++seed)
    {
        g_current = "out-of-order send completions seed " + std::to_string(seed);
        Rig r;
        r.qa->set_reorder_send_completions(seed);
        const std::size_t n = 200000;
        auto s = pattern(n, seed);
        std::vector<std::uint8_t> d(n);
        auto rv = post_recv(*r.b, 0, d.data(), n);
        auto so = post_send(*r.a, 0, s.data(), n);
        LIVE(r.run([&] { return so->terminal() && rv->terminal(); }, 100000));
        INV(all_done({so, rv}) && d == s && !r.a->failed());
    }
}

static void test_delayed_completions_are_safe()
{
    for (unsigned seed = 1; seed <= 12; ++seed)
    {
        g_current = "delayed completions seed " + std::to_string(seed);
        Rig r(default_cfg(), QueuePairCaps(), 1 + seed % 4);
        r.qa->set_random_cqe_delay(40, seed);
        r.qb->set_random_cqe_delay(25, seed * 7);
        const std::size_t n = 150000;
        auto s = pattern(n, seed), s2 = pattern(n / 2, seed + 50);
        std::vector<std::uint8_t> d(n), d2(n / 2);
        auto r1 = post_recv(*r.b, 0, d.data(), n);
        auto r2 = post_recv(*r.a, 2, d2.data(), d2.size());
        auto o1 = post_send(*r.a, 0, s.data(), n);
        auto o2 = post_send(*r.b, 2, s2.data(), s2.size());
        LIVE(r.run([&] { return all_terminal({o1, o2, r1, r2}); }, 400000));
        INV(all_done({o1, o2, r1, r2}) && d == s && d2 == s2);
        INV(r.a->quarantined_send_slots() == 0 && r.b->quarantined_send_slots() == 0);
    }
}

static void test_timeouts()
{
    {
        // Silent peer death: PeerTimeout at the failure threshold.
        Rig r;
        std::vector<std::uint8_t> d(10);
        auto ro = post_recv(*r.a, 0, d.data(), 10);
        r.run_ticks(2500);
        r.qa->kill_peer_silently();
        const auto start = r.fab.now();
        LIVE(r.run([&] { return r.a->failed(); }, 20000));
        INV(r.a->failure() == LinkErr::PeerTimeout && ro->err() == LinkErr::PeerTimeout);
        INV(r.fab.now() - start <= r.ca.failure_threshold_ms + 1200);
    }
    {
        // No-progress timeout: link data is outstanding but the peer never reports it processed (its receive completions are withheld).
        LinkConfig c = default_cfg();
        c.failure_threshold_ms = 0; // isolate the no-progress detector
        Rig r(c);
        const std::size_t n = 3 * kLinkMaxPayload;
        auto s = pattern(n, 1);
        std::vector<std::uint8_t> d(n);
        auto rv = post_recv(*r.b, 0, d.data(), n);
        r.run_ticks(10);
        r.qb->hold_completions(true, false, true);
        auto so = post_send(*r.a, 0, s.data(), n);
        LIVE(r.run([&] { return r.a->failed() && r.b->failed(); }, 30000));
        // Both ends see the stall at about the same time; whichever fires first aborts the other.
        INV(r.a->failure() == LinkErr::NoProgressTimeout || r.b->failure() == LinkErr::NoProgressTimeout);
    }
    {
        // An idle pending receive (the application peer is simply not sending) is NOT a failure.
        Rig r;
        std::vector<std::uint8_t> d(10);
        auto ro = post_recv(*r.a, 0, d.data(), 10);
        r.run_ticks(30000);
        INV(!ro->terminal() && !r.a->failed() && !r.b->failed());
    }
}

// ----- framed receive (post_recv_framed) ----------------------------------------------------------------------------------------
namespace
{
constexpr std::size_t kHead = 16;
constexpr std::uint8_t kSentinel = 0xa5;

bool untouched(const std::vector<std::uint8_t> &v)
{
    return std::all_of(v.begin(), v.end(), [](std::uint8_t x) { return x == kSentinel; });
}

struct Framed
{
    std::vector<std::uint8_t> head = std::vector<std::uint8_t>(kHead, 0), data;
    int checks = 0;
    bool reject = false;
    StreamOpPtr op;
    Framed(VerbsLink &l, std::uint16_t ch, std::size_t n, const std::vector<std::uint8_t> &expect_head, bool reject_it = false)
        : data(n, kSentinel), reject(reject_it)
    {
        INV(l.post_recv_framed(
                ch, head.data(), kHead, data.data(), n,
                [this, expect_head](const void *h) {
                    ++checks;
                    INV(std::memcmp(h, expect_head.data(), kHead) == 0); // the header is complete
                    INV(untouched(data));                                // and no payload byte has been written
                    if (reject) throw std::runtime_error("no");
                },
                op) == LinkErr::Ok);
    }
};
} // namespace

// How the sender cuts the stream is unrelated to the framed receive: header and payload in one segment, the header split over
// segments, separate calls, and an empty payload. One window message covers header and payload.
static void test_framed_receive_fragmentation()
{
    const auto head = pattern(kHead, 9);
    for (const std::size_t n : {std::size_t{0}, std::size_t{1}, std::size_t{4096}, std::size_t{300000}})
    {
        const auto body = pattern(n, 4);
        std::vector<std::uint8_t> joined(head);
        joined.insert(joined.end(), body.begin(), body.end());
        const std::vector<std::vector<std::size_t>> cuts = {{kHead + n}, {kHead, n}, {3, 13, n}, {kHead + n / 2, n - n / 2}};
        for (const auto &cut : cuts)
        {
            Rig r;
            Framed f(*r.b, 0, n, head);
            r.run_ticks(10);
            INV(r.b->stats().window_msgs_sent == 1);
            std::vector<StreamOpPtr> sends;
            std::size_t off = 0;
            for (const std::size_t piece : cut)
            {
                sends.push_back(post_send(*r.a, 0, joined.data() + off, piece));
                off += piece;
            }
            LIVE(r.run([&] { return f.op->terminal() && all_terminal(sends); }));
            INV(f.op->status() == OpStatus::Done && all_done(sends));
            INV(f.checks == 1 && f.head == head && f.data == body && f.op->bytes() == kHead + n);
            INV(r.b->stats().window_msgs_sent == 1);
        }
    }
}

// A rejected header writes nothing to the destination, even when the payload is in the same segment; the link fails, and the peer is
// told only when the owner aborts.
static void test_framed_receive_rejected_header()
{
    const auto head = pattern(kHead, 9);
    for (const std::size_t n : {std::size_t{0}, std::size_t{100}, std::size_t{300000}})
        for (const bool one_call : {true, false})
        {
            Rig r;
            r.expect_clean_fabric = false;
            const auto body = pattern(n, 4);
            std::vector<std::uint8_t> joined(head);
            joined.insert(joined.end(), body.begin(), body.end());
            Framed f(*r.b, 0, n, head, true);
            std::vector<StreamOpPtr> sends;
            if (one_call)
                sends.push_back(post_send(*r.a, 0, joined.data(), joined.size()));
            else
            {
                sends.push_back(post_send(*r.a, 0, joined.data(), kHead));
                sends.push_back(post_send(*r.a, 0, joined.data() + kHead, n));
            }
            LIVE(r.run([&] { return f.op->terminal(); }));
            r.run_ticks(100);
            INV(f.op->status() == OpStatus::Failed && f.op->err() == LinkErr::LocalAbort && f.checks == 1);
            INV(untouched(f.data));
            INV(r.b->failed() && !r.a->failed()); // the peer has not been told yet
            r.b->fail_external("owner gave up");
            LIVE(r.run([&] { return r.a->failed() && all_terminal(sends); }));
            INV(r.a->failure() == LinkErr::PeerAborted);
            INV(untouched(f.data));
        }
}

// The peer stops after the header, and dies: the receive ends by the peer timeout and the rest of the destination stays unwritten.
static void test_framed_receive_partial_then_silent()
{
    LinkConfig c = default_cfg();
    c.failure_threshold_ms = 3000;
    Rig r(c);
    r.expect_clean_fabric = false;
    const auto head = pattern(kHead, 9);
    Framed f(*r.b, 0, 5000, head);
    auto s = post_send(*r.a, 0, head.data(), kHead);
    LIVE(r.run([&] { return s->terminal() && f.checks == 1; }));
    INV(!f.op->terminal() && f.op->bytes() == kHead && untouched(f.data));
    r.qa->kill_peer_silently();
    LIVE(r.run([&] { return f.op->terminal(); }));
    INV(f.op->err() == LinkErr::PeerTimeout && untouched(f.data));
}

// Abort while the header is pending and after it was accepted; cancel before and after the window was announced.
static void test_framed_receive_abort_and_cancel()
{
    const auto head = pattern(kHead, 9);
    for (const bool after_header : {false, true})
    {
        Rig r;
        r.expect_clean_fabric = false;
        Framed f(*r.b, 0, 5000, head);
        if (after_header)
        {
            post_send(*r.a, 0, head.data(), kHead);
            LIVE(r.run([&] { return f.checks == 1; }));
        }
        r.b->fail_external("stop");
        LIVE(r.run([&] { return f.op->terminal(); }));
        const auto before = f.data;
        r.run_ticks(100);
        INV(f.op->err() == LinkErr::LocalAbort && f.data == before && untouched(f.data) && f.checks == (after_header ? 1 : 0));
    }
    {
        Rig r;
        Framed f(*r.b, 0, 5000, head);
        INV(r.b->cancel(f.op)); // nothing announced yet
        INV(f.op->status() == OpStatus::Cancelled && !r.b->failed());
    }
    {
        Rig r;
        r.expect_clean_fabric = false;
        Framed f(*r.b, 0, 5000, head);
        r.run_ticks(10);
        INV(!r.b->cancel(f.op));
        INV(r.b->failure() == LinkErr::CancelledMidTransfer && f.checks == 0 && untouched(f.data));
    }
}

// Framed receives queued on two channels in both directions, a plain receive between them, and arguments that must be refused.
static void test_framed_receive_concurrent()
{
    Rig r;
    const auto head = pattern(kHead, 9);
    const auto body = pattern(100000, 4);
    std::vector<std::uint8_t> joined(head), plain(777, kSentinel);
    joined.insert(joined.end(), body.begin(), body.end());
    Framed a0(*r.a, 0, body.size(), head), a1(*r.a, 1, body.size(), head), b0(*r.b, 0, body.size(), head);
    auto p = post_recv(*r.b, 0, plain.data(), plain.size());
    Framed b0b(*r.b, 0, body.size(), head);
    std::vector<StreamOpPtr> sends = {post_send(*r.a, 0, joined.data(), joined.size()), post_send(*r.b, 0, joined.data(), joined.size()),
                                      post_send(*r.b, 1, joined.data(), joined.size()), post_send(*r.a, 0, body.data(), plain.size()),
                                      post_send(*r.a, 0, joined.data(), joined.size())};
    LIVE(r.run([&] {
        return all_terminal(sends) && a0.op->terminal() && a1.op->terminal() && b0.op->terminal() && b0b.op->terminal() && p->terminal();
    }));
    for (Framed *f : {&a0, &a1, &b0, &b0b}) INV(f->op->status() == OpStatus::Done && f->checks == 1 && f->data == body);
    INV(p->status() == OpStatus::Done && std::memcmp(plain.data(), body.data(), plain.size()) == 0);
    INV(!r.a->failed() && !r.b->failed());

    StreamOpPtr op;
    std::uint8_t h[kHead], d[4];
    const VerbsLink::HeadCheck ok = [](const void *) {};
    INV(r.a->post_recv_framed(0, nullptr, kHead, d, 4, ok, op) == LinkErr::InvalidArgument);
    INV(r.a->post_recv_framed(0, h, 0, d, 4, ok, op) == LinkErr::InvalidArgument);
    INV(r.a->post_recv_framed(0, h, kHead, nullptr, 4, ok, op) == LinkErr::InvalidArgument);
    INV(r.a->post_recv_framed(0, h, kHead, d, 4, {}, op) == LinkErr::InvalidArgument);
    INV(r.a->post_recv_framed(9, h, kHead, d, 4, ok, op) == LinkErr::InvalidArgument);
}

// ----- slot sizes above the default ------------------------------------------------------------------------------------------

static constexpr std::uint32_t kSlotSizes[] = {4096, 16384, 65536, 131072};

// Every message type and the payload sizes around the segment boundary, both directions, plain and framed, at every slot size.
static void test_slot_sizes_transfer()
{
    const auto head = pattern(kHead, 9);
    for (const std::uint32_t slot : kSlotSizes)
    {
        LinkConfig c = default_cfg();
        c.slot_bytes = slot;
        c.heartbeat_interval_ms = 20;
        Rig r(c);
        const std::size_t max = slot - kLinkHeaderBytes;
        std::uint64_t data = 0;
        std::uint32_t seed = 1;
        for (const std::size_t n : {std::size_t{0}, std::size_t{1}, max - 1, max, max + 1, 3 * max, 3 * max + 1, std::size_t{40} * max + 7})
        {
            const auto src = pattern(n, ++seed);
            std::vector<std::uint8_t> ab(n), ba(n);
            auto rb = post_recv(*r.b, 0, ab.data(), n), ra = post_recv(*r.a, 1, ba.data(), n);
            auto sa = post_send(*r.a, 0, src.data(), n), sb = post_send(*r.b, 1, src.data(), n);
            LIVE(r.run([&] { return sa->terminal() && sb->terminal() && ra->terminal() && rb->terminal(); }));
            INV(ra->status() == OpStatus::Done && rb->status() == OpStatus::Done && ab == src && ba == src);
            data += n;
            std::vector<std::uint8_t> joined(head);
            joined.insert(joined.end(), src.begin(), src.end());
            Framed f(*r.b, 0, n, head);
            auto sf = post_send(*r.a, 0, joined.data(), joined.size());
            LIVE(r.run([&] { return sf->terminal() && f.op->terminal(); }));
            INV(f.op->status() == OpStatus::Done && f.checks == 1 && f.data == src);
            data += joined.size();
        }
        r.run_ticks(200); // idle: heartbeats and owed credits
        for (VerbsLink *l : {r.a.get(), r.b.get()})
        {
            const LinkStats s = l->stats();
            INV(!l->failed() && s.heartbeats_sent > 0 && s.credit_msgs_sent > 0 && s.window_msgs_sent > 0);
            if (slot == 4096)
                INV(s.wire_bytes_sent < s.msgs_sent * slot);
            else
                INV(s.wire_bytes_sent == s.msgs_sent * slot);
        }
        INV(r.a->stats().data_bytes_sent == data);
        r.a->fail_external("done"); // Abort is a message like any other
        LIVE(r.run([&] { return r.b->failed(); }));
        INV(r.b->failure() == LinkErr::PeerAborted && r.b->failure_message().find("done") != std::string::npos);
    }
}

// Above 4096 a message that is not exactly the slot size, or claims more payload than fits, fails the link; nothing is delivered.
static void test_slot_size_violations()
{
    LinkConfig c = default_cfg();
    c.slot_bytes = 16384;
    struct Case
    {
        std::size_t length;
        std::uint32_t payload;
        const char *why; // nullptr: the well-formed control case
    };
    // Well formed; same frame count but short; fewer frames; full length with a payload count that does not fit.
    for (const Case k : {Case{16384, 100, nullptr}, Case{13000, 13000 - 32, "slot size"}, Case{4096, 100, "does not fit"},
                         Case{16384, 16384 - 31, "slot size"}})
    {
        Rig r(c);
        r.expect_clean_fabric = false;
        r.audit_each_tick = false; // a message the other side never sent is in no ledger
        std::vector<std::uint8_t> dst(100000, 0xa5), msg(k.length, 0);
        auto rv = post_recv(*r.b, 0, dst.data(), dst.size());
        r.run_ticks(10); // the window for `dst` is announced, so only the length can reject the message
        INV(r.b->stats().window_msgs_sent == 1 && !r.b->failed());
        LinkHeader h;
        h.type = MsgType::Data;
        h.payload_len = k.payload;
        encode_link_header(h, msg.data());
        r.qb->inject_incoming(msg);
        r.run_ticks(10);
        if (k.why == nullptr)
        {
            INV(!r.b->failed() && rv->bytes() == 100);
            INV(std::all_of(dst.begin(), dst.begin() + 100, [](std::uint8_t v) { return v == 0; }));
            r.b->fail_external("done with the control case");
            continue;
        }
        INV(rv->terminal() && r.b->failed() && r.b->failure() == LinkErr::ProtocolViolation);
        INV(r.b->failure_message().find(k.why) != std::string::npos);
        INV(std::all_of(dst.begin(), dst.end(), [](std::uint8_t v) { return v == 0xa5; }));
    }
}

static void test_slot_size_negotiation_and_limits()
{
    std::string why;
    NegotiatedLink n;
    for (const std::uint32_t x : kSlotSizes)
        for (const std::uint32_t y : kSlotSizes)
        {
            LinkConfig a = default_cfg(), b = default_cfg();
            a.slot_bytes = x;
            b.slot_bytes = y;
            INV(negotiate_link(local_link_params(a), local_link_params(b), n, why) == (x == y));
        }
    LinkConfig odd = default_cfg();
    odd.slot_bytes = 8192;
    INV(!negotiate_link(local_link_params(odd), local_link_params(odd), n, why));
    const LinkConfig plain = default_cfg();
    INV(negotiate_link(local_link_params(plain), local_link_params(plain), n, why));
    // A size the link does not support, and one above the device's message limit: refused, nothing stays registered.
    for (const bool small_device : {false, true})
    {
        TestFabric fab(1);
        QueuePairCaps caps;
        if (small_device) caps.max_msg_bytes = 4096;
        auto p = fab.make_pair(caps);
        LinkConfig c = default_cfg();
        c.slot_bytes = small_device ? 16384 : 8192;
        bool threw = false;
        try
        {
            VerbsLink l(*p.first, fab, c, n);
        }
        catch (const boltccl::Error &e)
        {
            threw = e.code() == (small_device ? boltccl::ErrorCode::ResourceExhausted : boltccl::ErrorCode::InvalidArgument);
        }
        INV(threw);
        INV(fab.region_count() == 0);
    }
}

static const Test kTests[] = {
    {"wire_and_negotiation", test_wire_and_negotiation},
    {"window_gates_data", test_window_gates_data},
    {"differing_call_sizes", test_differing_call_sizes},
    {"zero_length_and_order", test_zero_length_and_order},
    {"fair_multiplexing", test_fair_multiplexing},
    {"backpressure_and_bounded_buffering", test_backpressure_and_bounded_buffering},
    {"resource_limits_and_registration", test_resource_limits_and_registration},
    {"cancellation", test_cancellation},
    {"terminal_failure_propagation", test_terminal_failure_propagation},
    {"shutdown", test_shutdown},
    {"native_completion_rules", test_native_completion_rules},
    {"owed_credit_return_and_conservation", test_owed_credit_return_and_conservation},
    {"credit_exhaustion_and_recovery", test_credit_exhaustion_and_recovery},
    {"control_progress_with_exhausted_data_credits", test_control_progress_with_exhausted_data_credits},
    {"control_only_messages_are_bounded", test_control_only_messages_are_bounded},
    {"credit_violation_injection", test_credit_violation_injection},
    {"slot_not_recycled_before_completion", test_slot_not_recycled_before_completion},
    {"missing_send_completion_is_bounded_and_quarantined", test_missing_send_completion_is_bounded_and_quarantined},
    {"adversarial_send_completions", test_adversarial_send_completions},
    {"adversarial_recv_completions", test_adversarial_recv_completions},
    {"out_of_order_send_completions_are_safe", test_out_of_order_send_completions_are_safe},
    {"delayed_completions_are_safe", test_delayed_completions_are_safe},
    {"timeouts", test_timeouts},
    {"framed_receive_fragmentation", test_framed_receive_fragmentation},
    {"framed_receive_rejected_header", test_framed_receive_rejected_header},
    {"framed_receive_partial_then_silent", test_framed_receive_partial_then_silent},
    {"framed_receive_abort_and_cancel", test_framed_receive_abort_and_cancel},
    {"framed_receive_concurrent", test_framed_receive_concurrent},
    {"slot_sizes_transfer", test_slot_sizes_transfer},
    {"slot_size_violations", test_slot_size_violations},
    {"slot_size_negotiation_and_limits", test_slot_size_negotiation_and_limits},
    {"poll_counters", test_poll_counters},
};

int main(int argc, char **argv)
{
    return run_tests(kTests, sizeof(kTests) / sizeof(kTests[0]), argc, argv);
}
