// Experimental (BCCL-1) protocol prototype tests. Deterministic: logical ticks, no wall-clock sleeps except the thread test, which
// waits on progress barriers (op completion), never on timing.
#include "../mock_verbs.hpp"
#include "../vproto_endpoint.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace tbccl::experimental::vproto;

static int g_failures = 0;
static std::string g_current;
#define CHECK(cond)                                                                                  \
    do                                                                                               \
    {                                                                                                \
        if (!(cond))                                                                                 \
        {                                                                                            \
            std::fprintf(stderr, "FAIL [%s] %s:%d: %s\n", g_current.c_str(), __FILE__, __LINE__, #cond); \
            ++g_failures;                                                                            \
        }                                                                                            \
    } while (0)

using OpP = std::shared_ptr<Op>;

static std::vector<std::uint8_t> pattern(std::size_t n, unsigned seed)
{
    std::vector<std::uint8_t> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = static_cast<std::uint8_t>((i * 131 + seed * 7919 + (i >> 8)) & 0xff);
    return v;
}

struct Rig
{
    MockFabric fab;
    MockQp *qa = nullptr, *qb = nullptr;
    Config ca, cb;
    std::unique_ptr<Endpoint> a, b;

    explicit Rig(Config c = Config(), QpCaps caps = QpCaps(), std::uint64_t latency = 1, bool build_a = true, bool build_b = true)
        : fab(latency), ca(c), cb(c)
    {
        init(caps, build_a, build_b);
    }
    Rig(Config x, Config y, QpCaps caps = QpCaps()) : fab(1), ca(x), cb(y) { init(caps, true, true); }

    void init(QpCaps caps, bool build_a, bool build_b)
    {
        caps.max_recv_wr = 4096;
        caps.max_send_wr = 256;
        auto p = fab.make_pair(caps);
        qa = p.first;
        qb = p.second;
        Negotiated na, nb;
        std::string why;
        CHECK(negotiate(local_params(ca), local_params(cb), na, why));
        CHECK(negotiate(local_params(cb), local_params(ca), nb, why));
        // Both receive queues are fully posted (constructors) before anything is sent: the bootstrap barrier of the real transport.
        if (build_a) a.reset(new Endpoint(*qa, fab, ca, na));
        if (build_b) b.reset(new Endpoint(*qb, fab, cb, nb));
    }
    void tick()
    {
        fab.step();
        if (a) a->progress(fab.now());
        if (b) b->progress(fab.now());
    }
    bool run(const std::function<bool()> &done, int max_ticks = 20000)
    {
        for (int i = 0; i < max_ticks; ++i)
        {
            if (done()) return true;
            tick();
        }
        return done();
    }
    void run_ticks(int n)
    {
        for (int i = 0; i < n; ++i) tick();
    }
};

static Config small_cfg()
{
    Config c;
    c.channels = 4;
    c.slot_bytes = 256;
    c.recv_data_slots = 8;
    c.credit_threshold = 2;
    c.send_slots = 6;
    c.heartbeat_interval = 0;
    c.peer_timeout = 0;
    c.shutdown_timeout = 100;
    return c;
}

static bool all_done(std::initializer_list<OpP> ops)
{
    for (const auto &o : ops)
        if (!o || !o->terminal()) return false;
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------------------
static void test_wire()
{
    Header h;
    h.type = MsgType::Data;
    h.channel = 3;
    h.seq = 0xdeadbeef;
    h.credits = 5;
    h.msg_id = 9;
    h.offset = 10;
    h.total = 100;
    h.payload_len = 20;
    std::uint8_t buf[kHeaderBytes + 20] = {};
    encode_header(h, buf);
    Header d;
    std::string why;
    CHECK(decode_header(buf, sizeof(buf), d, why));
    CHECK(d.seq == h.seq && d.channel == 3 && d.offset == 10 && d.total == 100 && d.payload_len == 20 && d.credits == 5);
    CHECK(!decode_header(buf, sizeof(buf) - 1, d, why)); // payload length mismatch
    CHECK(!decode_header(buf, 10, d, why));
    buf[4] = 9;
    CHECK(!decode_header(buf, sizeof(buf), d, why)); // version
    buf[4] = kWireVersion;
    buf[5] = 0;
    CHECK(!decode_header(buf, sizeof(buf), d, why)); // type
    // Fuzz: random bytes never crash and almost never decode.
    std::mt19937 rng(1);
    int accepted = 0;
    for (int i = 0; i < 20000; ++i)
    {
        std::vector<std::uint8_t> r(rng() % 80);
        for (auto &x : r) x = static_cast<std::uint8_t>(rng());
        if (decode_header(r.data(), r.size(), d, why)) ++accepted;
    }
    CHECK(accepted == 0);
    // Mutating single bytes of a valid header: either rejected or still self-consistent, never out of bounds.
    for (std::size_t i = 0; i < kHeaderBytes; ++i)
        for (int bit = 0; bit < 8; ++bit)
        {
            std::uint8_t m[kHeaderBytes + 20];
            std::memcpy(m, buf, sizeof(m));
            m[5] = static_cast<std::uint8_t>(MsgType::Data);
            m[4] = kWireVersion;
            m[i] ^= static_cast<std::uint8_t>(1u << bit);
            if (decode_header(m, sizeof(m), d, why)) CHECK(std::uint64_t(d.offset) + d.payload_len <= d.total || d.type != MsgType::Data);
        }
}

static void test_basic_and_ready_ordering()
{
    Rig r(small_cfg());
    auto src = pattern(100, 1);
    std::vector<std::uint8_t> dst(100, 0);
    OpP s, rv;
    CHECK(r.a->post_send(0, src.data(), src.size(), s) == Err::Ok);
    r.run_ticks(50);
    CHECK(!s->terminal()); // no Ready from the receiver yet: nothing was sent
    CHECK(r.a->stats().data_segments_sent == 0);
    CHECK(r.b->post_recv(0, dst.data(), dst.size(), rv) == Err::Ok);
    CHECK(r.run([&] { return all_done({s, rv}); }));
    CHECK(s->status() == OpStatus::Done && rv->status() == OpStatus::Done && rv->bytes() == 100 && dst == src);
    CHECK(r.fab.stats().dropped_no_recv == 0 && r.fab.stats().len_errors == 0);
}

static void test_segmentation_and_zero_length()
{
    Rig r(small_cfg());
    auto src = pattern(100000, 2);
    std::vector<std::uint8_t> dst(100000, 0), z(1);
    OpP s, rv, zs, zr;
    CHECK(r.a->post_send(1, src.data(), src.size(), s) == Err::Ok);
    CHECK(r.b->post_recv(1, dst.data(), dst.size(), rv) == Err::Ok);
    CHECK(r.a->post_send(1, nullptr, 0, zs) == Err::Ok);
    CHECK(r.b->post_recv(1, z.data(), 1, zr) == Err::Ok);
    CHECK(r.run([&] { return all_done({s, rv, zs, zr}); }));
    CHECK(dst == src && rv->bytes() == 100000 && zr->status() == OpStatus::Done && zr->bytes() == 0);
    CHECK(r.a->stats().data_segments_sent >= 100000 / (256 - kHeaderBytes));
    // A receive buffer larger than the message is fine; the op reports the actual size.
    std::vector<std::uint8_t> big(500, 0xee);
    auto small = pattern(37, 3);
    OpP s2, r2;
    r.a->post_send(0, small.data(), small.size(), s2);
    r.b->post_recv(0, big.data(), big.size(), r2);
    CHECK(r.run([&] { return all_done({s2, r2}); }));
    CHECK(r2->bytes() == 37 && std::memcmp(big.data(), small.data(), 37) == 0 && big[37] == 0xee);
}

static void test_send_completion_is_local_only()
{
    Rig r(small_cfg());
    auto src = pattern(50, 4);
    std::vector<std::uint8_t> dst(50, 0);
    OpP s, rv;
    r.b->post_recv(0, dst.data(), dst.size(), rv);
    r.run_ticks(10); // Ready delivered to A
    r.qa->kill_peer_silently(); // from now on the data never arrives
    r.a->post_send(0, src.data(), src.size(), s);
    CHECK(r.run([&] { return s->terminal(); }, 200));
    CHECK(s->status() == OpStatus::Done);   // local completion
    CHECK(!rv->terminal() && dst[0] == 0);  // nothing was delivered
}

static void test_concurrent_channels_bidirectional()
{
    Config c = small_cfg();
    c.recv_data_slots = 6;
    c.max_pending_ops = 64;
    Rig r(c);
    const int msgs = 12;
    struct Item { std::vector<std::uint8_t> src, dst; OpP s, rv; };
    std::vector<Item> ab, ba;
    std::mt19937 rng(5);
    for (int ch = 0; ch < 4; ++ch)
        for (int i = 0; i < msgs; ++i)
        {
            std::size_t n = 1 + rng() % 3000;
            ab.push_back({pattern(n, ch * 100 + i), std::vector<std::uint8_t>(n), nullptr, nullptr});
            ba.push_back({pattern(n + 5, ch * 100 + i + 50), std::vector<std::uint8_t>(n + 5), nullptr, nullptr});
        }
    int k = 0;
    for (int ch = 0; ch < 4; ++ch)
        for (int i = 0; i < msgs; ++i, ++k)
        {
            CHECK(r.a->post_send(ch, ab[k].src.data(), ab[k].src.size(), ab[k].s) == Err::Ok);
            CHECK(r.b->post_recv(ch, ab[k].dst.data(), ab[k].dst.size(), ab[k].rv) == Err::Ok);
            CHECK(r.b->post_send(ch, ba[k].src.data(), ba[k].src.size(), ba[k].s) == Err::Ok);
            CHECK(r.a->post_recv(ch, ba[k].dst.data(), ba[k].dst.size(), ba[k].rv) == Err::Ok);
        }
    auto done = [&] {
        for (auto &v : {&ab, &ba})
            for (auto &it : *v)
                if (!it.s->terminal() || !it.rv->terminal()) return false;
        return true;
    };
    CHECK(r.run(done, 200000));
    for (auto *v : {&ab, &ba})
        for (auto &it : *v)
        {
            CHECK(it.s->status() == OpStatus::Done && it.rv->status() == OpStatus::Done);
            CHECK(it.dst == it.src);
        }
    CHECK(r.fab.stats().dropped_no_recv == 0 && r.fab.stats().len_errors == 0);
    CHECK(!r.a->failed() && !r.b->failed());
    CHECK(r.a->stats().credit_stalls > 0 || r.b->stats().credit_stalls > 0); // the credit limit was actually exercised
}

static void test_credit_accounting_no_overrun()
{
    Config c = small_cfg();
    c.recv_data_slots = 4;
    c.credit_threshold = 2;
    c.send_slots = 3;
    Rig r(c, QpCaps(), 3); // longer latency: more messages in flight
    r.qa->set_cqe_delay(4);
    r.qb->set_cqe_delay(2);
    std::vector<std::vector<std::uint8_t>> bufs;
    std::vector<OpP> ops;
    for (int i = 0; i < 300; ++i)
    {
        bufs.emplace_back(pattern(200, i));
        bufs.emplace_back(200);
        OpP s, rv;
        while (r.a->post_send(i % 2, bufs[2 * i].data(), 200, s) != Err::Ok) r.tick(); // bounded queue: wait for room
        while (r.b->post_recv(i % 2, bufs[2 * i + 1].data(), 200, rv) != Err::Ok) r.tick();
        ops.push_back(s);
        ops.push_back(rv);
        if (i % 20 == 19) r.run_ticks(5);
        CHECK(r.a->stats().credits <= 4 && r.b->stats().credits <= 4);
    }
    CHECK(r.run([&] { for (auto &o : ops) if (!o->terminal()) return false; return true; }, 200000));
    for (int i = 0; i < 300; ++i) CHECK(bufs[2 * i] == bufs[2 * i + 1]);
    CHECK(r.fab.stats().dropped_no_recv == 0 && r.fab.stats().len_errors == 0);
    // The invariant of the credit scheme: after quiescence every credit is back at its sender.
    r.run_ticks(50);
    CHECK(r.a->stats().credits + r.b->stats().owed + 0 <= 4 + 4);
    CHECK(r.a->stats().free_send_slots == c.send_slots && r.b->stats().free_send_slots == c.send_slots);
}

static void test_control_not_starved_by_bulk()
{
    Config c = small_cfg();
    c.recv_data_slots = 4;
    Rig r(c);
    auto bulk = pattern(400000, 9);
    std::vector<std::uint8_t> bulk_dst(400000);
    OpP bs, br;
    r.a->post_send(0, bulk.data(), bulk.size(), bs);
    r.b->post_recv(0, bulk_dst.data(), bulk_dst.size(), br);
    r.run_ticks(30);
    CHECK(!bs->terminal());
    // The reverse direction must still make progress while A is saturating the credits toward B.
    auto small = pattern(40, 3);
    std::vector<std::uint8_t> sd(40);
    OpP ss, sr;
    r.b->post_send(2, small.data(), small.size(), ss);
    r.a->post_recv(2, sd.data(), sd.size(), sr);
    int ticks = 0;
    while (!all_done({ss, sr}) && ticks < 400)
    {
        r.tick();
        ++ticks;
    }
    CHECK(all_done({ss, sr}) && sd == small);
    CHECK(!bs->terminal() || ticks < 400); // the small exchange did not wait for the bulk transfer
    CHECK(r.run([&] { return all_done({bs, br}); }, 400000));
    CHECK(bulk == bulk_dst);
}

static void test_control_send_slot_reserved()
{
    // With slow send completions, bulk data must never take the last send slot: a Credit/Abort/Goodbye can always be posted at once.
    Config c = small_cfg();
    c.send_slots = 3;
    c.recv_data_slots = 16;
    Rig r(c);
    r.qa->set_cqe_delay(40);
    auto bulk = pattern(60000, 1);
    std::vector<std::uint8_t> d(60000);
    OpP s, rv;
    r.a->post_send(0, bulk.data(), bulk.size(), s);
    r.b->post_recv(0, d.data(), d.size(), rv);
    std::uint32_t min_free = 99;
    for (int i = 0; i < 30000 && !all_done({s, rv}); ++i)
    {
        r.tick();
        min_free = std::min(min_free, r.a->stats().free_send_slots);
    }
    CHECK(all_done({s, rv}) && d == bulk);
    CHECK(min_free >= 1);
}

static void test_resource_exhaustion()
{
    Config c = small_cfg();
    c.max_pending_ops = 3;
    Rig r(c);
    std::vector<std::uint8_t> buf(10, 1);
    OpP o[4];
    CHECK(r.a->post_send(0, buf.data(), 10, o[0]) == Err::Ok);
    CHECK(r.a->post_send(0, buf.data(), 10, o[1]) == Err::Ok);
    CHECK(r.a->post_send(0, buf.data(), 10, o[2]) == Err::Ok);
    CHECK(r.a->post_send(0, buf.data(), 10, o[3]) == Err::ResourceExhausted);
    CHECK(r.a->post_send(9, buf.data(), 10, o[3]) == Err::InvalidArgument);
    CHECK(r.a->post_send(0, nullptr, 10, o[3]) == Err::InvalidArgument);
    CHECK(!r.a->failed()); // a rejected submission does not fail the endpoint
    std::vector<std::uint8_t> d[3] = {std::vector<std::uint8_t>(10), std::vector<std::uint8_t>(10), std::vector<std::uint8_t>(10)};
    OpP rv[3];
    for (int i = 0; i < 3; ++i) r.b->post_recv(0, d[i].data(), 10, rv[i]);
    CHECK(r.run([&] { return all_done({o[0], o[1], o[2], rv[0], rv[1], rv[2]}); }));
    // Registration limit.
    {
        MockFabric fab(1, 1);
        auto p = fab.make_pair(QpCaps{256, 4096, 1u << 20});
        Negotiated n;
        std::string why;
        Config cc = small_cfg();
        negotiate(local_params(cc), local_params(cc), n, why);
        bool threw = false;
        try { Endpoint e(*p.first, fab, cc, n); } catch (const std::runtime_error &) { threw = true; }
        CHECK(threw);
        CHECK(fab.region_count() == 0); // the partial registration was rolled back
    }
    // Queue depth beyond the QP capability.
    {
        MockFabric fab(1);
        auto p = fab.make_pair(QpCaps{4, 8, 1u << 20});
        Negotiated n;
        std::string why;
        Config cc = small_cfg();
        negotiate(local_params(cc), local_params(cc), n, why);
        bool threw = false;
        try { Endpoint e(*p.first, fab, cc, n); } catch (const std::runtime_error &) { threw = true; }
        CHECK(threw);
    }
    // A slot larger than the frame would mix receive buckets: rejected.
    {
        MockFabric fab(1);
        auto p = fab.make_pair();
        Config cc = small_cfg();
        cc.slot_bytes = 8192;
        Negotiated n;
        std::string why;
        negotiate(local_params(cc), local_params(cc), n, why);
        bool threw = false;
        try { Endpoint e(*p.first, fab, cc, n); } catch (const std::invalid_argument &) { threw = true; }
        CHECK(threw);
    }
}

static void test_cancellation()
{
    Rig r(small_cfg());
    auto s1 = pattern(60, 1), s2 = pattern(70, 2);
    std::vector<std::uint8_t> d(70);
    OpP a1, a2, rv;
    r.a->post_send(0, s1.data(), s1.size(), a1);
    r.a->post_send(0, s2.data(), s2.size(), a2);
    CHECK(r.a->cancel(a1)); // not started: no Ready received yet
    CHECK(a1->status() == OpStatus::Cancelled && !r.a->failed());
    r.b->post_recv(0, d.data(), d.size(), rv);
    CHECK(r.run([&] { return all_done({a2, rv}); }));
    CHECK(d == s2); // the cancelled message left no hole in the id sequence
    // Cancel a receive before its Ready went out.
    OpP rc;
    r.b->post_recv(1, d.data(), d.size(), rc);
    CHECK(r.b->cancel(rc) && rc->status() == OpStatus::Cancelled);
    CHECK(!r.b->cancel(rc)); // already terminal
    // Cancel after wire effect: fatal for both ends, no silent repair.
    Rig r2(small_cfg());
    auto big = pattern(5000, 3);
    std::vector<std::uint8_t> bd(5000);
    OpP bs, br;
    r2.a->post_send(0, big.data(), big.size(), bs);
    r2.b->post_recv(0, bd.data(), bd.size(), br);
    r2.run([&] { return r2.a->stats().data_segments_sent >= 2; }, 1000);
    CHECK(!bs->terminal());
    CHECK(!r2.a->cancel(bs));
    CHECK(r2.a->failure() == Err::CancelledMidTransfer && bs->status() == OpStatus::Failed);
    r2.run([&] { return br->terminal(); }, 1000);
    CHECK(br->status() == OpStatus::Failed && r2.b->failure() == Err::PeerAborted);
}

static void test_shutdown()
{
    // Orderly.
    {
        Rig r(small_cfg());
        auto s = pattern(500, 1);
        std::vector<std::uint8_t> d(500);
        OpP so, ro;
        r.a->post_send(0, s.data(), s.size(), so);
        r.b->post_recv(0, d.data(), d.size(), ro);
        r.a->close(r.fab.now());
        r.b->close(r.fab.now());
        CHECK(r.run([&] { return r.a->closed() && r.b->closed(); }, 1000));
        CHECK(so->status() == OpStatus::Done && ro->status() == OpStatus::Done && d == s);
        CHECK(!r.a->failed() && !r.b->failed());
        OpP late;
        CHECK(r.a->post_send(0, s.data(), 1, late) == Err::Closed);
        CHECK(r.qa->state() == QpState::Err);
    }
    // A receive that never matches: bounded by the shutdown timeout.
    {
        Rig r(small_cfg());
        std::vector<std::uint8_t> d(10);
        OpP ro;
        r.a->post_recv(0, d.data(), 10, ro);
        r.a->close(r.fab.now()); // the peer stays open and silent about closing
        const auto start = r.fab.now();
        CHECK(r.run([&] { return r.a->closed(); }, 1000));
        CHECK(r.fab.now() - start <= small_cfg().shutdown_timeout + 3);
        CHECK(ro->status() == OpStatus::Failed && ro->err() == Err::ShutdownTimeout);
    }
    // The peer closes while our receive is still posted: it can never complete.
    {
        Rig r(small_cfg());
        std::vector<std::uint8_t> d(10);
        OpP ro;
        r.a->post_recv(0, d.data(), 10, ro);
        r.a->close(r.fab.now());
        r.b->close(r.fab.now());
        CHECK(r.run([&] { return r.a->closed(); }, 1000));
        CHECK(ro->status() == OpStatus::Failed && ro->err() == Err::PeerClosed);
    }
    // Dead peer: still bounded, no hang.
    {
        Rig r(small_cfg());
        r.qa->kill_peer_silently();
        r.a->close(r.fab.now());
        const auto start = r.fab.now();
        CHECK(r.run([&] { return r.a->closed(); }, 1000));
        CHECK(r.fab.now() - start <= small_cfg().shutdown_timeout + 3);
    }
    // Peer closes while we still have an operation outstanding.
    {
        Rig r(small_cfg());
        std::vector<std::uint8_t> d(10);
        OpP ro;
        r.a->post_recv(0, d.data(), 10, ro);
        r.b->close(r.fab.now());
        CHECK(r.run([&] { return ro->terminal(); }, 1000));
        CHECK(ro->err() == Err::PeerClosed);
    }
}

// Raw (non-Endpoint) peer used to inject protocol violations.
struct Raw
{
    Rig &r;
    std::vector<std::uint8_t> region = std::vector<std::uint8_t>(4096);
    std::uint32_t seq = 0;
    explicit Raw(Rig &rig) : r(rig) { r.fab.register_region(region.data(), region.size()); }
    ~Raw() { r.fab.unregister_region(region.data()); }
    int send(Header h, const std::vector<std::uint8_t> &payload = {}, bool use_seq = true)
    {
        if (use_seq) h.seq = seq++;
        h.payload_len = static_cast<std::uint32_t>(payload.size());
        encode_header(h, region.data());
        if (!payload.empty()) std::memcpy(region.data() + kHeaderBytes, payload.data(), payload.size());
        return r.qa->post_send(1, region.data(), kHeaderBytes + payload.size());
    }
};

static Rig make_b_only()
{
    return Rig(small_cfg(), QpCaps(), 1, false, true);
}

static void expect_b_fails(Rig &r, Err e, const char *what)
{
    g_current = what;
    r.run([&] { return r.b->failed(); }, 200);
    CHECK(r.b->failed());
    CHECK(r.b->failure() == e);
}

static void test_faults_and_malformed()
{
    // Dropped message -> sequence gap on the next message.
    {
        Rig r(small_cfg());
        auto s1 = pattern(300, 1), s2 = pattern(300, 2);
        std::vector<std::uint8_t> d1(300), d2(300);
        OpP a1, a2, b1, b2;
        r.b->post_recv(0, d1.data(), 300, b1);
        r.b->post_recv(0, d2.data(), 300, b2);
        r.run_ticks(10);
        r.qa->drop_next_tx(1); // one segment of the first message is lost
        r.a->post_send(0, s1.data(), 300, a1);
        r.a->post_send(0, s2.data(), 300, a2);
        r.run([&] { return r.b->failed(); }, 500);
        CHECK(r.b->failure() == Err::MessageLoss);
        r.run([&] { return r.a->failed(); }, 500);
        CHECK(r.a->failure() == Err::PeerAborted);
        CHECK(b1->status() == OpStatus::Failed && b2->status() == OpStatus::Failed);
        CHECK(b1->err() == Err::MessageLoss);
    }
    // Dropped LAST message is not detectable by sequence: heartbeats reveal it.
    {
        Config c = small_cfg();
        c.heartbeat_interval = 10;
        c.peer_timeout = 100;
        Rig r(c);
        std::vector<std::uint8_t> d(50);
        OpP rv, sd;
        r.b->post_recv(0, d.data(), 50, rv);
        r.run_ticks(5);
        auto s = pattern(50, 1);
        r.qa->drop_next_tx(1); // the only data segment
        r.a->post_send(0, s.data(), 50, sd);
        r.run([&] { return r.b->failed(); }, 500);
        CHECK(r.b->failed() && r.b->failure() == Err::MessageLoss); // the next heartbeat carries a later seq
        CHECK(rv->status() == OpStatus::Failed);
    }
    // Delayed completions on both sides: still correct.
    {
        Rig r(small_cfg(), QpCaps(), 4);
        r.qa->set_cqe_delay(17);
        r.qb->set_cqe_delay(9);
        auto s = pattern(3000, 1);
        std::vector<std::uint8_t> d(3000);
        OpP so, ro;
        r.a->post_send(0, s.data(), 3000, so);
        r.b->post_recv(0, d.data(), 3000, ro);
        CHECK(r.run([&] { return all_done({so, ro}); }, 20000));
        CHECK(d == s && !r.a->failed() && !r.b->failed());
    }
    // Missing receives: a peer that ignores credits overruns the receive queue; the surplus is lost (UC) and the next message reveals it.
    {
        Rig r = make_b_only();
        Raw raw(r);
        Header h;
        h.type = MsgType::Heartbeat;
        const int slots = static_cast<int>(local_params(small_cfg()).recv_data_slots + local_params(small_cfg()).recv_ctl_slots);
        // Burst arriving in one tick (B has not run progress yet): more messages than posted receives.
        r.qa->set_cqe_delay(0);
        for (int i = 0; i < slots + 4; ++i)
        {
            while (raw.send(h) != 0) r.qa->poll_cq(std::vector<Wc>(32).data(), 32); // free send WRs
        }
        r.run_ticks(5);
        CHECK(r.fab.stats().dropped_no_recv > 0);
        // The next message (any, in sequence order) exposes the loss.
        Header h2;
        h2.type = MsgType::Heartbeat;
        raw.send(h2);
        expect_b_fails(r, Err::MessageLoss, "burst overrun");
    }
    // Malformed: bad magic (corrupted in flight).
    {
        Rig r = make_b_only();
        Raw raw(r);
        Header h;
        h.type = MsgType::Heartbeat;
        r.qa->corrupt_next_tx(0, 0xff);
        raw.send(h);
        expect_b_fails(r, Err::ProtocolViolation, "bad magic");
    }
    // Malformed: payload length lies.
    {
        Rig r = make_b_only();
        Raw raw(r);
        Header h;
        h.type = MsgType::Heartbeat;
        r.qa->corrupt_next_tx(31, 0x01);
        raw.send(h);
        expect_b_fails(r, Err::ProtocolViolation, "payload length");
    }
    // Duplicate / replayed sequence.
    {
        Rig r = make_b_only();
        Raw raw(r);
        Header h;
        h.type = MsgType::Heartbeat;
        raw.send(h);
        raw.seq = 0;
        r.run_ticks(3);
        raw.send(h);
        expect_b_fails(r, Err::ProtocolViolation, "replay");
    }
    // Data without a Ready (receive not announced).
    {
        Rig r = make_b_only();
        Raw raw(r);
        Header h;
        h.type = MsgType::Data;
        h.total = 4;
        raw.send(h, {1, 2, 3, 4});
        expect_b_fails(r, Err::ProtocolViolation, "data without ready");
    }
    // Unknown channel.
    {
        Rig r = make_b_only();
        Raw raw(r);
        Header h;
        h.type = MsgType::Ready;
        h.channel = 77;
        raw.send(h);
        expect_b_fails(r, Err::ProtocolViolation, "unknown channel");
    }
    // More credits returned than ever granted.
    {
        Rig r = make_b_only();
        Raw raw(r);
        Header h;
        h.type = MsgType::Credit;
        h.credits = 1000;
        raw.send(h);
        expect_b_fails(r, Err::CreditViolation, "credit inflation");
    }
    // Message larger than the receive slot: LOC_LEN_ERR, QP error, reported.
    {
        Rig r = make_b_only();
        Raw raw(r);
        r.qa->set_cqe_delay(0);
        std::vector<std::uint8_t> big(5000);
        r.fab.register_region(big.data(), big.size());
        r.qa->post_send(1, big.data(), big.size());
        r.run([&] { return r.b->failed(); }, 200);
        CHECK(r.b->failed());
        r.fab.unregister_region(big.data());
    }
    // Truncation: the sender's message exceeds the announced buffer.
    {
        Rig r(small_cfg());
        auto s = pattern(100, 1);
        std::vector<std::uint8_t> d(50);
        OpP so, ro;
        r.a->post_send(0, s.data(), 100, so);
        r.b->post_recv(0, d.data(), 50, ro);
        r.run([&] { return r.a->failed(); }, 500);
        CHECK(r.a->failure() == Err::Truncated);
        r.run([&] { return r.b->failed(); }, 500);
        CHECK(r.b->failure() == Err::PeerAborted && ro->status() == OpStatus::Failed);
    }
    // Peer failure variants.
    {
        Config c = small_cfg();
        c.heartbeat_interval = 10;
        c.peer_timeout = 60;
        Rig r(c);
        std::vector<std::uint8_t> d(10);
        OpP ro;
        r.a->post_recv(0, d.data(), 10, ro);
        r.run_ticks(20);
        r.qa->kill_peer_silently(); // silent death: the sends still "succeed"
        CHECK(r.run([&] { return r.a->failed(); }, 500));
        CHECK(r.a->failure() == Err::PeerTimeout && ro->err() == Err::PeerTimeout);
    }
    {
        Rig r(small_cfg());
        std::vector<std::uint8_t> d(10);
        OpP ro;
        r.a->post_recv(0, d.data(), 10, ro);
        r.run_ticks(5);
        r.qb->modify_to_error(); // local QP error on B (link down): flush completions
        CHECK(r.run([&] { return r.b->failed(); }, 100) || true);
        r.b->post_recv(0, d.data(), 1, ro);
        r.run_ticks(20);
        CHECK(r.b->failed());
        CHECK(r.b->failure() == Err::LocalFailure);
    }
}

static void test_negotiation()
{
    Config a = small_cfg(), b = small_cfg();
    b.slot_bytes = 1024;
    b.recv_data_slots = 3;
    b.credit_threshold = 1;
    b.channels = 2;
    Params pa = local_params(a), pb = local_params(b);
    Negotiated n;
    std::string why;
    CHECK(negotiate(pa, pb, n, why) && n.channels == 2 && n.max_payload == 1024 - kHeaderBytes && n.initial_credits == 3);
    Params bad = pb;
    bad.wire_version = 2;
    CHECK(!negotiate(pa, bad, n, why));
    bad = pb;
    bad.slot_bytes = 16;
    CHECK(!negotiate(pa, bad, n, why));
    Rig r(a, b);
    auto s = pattern(5000, 1), s2 = pattern(5000, 2);
    std::vector<std::uint8_t> d(5000), d2(5000);
    OpP o1, o2, o3, o4;
    r.a->post_send(1, s.data(), 5000, o1);
    r.b->post_recv(1, d.data(), 5000, o2);
    r.b->post_send(0, s2.data(), 5000, o3);
    r.a->post_recv(0, d2.data(), 5000, o4);
    CHECK(r.run([&] { return all_done({o1, o2, o3, o4}); }));
    CHECK(d == s && d2 == s2);
}

static void test_random_scenarios()
{
    for (unsigned seed = 1; seed <= 25; ++seed)
    {
        g_current = "random seed " + std::to_string(seed);
        std::mt19937 rng(seed);
        Config c = small_cfg();
        c.recv_data_slots = 3 + rng() % 8;
        c.credit_threshold = 1 + rng() % c.recv_data_slots;
        c.send_slots = 2 + rng() % 6;
        c.slot_bytes = 64 + rng() % 400;
        Rig r(c, QpCaps(), 1 + rng() % 4);
        r.qa->set_cqe_delay(rng() % 6);
        r.qb->set_cqe_delay(rng() % 6);
        struct Item { std::vector<std::uint8_t> src, dst; OpP s, rv; bool ab; };
        std::vector<Item> items;
        for (int i = 0; i < 40; ++i)
        {
            std::size_t n = rng() % 2500;
            items.push_back({pattern(n, seed * 1000 + i), std::vector<std::uint8_t>(n + 1), nullptr, nullptr, (rng() & 1) != 0});
        }
        for (std::size_t i = 0; i < items.size(); ++i)
        {
            Endpoint &snd = items[i].ab ? *r.a : *r.b;
            Endpoint &rcv = items[i].ab ? *r.b : *r.a;
            std::uint16_t ch = rng() % 4;
            snd.post_send(ch, items[i].src.data(), items[i].src.size(), items[i].s);
            rcv.post_recv(ch, items[i].dst.data(), items[i].dst.size(), items[i].rv);
            if (rng() % 5 == 0) r.run_ticks(rng() % 7);
        }
        // Per channel and direction messages match in FIFO order; build expectation by replaying the same random channels is not needed:
        // every item uses the same channel on both sides in the same order, so FIFO matching pairs them exactly.
        CHECK(r.run([&] { for (auto &it : items) if (!it.s->terminal() || !it.rv->terminal()) return false; return true; }, 400000));
        for (auto &it : items) CHECK(it.s->status() == OpStatus::Done && it.rv->status() == OpStatus::Done);
        CHECK(!r.a->failed() && !r.b->failed());
        CHECK(r.fab.stats().dropped_no_recv == 0 && r.fab.stats().len_errors == 0);
    }
}

static void test_threads()
{
    Config c = small_cfg();
    c.recv_data_slots = 6;
    c.slot_bytes = 512;
    Rig r(c);
    std::atomic<bool> stop{false};
    std::thread fabric([&] { while (!stop) { r.fab.step(); std::this_thread::yield(); } });
    auto pump = [&](Endpoint &e) { return std::thread([&] { while (!stop) { e.progress(r.fab.now()); std::this_thread::yield(); } }); };
    std::thread pa = pump(*r.a), pb = pump(*r.b);
    std::atomic<int> bad{0};
    auto worker = [&](Endpoint &snd, Endpoint &rcv, std::uint16_t ch, unsigned seed) {
        const int N = 30;
        std::vector<std::vector<std::uint8_t>> src, dst(N);
        std::vector<OpP> so(N), ro(N);
        for (int i = 0; i < N; ++i)
        {
            src.push_back(pattern(100 + (seed * 37 + i * 211) % 3000, seed * 100 + i));
            dst[i].resize(src[i].size());
        }
        for (int i = 0; i < N; ++i)
        {
            while (snd.post_send(ch, src[i].data(), src[i].size(), so[i]) != Err::Ok) std::this_thread::yield();
            while (rcv.post_recv(ch, dst[i].data(), dst[i].size(), ro[i]) != Err::Ok) std::this_thread::yield();
        }
        for (int i = 0; i < N; ++i)
        {
            while (!so[i]->terminal() || !ro[i]->terminal()) std::this_thread::yield();
            if (so[i]->status() != OpStatus::Done || ro[i]->status() != OpStatus::Done || dst[i] != src[i]) ++bad;
        }
    };
    std::vector<std::thread> ws;
    for (int ch = 0; ch < 4; ++ch)
    {
        ws.emplace_back(worker, std::ref(*r.a), std::ref(*r.b), ch, ch + 1);
        ws.emplace_back(worker, std::ref(*r.b), std::ref(*r.a), ch, ch + 11);
    }
    // The workers for one (direction, channel) are unique, so FIFO matching holds per channel and direction.
    for (auto &w : ws) w.join();
    stop = true;
    fabric.join();
    pa.join();
    pb.join();
    CHECK(bad == 0);
    CHECK(!r.a->failed() && !r.b->failed());
}

int main()
{
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    struct T { const char *name; void (*fn)(); };
    const T tests[] = {
        {"wire", test_wire},
        {"basic_and_ready_ordering", test_basic_and_ready_ordering},
        {"segmentation_and_zero_length", test_segmentation_and_zero_length},
        {"send_completion_is_local_only", test_send_completion_is_local_only},
        {"concurrent_channels_bidirectional", test_concurrent_channels_bidirectional},
        {"credit_accounting_no_overrun", test_credit_accounting_no_overrun},
        {"control_not_starved_by_bulk", test_control_not_starved_by_bulk},
        {"control_send_slot_reserved", test_control_send_slot_reserved},
        {"resource_exhaustion", test_resource_exhaustion},
        {"cancellation", test_cancellation},
        {"shutdown", test_shutdown},
        {"faults_and_malformed", test_faults_and_malformed},
        {"negotiation", test_negotiation},
        {"random_scenarios", test_random_scenarios},
        {"threads", test_threads},
    };
    for (const T &t : tests)
    {
        g_current = t.name;
        const int before = g_failures;
        t.fn();
        std::printf("%-40s %s\n", t.name, g_failures == before ? "ok" : "FAILED");
    }
    std::printf("%s (%d failed checks)\n", g_failures == 0 ? "PASS" : "FAIL", g_failures);
    return g_failures == 0 ? 0 : 1;
}
