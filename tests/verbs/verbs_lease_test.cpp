// Leased channels of the VerbsLink (link protocol version 2, hub links): wire format, channel life cycle, isolation of one lease from the
// others, the discard rule, control progress under credit exhaustion, fairness, and the cases that must stay link-fatal. Deterministic:
// two links over the mock fabric, one tick = 1 ms, no threads.
#include "test_support.hpp"

#include "../../src/transport/verbs/stream_transport.hpp"

#include <map>
#include <set>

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

LinkConfig leased_cfg(std::uint16_t channels = 32)
{
    LinkConfig c = default_cfg();
    c.link_version = kLinkVersionLeased;
    c.channels = channels;
    return c;
}

// Both ends take the same pair.
void open_pair(Rig &r, std::uint16_t first, std::uint16_t second)
{
    INV(r.a->lease_open(first, second) == LinkErr::Ok);
    INV(r.b->lease_open(first, second) == LinkErr::Ok);
}

// Close and release both channels of a pair on one side.
void close_pair(VerbsLink &l, std::uint16_t first, std::uint16_t second, bool abort = false)
{
    for (std::uint16_t c : {first, second})
    {
        l.channel_close(c, abort, LinkErr::LocalAbort, "test");
        l.channel_release(c);
    }
}

bool is_free(VerbsLink &l, std::uint16_t c) { return l.channel_info(c).phase == ChannelPhase::Free; }

} // namespace

// ----- wire --------------------------------------------------------------------------------------------------------------------

static void test_wire()
{
    LinkHeader h;
    h.type = MsgType::Heartbeat;
    h.seq = 7;
    std::uint8_t v1[kLinkHeaderBytes], v1b[kLinkHeaderBytes], v2[kLinkHeaderBytes];
    encode_link_header(h, v1);
    encode_link_header(h, v1b, kLinkVersion);
    INV(std::memcmp(v1, v1b, sizeof v1) == 0 && v1[4] == 1); // version 1 bytes are what they always were
    encode_link_header(h, v2, kLinkVersionLeased);
    INV(v2[4] == 2);

    LinkHeader d;
    std::string why;
    INV(decode_link_header(v1, sizeof v1, d, why));
    INV(!decode_link_header(v2, sizeof v2, d, why) && why == "bad link version"); // a version 1 link refuses a version 2 header
    INV(decode_link_header(v2, sizeof v2, d, why, kLinkSlotBytes, kLinkVersionLeased));
    INV(!decode_link_header(v1, sizeof v1, d, why, kLinkSlotBytes, kLinkVersionLeased)); // and the other way round

    // LeaseCtl exists on version 2 only.
    LeaseCtlEntry e[3] = {{0, LeaseCtlKind::Goodbye, 0}, {5, LeaseCtlKind::Abort, 9}, {31, LeaseCtlKind::Goodbye, 0}};
    std::uint8_t msg[kLinkHeaderBytes + 12];
    LinkHeader lc;
    lc.type = MsgType::LeaseCtl;
    lc.payload_len = 12;
    encode_link_header(lc, msg, kLinkVersionLeased);
    encode_lease_ctl(e, 3, msg + kLinkHeaderBytes);
    INV(decode_link_header(msg, sizeof msg, d, why, kLinkSlotBytes, kLinkVersionLeased) && d.type == MsgType::LeaseCtl);
    std::vector<LeaseCtlEntry> out;
    INV(decode_lease_ctl(msg + kLinkHeaderBytes, 12, out, why) && out.size() == 3 && out[1].channel == 5 && out[1].kind == LeaseCtlKind::Abort &&
        out[1].code == 9 && out[2].channel == 31);
    encode_link_header(lc, msg, kLinkVersion);
    INV(!decode_link_header(msg, sizeof msg, d, why)); // version 1 header: bad
    msg[4] = 1;
    msg[5] = 7;
    INV(!decode_link_header(msg, sizeof msg, d, why)); // type 7 on a version 1 link: unknown type

    // Malformed LeaseCtl is refused.
    auto bad = [&](std::uint32_t len, std::uint16_t channel, std::uint64_t value) {
        std::uint8_t m[kLinkHeaderBytes + 256] = {};
        LinkHeader x;
        x.type = MsgType::LeaseCtl;
        x.payload_len = len;
        x.channel = channel;
        x.value = value;
        encode_link_header(x, m, kLinkVersionLeased);
        return decode_link_header(m, kLinkHeaderBytes + len, d, why, kLinkSlotBytes, kLinkVersionLeased);
    };
    INV(!bad(0, 0, 0) && !bad(6, 0, 0) && !bad(260, 0, 0) && !bad(4, 1, 0) && !bad(4, 0, 1));
    // The slot size rule of version 1 holds for the new type as well: the payload length must match the received size at 4096.
    INV(!decode_lease_ctl(msg + kLinkHeaderBytes, 0, out, why) && !decode_lease_ctl(msg + kLinkHeaderBytes, 6, out, why));
    std::uint8_t unknown[4] = {0, 1, 9, 0};
    INV(!decode_lease_ctl(unknown, 4, out, why));
    // Fuzz: decoding arbitrary bytes never crashes and only accepts what re-encodes consistently.
    std::mt19937 rng(7);
    int accepted = 0;
    for (int i = 0; i < 20000; ++i)
    {
        std::uint8_t m[kLinkHeaderBytes + 16];
        for (auto &b : m) b = static_cast<std::uint8_t>(rng());
        if (i % 2 == 0)
        {
            LinkHeader x;
            x.type = MsgType::LeaseCtl;
            x.payload_len = 16;
            encode_link_header(x, m, kLinkVersionLeased);
        }
        if (decode_link_header(m, sizeof m, d, why, kLinkSlotBytes, kLinkVersionLeased)) ++accepted;
    }
    INV(accepted >= 10000); // every header built as a LeaseCtl with valid fields is accepted; the random ones almost never are
}

// ----- life cycle ----------------------------------------------------------------------------------------------------------------

static void test_free_channels_and_api_limits()
{
    Rig r(leased_cfg(), QueuePairCaps());
    StreamOpPtr op;
    std::uint8_t byte = 0;
    INV(r.a->leased() && r.a->channel_count() == 32);
    INV(r.a->post_send(0, &byte, 1, op) == LinkErr::Closed); // a Free channel carries nothing
    INV(r.a->post_recv(0, &byte, 1, op) == LinkErr::Closed);
    INV(r.a->lease_open(0, 0) == LinkErr::InvalidArgument && r.a->lease_open(0, 32) == LinkErr::InvalidArgument);
    INV(r.a->lease_open(0, 1) == LinkErr::Ok);
    INV(r.a->lease_open(1, 2) == LinkErr::ResourceExhausted); // channel 1 is taken; nothing was half-opened
    INV(is_free(*r.a, 2));
    INV(r.a->post_send(0, &byte, 1, op) == LinkErr::Ok);
    INV(r.a->channels_free(2, 3) && !r.a->channels_free(0, 3));

    // A version 1 link has no leases.
    Rig v1;
    INV(!v1.a->leased() && v1.a->lease_open(0, 1) == LinkErr::InvalidArgument && !v1.a->channels_free(0, 1));
    v1.a->channel_close(0, true, LinkErr::LocalAbort, "x"); // no-op
    INV(!v1.a->failed());
}

static void test_transfer_close_reuse()
{
    Rig r(leased_cfg(), QueuePairCaps());
    open_pair(r, 6, 7);
    for (int round = 0; round < 3; ++round)
    {
        auto s0 = pattern(50000, 10 + round), s1 = pattern(9000, 20 + round);
        std::vector<std::uint8_t> d0(s0.size()), d1(s1.size());
        auto a0 = post_send(*r.a, 6, s0.data(), s0.size());
        auto b0 = post_recv(*r.b, 6, d0.data(), d0.size());
        auto b1 = post_send(*r.b, 7, s1.data(), s1.size());
        auto a1 = post_recv(*r.a, 7, d1.data(), d1.size());
        LIVE(r.run([&] { return a0->terminal() && b0->terminal() && a1->terminal() && b1->terminal(); }));
        INV(a0->status() == OpStatus::Done && b0->status() == OpStatus::Done && a1->status() == OpStatus::Done && b1->status() == OpStatus::Done);
        INV(d0 == s0 && d1 == s1);
        INV(r.a->channel_info(6).sent_total == s0.size() && r.b->channel_info(6).received_total == s0.size());
        // Clean close on both sides (any order): the pair retires and its counters return to zero.
        close_pair(*r.a, 6, 7);
        LIVE(r.run([&] { return r.b->channel_info(6).peer_closed; }));
        INV(!is_free(*r.a, 6)); // the peer's close arrived at A? B has not closed yet: A waits for it
        close_pair(*r.b, 6, 7);
        LIVE(r.run([&] { return is_free(*r.a, 6) && is_free(*r.a, 7) && is_free(*r.b, 6) && is_free(*r.b, 7); }));
        INV(r.a->channel_info(6).epoch == static_cast<std::uint32_t>(round + 1) && r.a->channel_info(6).sent_total == 0 &&
            r.b->channel_info(6).received_total == 0 && r.b->channel_info(6).advertised_window == 0 && r.a->channel_info(6).peer_window == 0);
        INV(!r.a->failed() && !r.b->failed());
        // The same pair again, on both ends.
        LIVE(r.a->wait_channels_free(6, 7, 1) && r.b->wait_channels_free(6, 7, 1));
        open_pair(r, 6, 7);
    }
}

static void test_clean_close_waits_for_operations()
{
    Rig r(leased_cfg(), QueuePairCaps());
    open_pair(r, 0, 1);
    auto src = pattern(30000, 3);
    std::vector<std::uint8_t> dst(src.size());
    auto s = post_send(*r.a, 0, src.data(), src.size());
    auto v = post_recv(*r.b, 0, dst.data(), dst.size());
    r.a->channel_close(0, false, LinkErr::Ok, "done"); // clean: the send may finish first
    StreamOpPtr op;
    std::uint8_t one = 0;
    INV(r.a->post_send(0, &one, 1, op) == LinkErr::Closed); // but nothing new is accepted
    LIVE(r.run([&] { return s->terminal() && v->terminal(); }));
    INV(s->status() == OpStatus::Done && v->status() == OpStatus::Done && dst == src);
    LIVE(r.run([&] { return r.b->channel_info(0).peer_closed; }));
    INV(r.b->channel_info(0).local_closed); // answered at once
}

static void test_clean_close_deadline_fails_stuck_operations()
{
    LinkConfig c = leased_cfg();
    c.shutdown_timeout_ms = 300;
    Rig r(c, QueuePairCaps());
    open_pair(r, 0, 1);
    std::vector<std::uint8_t> sink(100);
    auto stuck = post_recv(*r.a, 0, sink.data(), sink.size()); // nobody will ever send
    r.a->channel_close(0, false, LinkErr::Ok, "done");
    r.run_ticks(200);
    INV(!stuck->terminal());
    LIVE(r.run([&] { return stuck->terminal(); }, 400));
    INV(stuck->status() == OpStatus::Failed && stuck->err() == LinkErr::ShutdownTimeout);
    INV(!r.a->failed());
}

static void test_release_without_close_aborts()
{
    Rig r(leased_cfg(), QueuePairCaps());
    open_pair(r, 2, 3);
    std::vector<std::uint8_t> sink(10);
    auto v = post_recv(*r.b, 2, sink.data(), sink.size());
    r.a->channel_release(2);
    r.a->channel_release(3);
    LIVE(r.run([&] { return v->terminal(); }));
    INV(v->status() == OpStatus::Failed && v->err() == LinkErr::PeerAborted);
    std::vector<LinkEvent> ev;
    LIVE(r.run([&] { return r.b->take_events(ev); }));
    INV(!ev.empty() && ev[0].err == LinkErr::PeerAborted);
    close_pair(*r.b, 2, 3);
    LIVE(r.run([&] { return is_free(*r.a, 2) && is_free(*r.b, 2) && is_free(*r.a, 3) && is_free(*r.b, 3); }));
    INV(!r.a->failed() && !r.b->failed());
}

// ----- isolation -----------------------------------------------------------------------------------------------------------------

static void test_abort_isolated_from_other_leases()
{
    // Latency 15: a lot of the aborted lease's data is still in flight when the abort is sent.
    Rig r(leased_cfg(), QueuePairCaps(), 15);
    for (std::uint16_t k = 0; k < 5; ++k) open_pair(r, static_cast<std::uint16_t>(2 * k), static_cast<std::uint16_t>(2 * k + 1));
    constexpr std::size_t kSize = 400000;
    std::vector<std::vector<std::uint8_t>> src(10), dst(10, std::vector<std::uint8_t>(kSize));
    std::vector<StreamOpPtr> sends, recvs;
    for (std::uint16_t c = 0; c < 10; ++c)
    {
        src[c] = pattern(kSize, c + 1);
        sends.push_back(post_send(*r.a, c, src[c].data(), kSize));
        recvs.push_back(post_recv(*r.b, c, dst[c].data(), kSize));
    }
    r.run_ticks(60); // transfers are well under way on every channel
    INV(!sends[4]->terminal() && !recvs[4]->terminal());
    // Lease 2 (channels 4 and 5) is aborted by the receiving side.
    close_pair(*r.b, 4, 5, /*abort=*/true);
    INV(recvs[4]->terminal() && recvs[4]->status() == OpStatus::Failed && recvs[4]->err() == LinkErr::LocalAbort);
    const std::set<std::uint16_t> doomed = {4, 5};
    LIVE(r.run([&] {
        for (std::uint16_t c = 0; c < 10; ++c)
            if (!doomed.count(c) && !(sends[c]->terminal() && recvs[c]->terminal())) return false;
        return sends[4]->terminal() && sends[5]->terminal();
    }, 60000));
    for (std::uint16_t c = 0; c < 10; ++c)
    {
        if (doomed.count(c)) continue;
        INV(sends[c]->status() == OpStatus::Done && recvs[c]->status() == OpStatus::Done && dst[c] == src[c]);
    }
    INV(sends[4]->status() == OpStatus::Failed && sends[4]->err() == LinkErr::PeerAborted);
    INV(!r.a->failed() && !r.b->failed());
    INV(r.b->stats().discarded_segments > 0); // data that was in flight at the abort was consumed and dropped, not a protocol error
    std::vector<LinkEvent> ev;
    r.a->take_events(ev);
    std::set<std::uint16_t> seen;
    for (const auto &e : ev)
    {
        seen.insert(e.channel);
        INV(e.err == LinkErr::PeerAborted);
    }
    INV(seen == doomed);
    // Each event names the generation of its channel: after the pair is leased again an event of the old lease can be told from the new one.
    for (const auto &e : ev) INV(e.epoch == r.a->channel_info(e.channel).epoch);
    const std::uint32_t old_epoch4 = r.a->channel_info(4).epoch;
    // The aborted lease retires once A has closed its side too, and its channels can be leased again.
    close_pair(*r.a, 4, 5);
    LIVE(r.run([&] { return is_free(*r.a, 4) && is_free(*r.b, 4) && is_free(*r.a, 5) && is_free(*r.b, 5); }));
    INV(r.a->channel_info(4).epoch == old_epoch4 + 1 && r.b->channel_info(4).epoch >= 1); // a new generation
    open_pair(r, 4, 5);
    auto s = pattern(1000, 99);
    std::vector<std::uint8_t> d(s.size());
    auto x = post_send(*r.a, 4, s.data(), s.size());
    auto y = post_recv(*r.b, 4, d.data(), d.size());
    LIVE(r.run([&] { return x->terminal() && y->terminal(); }));
    INV(x->status() == OpStatus::Done && d == s);
}

// send_framed posts the header and then the payload. When the payload cannot be posted the stream of that channel is in the middle of a frame.
// On a leased channel that is the lease's abort, not the link's: the peer's receive (which saw the header) fails with PeerAborted, the other
// leases do not notice, and the pair can be leased again afterwards.
static void test_send_framed_payload_post_failure_is_lease_scoped()
{
    Rig r(leased_cfg(), QueuePairCaps(), 4);
    open_pair(r, 0, 1);
    open_pair(r, 2, 3);
    const std::uint32_t cap = leased_cfg().max_pending_ops;
    std::vector<std::vector<std::uint8_t>> fill(cap - 1, std::vector<std::uint8_t>(16, 1));
    std::vector<StreamOpPtr> fills;
    for (auto &f : fill) fills.push_back(post_send(*r.a, 0, f.data(), f.size())); // the channel's send queue is one short of full
    // The other lease has a transfer going on throughout.
    auto other_src = pattern(600000, 3);
    std::vector<std::uint8_t> other_dst(other_src.size());
    auto os = post_send(*r.a, 2, other_src.data(), other_src.size());
    auto orr = post_recv(*r.b, 2, other_dst.data(), other_dst.size());
    // The peer waits for a frame (header and payload) on the channel that is about to fail.
    std::vector<std::uint8_t> peer_buf(1 << 16);
    auto peer_recv = post_recv(*r.b, 0, peer_buf.data(), peer_buf.size());
    VerbsStreamTransport tx(std::shared_ptr<VerbsLink>(r.a.get(), [](VerbsLink *) {}), 0, "peer", /*leased=*/true);
    const std::uint8_t header[16] = {1};
    std::vector<std::uint8_t> payload(1000, 7);
    bool threw = false;
    try
    {
        tx.send_framed(header, sizeof header, payload.data(), payload.size()); // header fits (the queue is full with it), the payload does not
    }
    catch (const boltccl::Error &e)
    {
        threw = e.code() == boltccl::ErrorCode::ResourceExhausted || e.code() == boltccl::ErrorCode::TransportError;
    }
    INV(threw);
    INV(r.a->channel_info(0).local_closed); // the lease's channel was closed (aborted) by the failure; the link was not failed
    LIVE(r.run([&] { return peer_recv->terminal() && os->terminal() && orr->terminal(); }, 60000));
    INV(peer_recv->status() == OpStatus::Failed && peer_recv->err() == LinkErr::PeerAborted); // a clean failure, not a hang
    INV(os->status() == OpStatus::Done && orr->status() == OpStatus::Done && other_dst == other_src);
    INV(!r.a->failed() && !r.b->failed());
    for (auto &f : fills) INV(f->terminal());
    close_pair(*r.a, 0, 1);
    close_pair(*r.b, 0, 1);
    LIVE(r.run([&] { return is_free(*r.a, 0) && is_free(*r.b, 0) && is_free(*r.a, 1) && is_free(*r.b, 1); }));
    open_pair(r, 0, 1); // the pair is reusable
    auto s = pattern(5000, 11);
    std::vector<std::uint8_t> d(s.size());
    auto x = post_send(*r.a, 0, s.data(), s.size());
    auto y = post_recv(*r.b, 0, d.data(), d.size());
    LIVE(r.run([&] { return x->terminal() && y->terminal(); }));
    INV(x->status() == OpStatus::Done && d == s);
}

static void test_crossing_aborts()
{
    Rig r(leased_cfg(), QueuePairCaps(), 10);
    open_pair(r, 0, 1);
    auto src = pattern(3000000, 5);
    std::vector<std::uint8_t> dst(src.size());
    auto s = post_send(*r.a, 0, src.data(), src.size());
    auto v = post_recv(*r.b, 0, dst.data(), dst.size());
    r.run_ticks(30);
    INV(!s->terminal() && !v->terminal());
    close_pair(*r.a, 0, 1, true);
    close_pair(*r.b, 0, 1, true); // both abort in the same tick: the two close messages cross
    LIVE(r.run([&] { return is_free(*r.a, 0) && is_free(*r.b, 0) && is_free(*r.a, 1) && is_free(*r.b, 1); }));
    INV(s->status() == OpStatus::Failed && v->status() == OpStatus::Failed);
    INV(!r.a->failed() && !r.b->failed());
}

static void test_burst_of_closes_with_no_traffic()
{
    // 16 leases closed at once from both sides, nothing else on the link: the acknowledgements of the close messages must not wait for
    // data traffic, and the control reserve must hold (the rig audits the control accounting every tick).
    LinkConfig c = leased_cfg();
    c.heartbeat_interval_ms = 0; // no heartbeat to lean on
    c.failure_threshold_ms = 0;
    Rig r(c, QueuePairCaps(), 3);
    for (std::uint16_t k = 0; k < 16; ++k) open_pair(r, static_cast<std::uint16_t>(2 * k), static_cast<std::uint16_t>(2 * k + 1));
    // Closed in waves one tick apart: a later wave has to wait for the acknowledgement of the one before (at most one LeaseCtl is unacknowledged),
    // and with no data and no heartbeat that acknowledgement can only come from the explicit one.
    for (std::uint16_t k = 0; k < 16; ++k)
    {
        close_pair(*r.a, static_cast<std::uint16_t>(2 * k), static_cast<std::uint16_t>(2 * k + 1), k % 2 == 0);
        close_pair(*r.b, static_cast<std::uint16_t>(2 * k), static_cast<std::uint16_t>(2 * k + 1), k % 3 == 0);
        if (k % 4 == 3) r.run_ticks(1);
    }
    const std::uint64_t start = r.fab.now();
    LIVE(r.run([&] {
        for (std::uint16_t ch = 0; ch < 32; ++ch)
            if (!is_free(*r.a, ch) || !is_free(*r.b, ch)) return false;
        return true;
    }, 1500));
    INV(r.fab.now() - start < c.shutdown_timeout_ms);
    INV(!r.a->failed() && !r.b->failed());
    INV(r.a->stats().lease_ctl_sent <= 8 && r.b->stats().lease_ctl_sent <= 8); // coalesced: a handful of messages for 32 channels
    INV(!r.a->stats().segments_per_channel.empty() && !r.b->stats().segments_per_channel.empty()); // the runner's "leased" marker: a leased link reports per-channel segments
    INV(r.a->channel_info(0).epoch == 1);
}

static void test_control_progress_with_data_credits_exhausted()
{
    // Heavy traffic in both directions keeps the data credits at their limit; a lease close sent meanwhile still gets through.
    Rig r(leased_cfg(), QueuePairCaps(), 8);
    for (std::uint16_t k = 0; k < 4; ++k) open_pair(r, static_cast<std::uint16_t>(2 * k), static_cast<std::uint16_t>(2 * k + 1));
    constexpr std::size_t kSize = 1500000;
    std::vector<std::vector<std::uint8_t>> src(6, pattern(kSize, 1)), dst(6, std::vector<std::uint8_t>(kSize));
    std::vector<StreamOpPtr> ops;
    for (std::uint16_t c = 2; c < 8; ++c)
    {
        ops.push_back(post_send(*r.a, c, src[c - 2].data(), kSize));
        ops.push_back(post_recv(*r.b, c, dst[c - 2].data(), kSize));
    }
    r.run_ticks(100);
    const CreditLedger l = r.a->ledger();
    INV(l.unreturned() >= l.limit - 2); // the data credits are essentially used up
    const std::uint64_t t0 = r.fab.now();
    close_pair(*r.a, 0, 1, true);
    LIVE(r.run([&] { return r.b->channel_info(0).peer_closed; }, 400));
    INV(r.fab.now() - t0 < 200);                      // the abort arrived in a few round trips, not after the traffic
    INV(!all_terminal(ops));                           // while the others were still moving
    close_pair(*r.b, 0, 1);
    LIVE(r.run([&] { return all_terminal(ops); }, 200000));
    INV(all_done(ops));
    for (int i = 0; i < 6; ++i) INV(dst[i] == src[i]);
    INV(!r.a->failed() && !r.b->failed());
}

// ----- fairness --------------------------------------------------------------------------------------------------------------------

static void test_round_robin_fairness()
{
    Rig r(leased_cfg(), QueuePairCaps(), 2);
    constexpr int kLeases = 8;
    for (int k = 0; k < kLeases; ++k) open_pair(r, static_cast<std::uint16_t>(2 * k), static_cast<std::uint16_t>(2 * k + 1));
    constexpr std::size_t kSize = 3000000;
    std::vector<std::uint8_t> src(kSize, 7);
    std::vector<std::vector<std::uint8_t>> dst(2 * kLeases, std::vector<std::uint8_t>(kSize));
    std::vector<StreamOpPtr> ops;
    for (std::uint16_t c = 0; c < 2 * kLeases; ++c)
    {
        ops.push_back(post_send(*r.a, c, src.data(), kSize));
        ops.push_back(post_recv(*r.b, c, dst[c].data(), kSize));
    }
    r.run_ticks(300);
    INV(!all_terminal(ops)); // still contending
    const auto per = r.a->stats().segments_per_channel;
    INV(per.size() == 32);
    std::uint64_t lo = ~0ull, hi = 0, sum = 0;
    for (std::uint16_t c = 0; c < 2 * kLeases; ++c)
    {
        lo = std::min(lo, per[c]);
        hi = std::max(hi, per[c]);
        sum += per[c];
    }
    if (hi - lo > 2)
    {
        for (std::uint16_t c = 0; c < 2 * kLeases; ++c) std::fprintf(stderr, " %llu", static_cast<unsigned long long>(per[c]));
        std::fprintf(stderr, "\n");
    }
    INV(sum > 200);
    INV(hi - lo <= 2); // strict per-channel round robin: no channel is ahead of another by more than a segment or two
    for (std::uint16_t c = 2 * kLeases; c < 32; ++c) INV(per[c] == 0);
    // A small message behind the contention waits for at most one segment of every other busy channel (a bounded number of ticks).
    auto small = pattern(100, 2);
    std::vector<std::uint8_t> got(100);
    open_pair(r, 20, 21);
    const std::uint64_t t0 = r.fab.now();
    auto x = post_send(*r.a, 20, small.data(), small.size());
    auto y = post_recv(*r.b, 20, got.data(), got.size());
    LIVE(r.run([&] { return x->terminal() && y->terminal(); }, 500));
    INV(x->status() == OpStatus::Done && got == small);
    INV(r.fab.now() - t0 < 120);
    // Buffers must outlive every operation: end the contention before they go out of scope.
    for (std::uint16_t k = 0; k < kLeases; ++k)
    {
        close_pair(*r.a, static_cast<std::uint16_t>(2 * k), static_cast<std::uint16_t>(2 * k + 1), true);
        close_pair(*r.b, static_cast<std::uint16_t>(2 * k), static_cast<std::uint16_t>(2 * k + 1), true);
    }
    LIVE(r.run([&] { return all_terminal(ops); }, 5000));
    INV(!r.a->failed() && !r.b->failed());
}

// ----- what stays link-fatal ----------------------------------------------------------------------------------------------------------

static void test_cancel_mid_transfer_is_link_fatal()
{
    Rig r(leased_cfg(), QueuePairCaps(), 5);
    open_pair(r, 0, 1);
    open_pair(r, 2, 3);
    auto src = pattern(3000000, 4), other = pattern(5000, 8);
    std::vector<std::uint8_t> dst(src.size()), odst(other.size());
    auto s = post_send(*r.a, 0, src.data(), src.size());
    auto v = post_recv(*r.b, 0, dst.data(), dst.size());
    auto bystander = post_recv(*r.a, 2, odst.data(), odst.size());
    r.run_ticks(25);
    INV(!s->terminal());
    INV(!r.a->cancel(s)); // part of it was posted: cancel is not lease-scoped
    INV(r.a->failed() && r.a->failure() == LinkErr::CancelledMidTransfer);
    INV(bystander->terminal() && bystander->status() == OpStatus::Failed); // the other lease fails too, with the same cause
    LIVE(r.run([&] { return r.b->failed(); }));
    INV(v->status() == OpStatus::Failed);
}

static void test_link_failure_reaches_every_lease()
{
    Rig r(leased_cfg(), QueuePairCaps(), 2);
    for (std::uint16_t k = 0; k < 5; ++k) open_pair(r, static_cast<std::uint16_t>(2 * k), static_cast<std::uint16_t>(2 * k + 1));
    std::vector<std::vector<std::uint8_t>> buf(10, std::vector<std::uint8_t>(64));
    std::vector<StreamOpPtr> a_ops, b_ops;
    for (std::uint16_t c = 0; c < 10; ++c)
    {
        a_ops.push_back(post_recv(*r.a, c, buf[c].data(), 64));
        b_ops.push_back(post_recv(*r.b, c, buf[c].data(), 64));
    }
    r.a->fail_external("injected link failure");
    INV(all_terminal(a_ops));
    for (const auto &o : a_ops) INV(o->status() == OpStatus::Failed && o->err() == LinkErr::LocalAbort);
    LIVE(r.run([&] { return all_terminal(b_ops); }));
    for (const auto &o : b_ops) INV(o->status() == OpStatus::Failed && o->err() == LinkErr::PeerAborted);
    StreamOpPtr op;
    INV(r.a->post_recv(0, buf[0].data(), 1, op) == LinkErr::Closed);
}

static void test_stray_close_on_a_free_channel()
{
    // A closed lease whose set-up was never completed on the other end: the other end answers, and the lease retires as Dead.
    Rig r(leased_cfg(), QueuePairCaps());
    INV(r.a->lease_open(8, 9) == LinkErr::Ok); // B never opens it
    r.a->channel_close(8, true, LinkErr::LocalAbort, "set-up not confirmed");
    r.a->channel_close(9, true, LinkErr::LocalAbort, "set-up not confirmed");
    r.a->channel_release(8, /*quarantine=*/true);
    r.a->channel_release(9, true);
    LIVE(r.run([&] { return r.a->channel_info(8).phase == ChannelPhase::Dead && r.a->channel_info(9).phase == ChannelPhase::Dead; }));
    INV(!r.a->failed() && !r.b->failed());
    INV(is_free(*r.b, 8));
    INV(r.a->lease_open(8, 9) == LinkErr::ResourceExhausted); // never offered again
    INV(!r.a->channels_free(8, 9));
    // The pair next to it is unaffected.
    open_pair(r, 10, 11);
    auto s = pattern(500, 1);
    std::vector<std::uint8_t> d(500);
    auto x = post_send(*r.a, 10, s.data(), s.size());
    auto y = post_recv(*r.b, 10, d.data(), d.size());
    LIVE(r.run([&] { return x->terminal() && y->terminal(); }));
    INV(d == s);
}

namespace
{
struct RawPeer
{
    Rig &r;
    std::vector<std::uint8_t> region = std::vector<std::uint8_t>(4096);
    std::uint32_t seq = 0;
    explicit RawPeer(Rig &rig) : r(rig) { r.fab.register_region(region.data(), region.size()); }
    ~RawPeer() { r.fab.unregister_region(region.data()); }
    void send(LinkHeader h, const std::vector<std::uint8_t> &payload = {}, std::uint8_t version = kLinkVersionLeased)
    {
        h.seq = seq++;
        h.payload_len = static_cast<std::uint32_t>(payload.size());
        encode_link_header(h, region.data(), version);
        if (!payload.empty()) std::memcpy(region.data() + kLinkHeaderBytes, payload.data(), payload.size());
        r.qa->post_send(1, region.data(), kLinkHeaderBytes + payload.size());
        r.run_ticks(4); // the mock fabric reads the buffer on delivery: let this message leave before the next one reuses it
    }
};

void expect_fatal(const char *what, const std::function<void(RawPeer &, Rig &)> &act, LinkErr expected, std::uint32_t version = kLinkVersionLeased)
{
    g_current = what;
    LinkConfig c = leased_cfg();
    c.link_version = version;
    Rig r(c, QueuePairCaps(), 1, false, true);
    r.expect_clean_fabric = false;
    RawPeer raw(r);
    act(raw, r);
    LIVE(r.run([&] { return r.b->failed(); }, 500));
    if (r.b->failure() != expected) std::fprintf(stderr, "  [%s] failure was %s: %s\n", what, link_err_name(r.b->failure()), r.b->failure_message().c_str());
    INV(r.b->failure() == expected);
}
} // namespace

static void test_malformed_peer_behaviour()
{
    auto lease_ctl = [](std::vector<LeaseCtlEntry> entries) {
        std::vector<std::uint8_t> body(entries.size() * 4);
        encode_lease_ctl(entries.data(), entries.size(), body.data());
        return body;
    };
    LinkHeader lc;
    lc.type = MsgType::LeaseCtl;
    expect_fatal("window for a free channel", [&](RawPeer &p, Rig &) {
        LinkHeader h;
        h.type = MsgType::Window;
        h.channel = 3;
        h.value = 10;
        p.send(h);
    }, LinkErr::ProtocolViolation);
    expect_fatal("data for a free channel", [&](RawPeer &p, Rig &) {
        LinkHeader h;
        h.type = MsgType::Data;
        h.channel = 3;
        p.send(h, {1, 2, 3});
    }, LinkErr::ProtocolViolation);
    expect_fatal("lease control for an unknown channel", [&](RawPeer &p, Rig &) { p.send(lc, lease_ctl({{40, LeaseCtlKind::Goodbye, 0}})); },
                 LinkErr::ProtocolViolation);
    expect_fatal("second close of a channel", [&](RawPeer &p, Rig &r) {
        INV(r.b->lease_open(0, 1) == LinkErr::Ok);
        p.send(lc, lease_ctl({{0, LeaseCtlKind::Goodbye, 0}}));
        p.send(lc, lease_ctl({{0, LeaseCtlKind::Goodbye, 0}}));
    }, LinkErr::ProtocolViolation);
    expect_fatal("data after the peer closed the channel", [&](RawPeer &p, Rig &r) {
        INV(r.b->lease_open(0, 1) == LinkErr::Ok);
        p.send(lc, lease_ctl({{0, LeaseCtlKind::Goodbye, 0}}));
        LinkHeader h;
        h.type = MsgType::Data;
        h.channel = 0;
        p.send(h, {1});
    }, LinkErr::ProtocolViolation);
    expect_fatal("data beyond the advertised window after a local close", [&](RawPeer &p, Rig &r) {
        INV(r.b->lease_open(0, 1) == LinkErr::Ok);
        r.b->channel_close(0, true, LinkErr::LocalAbort, "x"); // nothing was ever advertised
        LinkHeader h;
        h.type = MsgType::Data;
        h.channel = 0;
        p.send(h, {1});
    }, LinkErr::ProtocolViolation);
    expect_fatal("malformed lease control payload", [&](RawPeer &p, Rig &) { p.send(lc, {1, 2, 3, 4, 5}); }, LinkErr::ProtocolViolation);
    // A version 1 link neither accepts LeaseCtl nor a version 2 header.
    expect_fatal("lease control on a version 1 link", [&](RawPeer &p, Rig &) { p.send(lc, lease_ctl({{0, LeaseCtlKind::Goodbye, 0}}), kLinkVersion); },
                 LinkErr::ProtocolViolation, kLinkVersion);
    expect_fatal("version 2 header on a version 1 link", [&](RawPeer &p, Rig &) {
        LinkHeader h;
        h.type = MsgType::Heartbeat;
        p.send(h, {}, kLinkVersionLeased);
    }, LinkErr::ProtocolViolation, kLinkVersion);
    expect_fatal("version 1 header on a version 2 link", [&](RawPeer &p, Rig &) {
        LinkHeader h;
        h.type = MsgType::Heartbeat;
        p.send(h, {}, kLinkVersion);
    }, LinkErr::ProtocolViolation);
}

// ----- a frame header rejected by the combined framed receive on a leased channel ------------------------------------------------------
// (BCCL-6B-3) The rejection is attributable to the channel: every link-level check of the segment had passed. Only that channel is closed,
// the rest of its announced window is consumed by the discard rule, the receive slot and its credit come back, every other lease goes on.

static void test_rejected_frame_header_is_lease_scoped()
{
    for (int variant = 0; variant < 2; ++variant) // 0: header and payload in one send (the rest of the first segment is discarded), 1: two sends
    {
        g_current = variant == 0 ? "rejected_frame_header_is_lease_scoped (one send)" : "rejected_frame_header_is_lease_scoped (two sends)";
        Rig r(leased_cfg(), QueuePairCaps(), 3);
        open_pair(r, 0, 1);
        open_pair(r, 2, 3);
        if (g_failures > 0) return; // a mutant or a broken set-up gives FAIL lines, not a crash
        constexpr std::size_t kPay = 300000, kBy = 1500000;
        std::uint8_t head[8] = {};
        std::vector<std::uint8_t> payload(kPay, 0xEE);
        const std::vector<std::uint8_t> guard = payload; // the destination of a rejected frame must never be written
        int calls = 0;
        StreamOpPtr framed;
        INV(r.b->post_recv_framed(0, head, 8, payload.data(), payload.size(), [&calls](const void *) { ++calls; throw std::runtime_error("bad header"); }, framed) == LinkErr::Ok);
        auto by_src = pattern(kBy, 9);
        std::vector<std::uint8_t> by_dst(kBy);
        auto by_recv = post_recv(*r.b, 2, by_dst.data(), by_dst.size());
        auto by_send = post_send(*r.a, 2, by_src.data(), by_src.size());
        auto msg = pattern(8 + kPay, 5);
        std::vector<StreamOpPtr> sends;
        if (variant == 0)
            sends.push_back(post_send(*r.a, 0, msg.data(), msg.size()));
        else
        {
            sends.push_back(post_send(*r.a, 0, msg.data(), 8));
            sends.push_back(post_send(*r.a, 0, msg.data() + 8, kPay));
        }
        LIVE(r.run([&] { return framed->terminal() && by_recv->terminal() && by_send->terminal() && all_terminal(sends); }, 60000));
        if (r.a->failed() || r.b->failed()) // the link failed for one lease's mistake: the failure of this test, not a reason to go on
        {
            INV(!r.a->failed() && !r.b->failed());
            return;
        }
        INV(calls == 1);
        INV(framed->status() == OpStatus::Failed && framed->err() == LinkErr::LocalAbort);
        INV(payload == guard);
        INV(!r.a->failed() && !r.b->failed());
        INV(by_recv->status() == OpStatus::Done && by_send->status() == OpStatus::Done && by_dst == by_src); // the other lease is byte-exact
        const LinkStats st = r.b->stats();
        INV(st.head_rejections_leased == 1);
        INV(st.discarded_bytes > 0 && st.discarded_bytes <= kPay);
        // The channel is closed here; the other lease is untouched and the rejected channels can be leased again.
        INV(r.b->channel_info(0).phase == ChannelPhase::Active && !r.b->channel_info(2).peer_closed);
        close_pair(*r.b, 0, 1);
        close_pair(*r.a, 0, 1);
        LIVE(r.run([&] { return is_free(*r.a, 0) && is_free(*r.b, 0) && is_free(*r.a, 1) && is_free(*r.b, 1); }));
        open_pair(r, 0, 1);
        auto s = pattern(1000, 77);
        std::vector<std::uint8_t> d(s.size());
        auto x = post_send(*r.a, 0, s.data(), s.size());
        auto y = post_recv(*r.b, 0, d.data(), d.size());
        LIVE(r.run([&] { return x->terminal() && y->terminal(); }));
        INV(x->status() == OpStatus::Done && d == s);
        INV(!r.a->failed() && !r.b->failed());
    }
}

// More rejections than there are receive slots, each on a fresh lease of one link that another lease keeps using: no slot and no credit
// is lost (the rig audits the posted receive slots on every tick; the credit ledger must come back to zero in flight).
static void test_rejections_leak_no_slot_or_credit()
{
    Rig r(leased_cfg(), QueuePairCaps(), 1);
    open_pair(r, 2, 3);
    if (g_failures > 0) return;
    constexpr std::size_t kBy = 3000000, kPay = 20000;
    auto by_src = pattern(kBy, 3);
    std::vector<std::uint8_t> by_dst(kBy);
    auto by_recv = post_recv(*r.b, 2, by_dst.data(), by_dst.size());
    auto by_send = post_send(*r.a, 2, by_src.data(), by_src.size());
    const std::uint32_t slots = r.ca.recv_data_slots + r.ca.recv_ctl_slots;
    const int rounds = static_cast<int>(slots) + 12;
    std::uint8_t head[8] = {};
    std::vector<std::uint8_t> payload(kPay);
    auto msg = pattern(8 + kPay, 6);
    for (int k = 0; k < rounds; ++k)
    {
        open_pair(r, 0, 1);
        if (g_failures > 0) return;
        StreamOpPtr framed;
        INV(r.b->post_recv_framed(0, head, 8, payload.data(), payload.size(), [](const void *) { throw std::runtime_error("bad header"); }, framed) == LinkErr::Ok);
        auto send = post_send(*r.a, 0, msg.data(), msg.size());
        LIVE(r.run([&] { return framed->terminal() && send->terminal(); }, 60000));
        INV(framed->status() == OpStatus::Failed);
        close_pair(*r.b, 0, 1);
        close_pair(*r.a, 0, 1);
        LIVE(r.run([&] { return is_free(*r.a, 0) && is_free(*r.b, 0) && is_free(*r.a, 1) && is_free(*r.b, 1); }));
        INV(!r.a->failed() && !r.b->failed());
        if (g_failures > 0) return;
    }
    LIVE(r.run([&] { return by_recv->terminal() && by_send->terminal(); }, 120000));
    INV(by_recv->status() == OpStatus::Done && by_dst == by_src);
    r.run_ticks(200);
    INV(r.b->stats().head_rejections_leased == static_cast<std::uint64_t>(rounds));
    INV(r.b->stats().posted_recv_slots == slots && r.a->stats().posted_recv_slots == slots);
    const CreditLedger la = r.a->ledger(), lb = r.b->ledger();
    INV(la.unreturned() == 0 && lb.unreturned() == 0); // every data credit is back
}

// Link-level violations are not attributable to a channel and stay link-fatal for every lease, with the framed receive posted.
static void test_unattributable_corruption_fails_every_lease()
{
    for (int variant = 0; variant < 3; ++variant)
    {
        const char *names[] = {"data for an unleased channel", "sequence gap", "data that does not continue the stream"};
        g_current = std::string("unattributable_corruption_fails_every_lease: ") + names[variant];
        Rig r(leased_cfg(), QueuePairCaps(), 1, false, true);
        r.expect_clean_fabric = false;
        RawPeer raw(r);
        INV(r.b->lease_open(0, 1) == LinkErr::Ok);
        INV(r.b->lease_open(2, 3) == LinkErr::Ok);
        std::uint8_t head[8] = {};
        std::vector<std::uint8_t> payload(100), by(64);
        StreamOpPtr framed;
        INV(r.b->post_recv_framed(0, head, 8, payload.data(), payload.size(), [](const void *) {}, framed) == LinkErr::Ok);
        auto bystander = post_recv(*r.b, 2, by.data(), by.size());
        LinkHeader h;
        h.type = MsgType::Data;
        h.channel = variant == 0 ? 7 : 2;
        h.value = variant == 2 ? 5 : 0;
        if (variant == 1) raw.seq += 3;
        raw.send(h, {1, 2, 3});
        LIVE(r.run([&] { return r.b->failed(); }, 500));
        INV(r.b->failure() == (variant == 1 ? LinkErr::MessageLoss : LinkErr::ProtocolViolation));
        INV(framed->terminal() && framed->status() == OpStatus::Failed);
        INV(bystander->terminal() && bystander->status() == OpStatus::Failed);
        INV(r.b->stats().head_rejections_leased == 0);
    }
}

static void test_negotiation_refuses_mixed_versions()
{
    LinkParams v1 = local_link_params(default_cfg()), v2 = local_link_params(leased_cfg());
    NegotiatedLink n;
    std::string why;
    INV(v1.link_version == 1 && v2.link_version == 2);
    INV(!negotiate_link(v1, v2, n, why) && !negotiate_link(v2, v1, n, why));
    INV(negotiate_link(v2, v2, n, why) && n.channels == 32);
    LinkParams small = v2;
    small.channels = 8;
    INV(negotiate_link(v2, small, n, why) && n.channels == 8);
}

static void test_close_events_and_idempotence()
{
    Rig r(leased_cfg(), QueuePairCaps());
    open_pair(r, 0, 1);
    std::vector<std::uint8_t> sink(10);
    auto v = post_recv(*r.b, 0, sink.data(), sink.size());
    r.a->channel_close(0, false, LinkErr::Ok, "bye");
    r.run_ticks(3);
    INV(r.a->channel_info(0).local_closed);
    r.a->channel_close(0, true, LinkErr::LocalAbort, "again"); // idempotent: the first close stands
    r.a->channel_close(1, false, LinkErr::Ok, "bye");
    LIVE(r.run([&] { return v->terminal(); }));
    if (v->err() != LinkErr::PeerClosed) std::fprintf(stderr, "  op err %s: %s\n", link_err_name(v->err()), v->message().c_str());
    INV(v->err() == LinkErr::PeerClosed); // a clean close reaches the peer as one
    std::vector<LinkEvent> ev;
    LIVE(r.run([&] { return r.b->take_events(ev); }));
    INV(ev.size() >= 1 && ev[0].err == LinkErr::PeerClosed);
    r.a->channel_release(0);
    r.a->channel_release(1);
    r.b->channel_release(0);
    r.b->channel_release(1);
    LIVE(r.run([&] { return is_free(*r.a, 0) && is_free(*r.b, 0) && is_free(*r.a, 1) && is_free(*r.b, 1); }));
}

static void test_hub_close_after_leases_released()
{
    // The link-wide orderly close still works on a leased link once every lease is gone.
    Rig r(leased_cfg(), QueuePairCaps());
    open_pair(r, 0, 1);
    close_pair(*r.a, 0, 1);
    close_pair(*r.b, 0, 1);
    LIVE(r.run([&] { return is_free(*r.a, 0) && is_free(*r.b, 0); }));
    r.a->close(r.fab.now());
    r.b->close(r.fab.now());
    LIVE(r.run([&] { return r.a->closed() && r.b->closed(); }));
    INV(r.a->failure() == LinkErr::Ok && r.b->failure() == LinkErr::Ok);
}

int main(int argc, char **argv)
{
    static const Test tests[] = {
        {"wire", test_wire},
        {"free_channels_and_api_limits", test_free_channels_and_api_limits},
        {"transfer_close_reuse", test_transfer_close_reuse},
        {"clean_close_waits_for_operations", test_clean_close_waits_for_operations},
        {"clean_close_deadline_fails_stuck_operations", test_clean_close_deadline_fails_stuck_operations},
        {"release_without_close_aborts", test_release_without_close_aborts},
        {"abort_isolated_from_other_leases", test_abort_isolated_from_other_leases},
        {"send_framed_payload_post_failure_is_lease_scoped", test_send_framed_payload_post_failure_is_lease_scoped},
        {"crossing_aborts", test_crossing_aborts},
        {"burst_of_closes_with_no_traffic", test_burst_of_closes_with_no_traffic},
        {"control_progress_with_data_credits_exhausted", test_control_progress_with_data_credits_exhausted},
        {"round_robin_fairness", test_round_robin_fairness},
        {"cancel_mid_transfer_is_link_fatal", test_cancel_mid_transfer_is_link_fatal},
        {"link_failure_reaches_every_lease", test_link_failure_reaches_every_lease},
        {"stray_close_on_a_free_channel", test_stray_close_on_a_free_channel},
        {"malformed_peer_behaviour", test_malformed_peer_behaviour},
        {"rejected_frame_header_is_lease_scoped", test_rejected_frame_header_is_lease_scoped},
        {"rejections_leak_no_slot_or_credit", test_rejections_leak_no_slot_or_credit},
        {"unattributable_corruption_fails_every_lease", test_unattributable_corruption_fails_every_lease},
        {"negotiation_refuses_mixed_versions", test_negotiation_refuses_mixed_versions},
        {"close_events_and_idempotence", test_close_events_and_idempotence},
        {"hub_close_after_leases_released", test_hub_close_after_leases_released},
    };
    return run_tests(tests, sizeof tests / sizeof tests[0], argc, argv);
}
