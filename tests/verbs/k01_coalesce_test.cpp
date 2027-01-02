// K01 mitigation prototype: opt-in coalescing of small framed sends (LinkConfig::coalesce_framed_max, BOLTCCL_VERBS_COALESCE_FRAMED_MAX).
// A framed send whose header and payload together are at most the limit (default 0 = off; at most 256 bytes and one slot's payload) leaves as ONE link send
// from a fixed stack buffer instead of two. The wire format and the receiver are unchanged. Covered here, at 4096 and 16384 slots:
//   * exact payload and the number of Data messages, for sender coalescing off/on against a receiver with the combined framed receive on/off;
//   * boundary sizes (header + payload = limit, limit + 1, zero-length payload, header only) and the limit's caps;
//   * header rejection with a joined segment (unleased: link fails; leased: only the channel closes, another channel keeps working), destination untouched;
//   * abort of a blocked coalesced send with window 0 and with a window of the header only (run under ASan with stack-use-after-return for the stack buffer's lifetime);
//   * repeats, two channels concurrently, both directions.
#include "test_support.hpp"

#include "../../src/transport/verbs/native_config.hpp"
#include "../../src/transport/verbs/stream_transport.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <stdexcept>
#include <thread>

using namespace verbs_test;

namespace
{
constexpr std::uint8_t kSentinel = 0xa5;
struct Pair2
{
    TestFabric fab;
    TestQp *qa, *qb;
    std::shared_ptr<VerbsLink> a, b;
    std::atomic<bool> stop{false};
    std::thread fabric;
    std::unique_ptr<LinkRunner> ra, rb;
    Pair2(LinkConfig c, LinkConfig d) : fab(1)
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
    ~Pair2()
    {
        if (ra) ra->stop();
        if (rb) rb->stop();
        stop = true;
        fabric.join();
    }
};

template <class Pred>
bool wait_for(Pred p, int ms = 3000)
{
    for (int i = 0; i < ms; ++i)
    {
        if (p()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return p();
}

LinkConfig cfg_for(std::uint32_t slot, std::uint32_t coalesce, bool combined, bool leased = false)
{
    LinkConfig c = default_cfg();
    c.slot_bytes = slot;
    c.coalesce_framed_max = coalesce;
    c.combined_framed_recv = combined;
    if (leased)
    {
        c.link_version = kLinkVersionLeased;
        c.channels = 32;
    }
    return c;
}

bool untouched(const std::vector<std::uint8_t> &v)
{
    return std::all_of(v.begin(), v.end(), [](std::uint8_t x) { return x == kSentinel; });
}

// One framed message A -> B through the real transport. Returns the number of Data segments A emitted for it.
std::uint64_t one_message(std::uint32_t slot, std::uint32_t coalesce, bool recv_combined, std::size_t hb, std::size_t pb, bool &ok)
{
    Pair2 p(cfg_for(slot, coalesce, true), cfg_for(slot, 0, recv_combined));
    VerbsStreamTransport ta(p.a, 0, "a"), tb(p.b, 0, "b");
    const auto head = pattern(hb, 9), body = pattern(pb, 4);
    std::vector<std::uint8_t> hdr(hb, 0), dst(pb, kSentinel);
    std::thread sender([&] { ta.send_framed(head.data(), head.size(), body.data(), body.size()); });
    tb.recv_framed(hdr.data(), hb, dst.data(), pb, [&](const void *h) { (void)h; });
    sender.join();
    ok = hdr == head && dst == body && !p.a->failed() && !p.b->failed();
    wait_for([&] { return p.a->stats().data_segments_sent >= 1; });
    return p.a->stats().data_segments_sent;
}
} // namespace

static void test_matrix_and_boundaries()
{
    for (const std::uint32_t slot : {4096u, 16384u})
        for (const bool rc : {true, false})
        {
            bool ok = false;
            // Off (default): two Data messages, exactly the existing behaviour.
            INV(one_message(slot, 0, rc, 16, 64, ok) == 2 && ok);
            // On, within the limit: header and payload in one message when the receiver has announced both (combined receive). With the combined receive
            // off the receiver announces the header first, the joined segment is cut at the header, and the payload follows: two Data messages, still exact.
            INV(one_message(slot, 256, rc, 16, 64, ok) == (rc ? 1u : 2u) && ok);
            INV(one_message(slot, 256, rc, 16, 240, ok) == (rc ? 1u : 2u) && ok); // 16 + 240 = the limit
            INV(one_message(slot, 256, rc, 16, 241, ok) == 2 && ok);              // one byte over: the unchanged path
            INV(one_message(slot, 256, rc, 16, 4000, ok) == (slot == 4096 ? 2u : 2u) && ok);
            INV(one_message(slot, 256, rc, 16, 1, ok) == (rc ? 1u : 2u) && ok);
            INV(one_message(slot, 256, rc, 16, 0, ok) == 1 && ok); // zero-length payload: the header alone, unchanged path
            INV(one_message(slot, 64, rc, 16, 64, ok) == 2 && ok); // 80 > a limit of 64: unchanged path
        }
    // The limit's caps: the configured value, the 256-byte buffer and one slot's payload.
    for (const std::uint32_t slot : {4096u, 16384u})
    {
        Pair2 p(cfg_for(slot, 256, true), cfg_for(slot, 0, true));
        INV(p.a->coalesce_framed_limit() == 256 && p.b->coalesce_framed_limit() == 0);
    }
    Pair2 q(cfg_for(4096, 100000, true), cfg_for(4096, 48, true));
    INV(q.a->coalesce_framed_limit() == 256 && q.b->coalesce_framed_limit() == 48);
}

// A rejected header: the destination is untouched. Unleased: the link fails. Leased: only the channel closes and another channel keeps working.
static void test_header_rejection()
{
    for (const std::uint32_t slot : {4096u, 16384u})
        for (const bool leased : {false, true})
        {
            Pair2 p(cfg_for(slot, 256, true, leased), cfg_for(slot, 0, true, leased));
            if (leased)
            {
                INV(p.a->lease_open(0, 1) == LinkErr::Ok && p.b->lease_open(0, 1) == LinkErr::Ok);
                INV(p.a->lease_open(2, 3) == LinkErr::Ok && p.b->lease_open(2, 3) == LinkErr::Ok);
            }
            VerbsStreamTransport ta(p.a, 0, "a", leased), tb(p.b, 0, "b", leased);
            const auto head = pattern(16, 3), body = pattern(64, 5);
            std::vector<std::uint8_t> hdr(16, 0), dst(64, kSentinel);
            std::atomic<bool> sender_ended{false};
            std::thread sender([&] {
                try
                {
                    ta.send_framed(head.data(), head.size(), body.data(), body.size());
                }
                catch (const boltccl::Error &)
                {
                }
                sender_ended = true;
            });
            bool own = false;
            try
            {
                tb.recv_framed(hdr.data(), 16, dst.data(), 64, [](const void *) { throw std::out_of_range("bad header"); });
            }
            catch (const std::out_of_range &)
            {
                own = true;
            }
            INV(own);
            INV(untouched(dst)); // the joined segment carried the payload; none of it was written
            tb.abort("receiver rejected the frame");
            sender.join();
            INV(untouched(dst));
            if (leased)
            {
                INV(wait_for([&] { return p.b->channel_info(0).local_closed; }) && !p.b->failed());
                VerbsStreamTransport ta1(p.a, 2, "a1", true), tb1(p.b, 2, "b1", true); // the other channel survives
                std::vector<std::uint8_t> h1(16, 0), d1(64, kSentinel);
                std::thread s1([&] { ta1.send_framed(head.data(), head.size(), body.data(), body.size()); });
                tb1.recv_framed(h1.data(), 16, d1.data(), 64, [](const void *) {});
                s1.join();
                INV(h1 == head && d1 == body);
            }
            else
                INV(wait_for([&] { return p.b->failed(); }));
        }
}

// A coalesced send blocked on credit, ended by an abort: window 0 (the receiver posted nothing) and window 16 (the receiver posted the header only, so the
// joined segment was emitted up to the header and the rest waits). The stack buffer is gone when send_framed throws; ASan (stack-use-after-return) checks that
// nothing reads it afterwards.
static void test_abort_blocked_send()
{
    for (const std::uint32_t slot : {4096u, 16384u})
        for (const int window : {0, 16})
            for (int rep = 0; rep < 20; ++rep)
            {
                Pair2 p(cfg_for(slot, 256, true), cfg_for(slot, 0, true));
                VerbsStreamTransport ta(p.a, 0, "a"), tb(p.b, 0, "b");
                const auto head = pattern(16, 3), body = pattern(64, 5);
                std::vector<std::uint8_t> hdr(16, 0);
                std::atomic<int> outcome{0}; // 1 aborted, 2 other
                std::thread sender([&] {
                    try
                    {
                        ta.send_framed(head.data(), head.size(), body.data(), body.size());
                        outcome = 2;
                    }
                    catch (const boltccl::Error &e)
                    {
                        outcome = e.code() == boltccl::ErrorCode::Aborted ? 1 : 3;
                    }
                });
                std::thread header_recv;
                if (window == 16) header_recv = std::thread([&] { try { tb.recv(hdr.data(), 16); } catch (const boltccl::Error &) {} });
                // window 16: the joined segment must really have been emitted up to the header (one Data message out, the rest waiting on credit) before the abort
                if (window == 16) INV(wait_for([&] { return p.a->stats().data_segments_sent >= 1; }));
                else std::this_thread::sleep_for(std::chrono::milliseconds(1 + rep % 3));
                INV(outcome == 0); // blocked: a send that cannot get its credit never completes by itself
                ta.abort("the owner gives up");
                sender.join();
                tb.abort("cleanup");
                if (header_recv.joinable()) header_recv.join();
                INV(outcome == 1); // ended by the abort, with the Aborted code, and nothing is left reading its buffer
            }
}

// Repeats, two channels at once, both directions, with the limit on at both ends and the combined receive on or off.
static void test_repeats_two_channels_both_directions()
{
    for (const std::uint32_t slot : {4096u, 16384u})
        for (const bool rc : {true, false})
        {
            LinkConfig ca = cfg_for(slot, 256, rc), cb = cfg_for(slot, 256, rc);
            Pair2 p(ca, cb);
            std::atomic<int> bad{0};
            auto stream = [&](std::shared_ptr<VerbsLink> from, std::shared_ptr<VerbsLink> to, std::uint16_t ch, int n, int seed) {
                VerbsStreamTransport ts(from, ch, "s"), tr(to, ch, "r");
                std::thread tx([&] {
                    for (int i = 0; i < n; ++i)
                    {
                        const auto h = pattern(16, seed + i), b = pattern(static_cast<std::size_t>(1 + (i * 37) % 300), seed * 7 + i);
                        try { ts.send_framed(h.data(), h.size(), b.data(), b.size()); } catch (...) { ++bad; return; }
                    }
                });
                for (int i = 0; i < n; ++i)
                {
                    const auto h = pattern(16, seed + i), b = pattern(static_cast<std::size_t>(1 + (i * 37) % 300), seed * 7 + i);
                    std::vector<std::uint8_t> hh(16, 0), bb(b.size(), kSentinel);
                    try { tr.recv_framed(hh.data(), 16, bb.data(), bb.size(), [](const void *) {}); } catch (...) { ++bad; break; }
                    if (hh != h || bb != b) ++bad;
                }
                tx.join();
            };
            std::thread t0([&] { stream(p.a, p.b, 0, 150, 1); });
            std::thread t1([&] { stream(p.a, p.b, 1, 150, 2); });
            std::thread t2([&] { stream(p.b, p.a, 2, 150, 3); });
            t0.join();
            t1.join();
            t2.join();
            INV(bad == 0 && !p.a->failed() && !p.b->failed());
        }
}

// The environment switch: unset = off for explicit native at the 4096-byte slot, 0..256 accepted, above 256 refused. (The Linux default at 16 KiB, profile and explicit native, is tested in native_transport_test.)
static void test_environment_switch()
{
    unsetenv("BOLTCCL_VERBS_COALESCE_FRAMED_MAX");
    setenv("BOLTCCL_TRANSPORT", "native", 1);
    INV(native_setup_from_environment().link.coalesce_framed_max == 0);
    setenv("BOLTCCL_VERBS_COALESCE_FRAMED_MAX", "256", 1);
    INV(native_setup_from_environment().link.coalesce_framed_max == 256);
    setenv("BOLTCCL_VERBS_COALESCE_FRAMED_MAX", "257", 1);
    bool threw = false;
    try { (void)native_setup_from_environment(); } catch (const boltccl::Error &) { threw = true; }
    INV(threw);
    unsetenv("BOLTCCL_VERBS_COALESCE_FRAMED_MAX");
    unsetenv("BOLTCCL_TRANSPORT");
}

static const Test kTests[] = {
    {"environment_switch", test_environment_switch},
    {"matrix_and_boundaries", test_matrix_and_boundaries},
    {"header_rejection", test_header_rejection},
    {"abort_blocked_send", test_abort_blocked_send},
    {"repeats_two_channels_both_directions", test_repeats_two_channels_both_directions},
};

int main(int argc, char **argv)
{
    return run_tests(kTests, sizeof(kTests) / sizeof(kTests[0]), argc, argv);
}
