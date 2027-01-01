// VerbsLink close accounting (BCCL-7K): a link that closes after the PEER closed first answered the peer's Goodbye with a send of its own and must not put the queue pair
// in error while that send is still outstanding. Before the fix close() on a Failed link finished at once: the reply was flushed (the driver counted a flushed send and a late
// frame completion; on a device whose flush completion is not visible at once the link reported posted_sends_at_destroy=1, quiescent=0 and left its pools allocated).
#include "test_support.hpp"

using namespace verbs_test;

namespace
{
// A rig whose side a answers b's Goodbye with its completion HELD: after the loop a has failed with PeerClosed and its reply is outstanding.
void peer_closes_first(Rig &r)
{
    r.audit_each_tick = false;
    r.qa->hold_completions(true, true, false);
    r.b->close(r.fab.now());
    LIVE(r.run([&] { return r.a->failed(); }, 3000));
    INV(r.a->failure() == LinkErr::PeerClosed);
}
} // namespace

// The reply Goodbye is outstanding when the application closes the failed link: the queue pair must stay up until the completion has been consumed.
static void test_reply_goodbye_is_drained_before_error()
{
    Rig r;
    peer_closes_first(r);
    INV(r.qa->outstanding_sends() >= 1);                      // the reply is in flight (its completion withheld)
    r.a->close(r.fab.now());
    r.run_ticks(20);
    INV(!r.qa->in_error());                                   // not flushed behind the application's back
    INV(!r.a->closed());                                      // closing waits, bounded by the shutdown deadline
    r.qa->hold_completions(false);
    LIVE(r.run([&] { return r.a->closed(); }, 3000));
    INV(r.qa->in_error());                                    // now the queue pair goes to error ...
    r.run_ticks(40);                                          // (the receive flush completions of that transition surface)
    INV(r.a->pools_quiescent());
    INV(r.a->stats().msgs_sent == r.a->stats().send_wcs);     // exactly once: every send posted has one successful completion
}

// The completion never comes (a dead device): the wait is bounded by the shutdown deadline and ends as before, with the pools kept (never freed under the device).
static void test_missing_reply_completion_is_bounded()
{
    Rig r;
    peer_closes_first(r);
    r.a->close(r.fab.now());
    const auto start = r.fab.now();
    LIVE(r.run([&] { return r.a->closed(); }, 6000));
    INV(r.fab.now() - start <= r.ca.shutdown_timeout_ms + 5);
    INV(r.qa->in_error());
    INV(!r.a->pools_quiescent());                              // the held completion never surfaced: the pools are not released
}

// A reply whose completion is already consumed: close is immediate, as before.
static void test_close_with_nothing_outstanding_is_immediate()
{
    Rig r;
    r.audit_each_tick = false;
    r.b->close(r.fab.now());
    LIVE(r.run([&] { return r.a->failed() && r.qa->outstanding_sends() == 0; }, 3000));
    r.a->close(r.fab.now());
    r.tick();
    INV(r.a->closed());
    INV(r.a->stats().msgs_sent == r.a->stats().send_wcs);     // no send flushed (flushed_wcs also counts the receives every close flushes)
}

// Repeated create/close/destroy with random completion delays: whichever side closes first, every send has exactly one completion and no link ends non-quiescent.
static void test_repeated_peer_first_closes_account_exactly_once()
{
    for (std::uint32_t seed = 1; seed <= 60; ++seed)
    {
        Rig r;
        r.audit_each_tick = false;
        r.qa->set_random_cqe_delay(6, seed);
        r.qb->set_random_cqe_delay(6, seed + 1000);
        auto s = std::vector<std::uint8_t>(3000, static_cast<std::uint8_t>(seed));
        std::vector<std::uint8_t> d(3000);
        StreamOpPtr so, ro;
        INV(r.a->post_send(0, s.data(), s.size(), so) == LinkErr::Ok);
        INV(r.b->post_recv(0, d.data(), d.size(), ro) == LinkErr::Ok);
        LIVE(r.run([&] { return so->terminal() && ro->terminal(); }, 4000));
        INV(so->status() == OpStatus::Done && ro->status() == OpStatus::Done && d == s);
        (seed % 2 ? r.b : r.a)->close(r.fab.now());
        LIVE(r.run([&] { return (seed % 2 ? r.a : r.b)->failed(); }, 3000));
        (seed % 2 ? r.a : r.b)->close(r.fab.now());
        LIVE(r.run([&] { return (seed % 2 ? r.a : r.b)->closed(); }, 6000));
        r.run_ticks(60);
        VerbsLink &l = *(seed % 2 ? r.a : r.b);
        INV(l.pools_quiescent());
        INV(l.stats().msgs_sent == l.stats().send_wcs);
    }
}

// The closing side (active close) with its final completion delayed: unchanged behaviour, nothing flushed.
static void test_active_close_with_delayed_final_completion()
{
    Rig r;
    r.audit_each_tick = false;
    r.qa->set_cqe_delay(25);
    r.a->close(r.fab.now());
    r.b->close(r.fab.now());
    LIVE(r.run([&] { return r.a->closed() && r.b->closed(); }, 6000));
    r.run_ticks(80);
    INV(r.a->stats().msgs_sent == r.a->stats().send_wcs && r.b->stats().msgs_sent == r.b->stats().send_wcs);
    INV(r.a->pools_quiescent() && r.b->pools_quiescent());
}

// Peer loss: nothing answers; the close of a failed link is bounded and the pools are not released while the device may own a slot.
static void test_peer_loss_close_is_bounded()
{
    Rig r;
    r.audit_each_tick = false;
    r.expect_clean_fabric = false;
    r.qa->kill_peer_silently();
    r.a->fail_external("peer loss test");
    r.a->close(r.fab.now());
    const auto start = r.fab.now();
    LIVE(r.run([&] { return r.a->closed(); }, 6000));
    INV(r.fab.now() - start <= r.ca.shutdown_timeout_ms + 5);
}

// BCCL-7R, the macOS close path without the macOS provider: the Mac runs the timed progress policy and its device may make a completion visible late. Two cases under that semantics:
// (1) every completion visible only after a delay, whichever side closes first, repeated: the queue pair of the closing side is not in error while its reply send is outstanding (a DETECTOR:
// it fails with the 7K fix reverted, 12 failed checks, and requires at least three rounds with a pending reply), and every send ends with exactly one completion and the pools released;
// (2) the reply completion visible only AFTER the shutdown deadline, when the queue pair is already in error: a CONTRACT test of the bounded path (it passes with the fix reverted, shown):
// the close ended on the bound, nothing crashes or double-counts, and the late completion is consumed without a second state change.
static void test_peer_first_close_with_every_completion_visible_late()
{
    int pending_rounds = 0;
    for (int round = 0; round < 12; ++round)
    {
        Rig r;
        r.audit_each_tick = false;
        r.qa->set_cqe_delay(5 + 7 * (round % 5));
        r.qb->set_cqe_delay(3 + 5 * (round % 4));
        auto &first = round % 2 == 0 ? r.a : r.b;
        auto &second = round % 2 == 0 ? r.b : r.a;
        auto &qsecond = round % 2 == 0 ? r.qb : r.qa;
        first->close(r.fab.now());
        LIVE(r.run([&] { return second->failed(); }, 6000));
        const bool pending = qsecond->outstanding_sends() > 0;        // the reply to the peer's Goodbye is still in flight (completion visible late)
        second->close(r.fab.now());
        if (pending)
        {
            ++pending_rounds;
            INV(!qsecond->in_error());                                // the 7K property: the queue pair is not put in error behind a posted send
        }
        LIVE(r.run([&] { return r.a->closed() && r.b->closed(); }, 8000));
        r.run_ticks(120);
        INV(r.a->stats().msgs_sent == r.a->stats().send_wcs && r.b->stats().msgs_sent == r.b->stats().send_wcs);
        INV(r.a->pools_quiescent() && r.b->pools_quiescent());
    }
    INV(pending_rounds >= 3);                                         // the property was actually exercised
}

static void test_reply_completion_visible_only_after_the_deadline()
{
    Rig r;
    peer_closes_first(r);
    r.a->close(r.fab.now());
    LIVE(r.run([&] { return r.a->closed(); }, 6000));          // ended on the bound
    INV(r.qa->in_error() && !r.a->pools_quiescent());          // pools kept: the device may still own the slot
    const auto sent = r.a->stats().msgs_sent;
    r.qa->hold_completions(false);                             // the completion (as a flush) becomes visible late
    r.run_ticks(60);
    INV(r.a->closed());                                        // no second transition
    INV(r.a->stats().msgs_sent == sent);                       // nothing was posted again
    INV(r.a->stats().send_wcs <= r.a->stats().msgs_sent);      // never more completions than sends
}

static const Test kTests[] = {
    {"reply_goodbye_is_drained_before_error", test_reply_goodbye_is_drained_before_error},
    {"missing_reply_completion_is_bounded", test_missing_reply_completion_is_bounded},
    {"close_with_nothing_outstanding_is_immediate", test_close_with_nothing_outstanding_is_immediate},
    {"repeated_peer_first_closes_account_exactly_once", test_repeated_peer_first_closes_account_exactly_once},
    {"active_close_with_delayed_final_completion", test_active_close_with_delayed_final_completion},
    {"peer_loss_close_is_bounded", test_peer_loss_close_is_bounded},
    {"peer_first_close_with_every_completion_visible_late", test_peer_first_close_with_every_completion_visible_late},
    {"reply_completion_visible_only_after_the_deadline", test_reply_completion_visible_only_after_the_deadline},
};

int main(int argc, char **argv)
{
    return run_tests(kTests, sizeof(kTests) / sizeof(kTests[0]), argc, argv);
}
