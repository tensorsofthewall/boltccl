#pragma once

// VerbsLink: the native-transport core for ONE UC queue pair between two ranks. It multiplexes independent logical byte streams
// (channels) over that QP and is independent of how the QP was obtained (real Verbs wrapper or test fabric).
//
// Streams. Every channel is a byte stream per direction with the exact-byte-count semantics of boltccl::Transport: the sizes of the
// sender's calls and of the receiver's calls are unrelated. The receiver publishes cumulative window (bytes of posted receive buffers);
// the sender never sends beyond it, so every segment lands directly in a user buffer: nothing is buffered on the link beyond the fixed
// registered slots, a slow consumer cannot hold a slot, and an unexpected byte cannot exist.
//
// Credits. The receiver owns recv_data_slots + recv_ctl_slots registered slots of the negotiated size. Data-class messages (Data, Window) are limited by
// cumulative data credits; control-class messages (Credit, Heartbeat, Abort, Goodbye) by cumulative control acknowledgements, with at
// most kMaxUnackedPureControl pure Credit/Heartbeat messages outstanding, so control traffic progresses when data credits are
// exhausted and a credit-return exchange cannot continue forever (a control message never triggers another control message).
//
// Ownership. A send slot returns to the free list only on a valid matching local completion (right work-request id and generation, exactly
// once; completion ORDER is not assumed, because the Mac side's order is only observed). Any other completion, a duplicate, a misassociated one,
// a missing one (timeout), makes the link fail and the slot stays
// quarantined: it is never reused, and the pools are never freed while the device may still own a slot.
//
// Failure. Any protocol or transport failure is terminal for the whole link (all channels). There is no replay, no retransmission and no
// fallback to another transport from here.
//
// Leased channels (link protocol version 2, hub links only). Channels start Free. A lease takes channels with lease_open() and gives
// them back with channel_close() and channel_release(). A channel returns to Free (and its five counters to zero) only when this side
// sent its close, the peer's close arrived, and the lease handle was released; the in-order queue pair guarantees nothing follows the
// peer's close on that channel. Closes travel in coalesced LeaseCtl messages (control class, at most one unacknowledged, never dropped).
// After a local close and until the peer's close arrives, Data for the channel is consumed (slot reposted, credit returned) and its
// bytes are dropped; Window for it is ignored. Data or Window for a Free channel, Data after the peer's close, and every other anomaly
// stay link-fatal, as does cancel() of an operation that had a wire effect and the rejection of a received frame header.
//
// Threading. All public methods are thread safe. progress() performs all completion polling and all posting; exactly one thread (or one
// LinkRunner) should drive it.

#include "link_wire.hpp"
#include "verbs_api.hpp"

#include <boltccl/types.hpp>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace boltccl::detail::verbs
{

enum class LinkErr : int
{
    Ok = 0,
    InvalidArgument,
    ResourceExhausted, // admission refused; never fails the link
    Closed,
    Cancelled,
    CancelledMidTransfer,
    ProtocolViolation,
    MessageLoss,
    CreditViolation,
    UnexpectedCompletion,   // duplicate, misassociated or out-of-order completion
    SendCompletionTimeout,  // a posted send never completed
    PeerTimeout,
    NoProgressTimeout,
    PeerAborted,
    PeerClosed,
    LocalFailure,
    LocalAbort,
    ShutdownTimeout,
};

const char *link_err_name(LinkErr e) noexcept;
boltccl::ErrorCode link_error_code(LinkErr e) noexcept;

enum class OpStatus : int
{
    Pending = 0,
    Done,
    Failed,
    Cancelled,
};

// Completion handle of one stream operation.
class StreamOp
{
public:
    OpStatus status() const noexcept { return static_cast<OpStatus>(status_.load(std::memory_order_acquire)); }
    bool terminal() const noexcept { return status() != OpStatus::Pending; }
    LinkErr err() const noexcept { return terminal() ? err_ : LinkErr::Ok; }
    const std::string &message() const noexcept { return message_; } // valid once terminal
    std::size_t bytes() const noexcept { return bytes_.load(std::memory_order_acquire); } // bytes transferred so far

private:
    friend class VerbsLink;
    void finish(OpStatus st, LinkErr e, std::string msg)
    {
        err_ = e;
        message_ = std::move(msg);
        status_.store(static_cast<int>(st), std::memory_order_release);
    }
    std::atomic<int> status_{0};
    std::atomic<std::size_t> bytes_{0};
    // BCCL-6B-3 stage stamps, only with LinkConfig::poll_counters (steady clock, ns; 0 = not stamped). Written under the link lock; read by the waiting caller after the terminal status.
    std::uint64_t t_post_ = 0, t_start_ = 0, t_done_ = 0;
    // BCCL-6C: a send operation, the first pass of the polling thread that saw it at the head of its queue, and the last window announcement of the peer taken when the first segment went out.
    std::uint64_t t_seen_ = 0, t_window_ = 0;
    LinkErr err_ = LinkErr::Ok;
    std::string message_;
    std::uint16_t channel_ = 0;
    bool is_send_ = false;
};
using StreamOpPtr = std::shared_ptr<StreamOp>;

struct LinkConfig
{
    std::uint16_t channels = 4;
    std::uint32_t recv_data_slots = 28; // data credits granted to the peer
    std::uint32_t recv_ctl_slots = 4;   // control/progress reserve (32 receive slots in total)
    std::uint32_t send_slots = 16;      // registered send slots; one is reserved for control
    std::uint32_t credit_return_threshold = 7; // explicit Credit once this many data-class messages are owed
    std::uint32_t max_pending_ops = 64;        // per channel and direction
    std::uint64_t heartbeat_interval_ms = 1000;
    std::uint64_t failure_threshold_ms = 5000;    // no message at all from the peer
    std::uint64_t no_progress_timeout_ms = 10000; // outstanding link data without any acknowledgement or completion
    std::uint64_t send_completion_timeout_ms = 5000; // a posted send without its local completion
    std::uint64_t shutdown_timeout_ms = 2000;
    // Local, never sent to the peer. Linux: timer slack of the thread that polls for completions, so that its short sleeps end on time
    // (default slack, 50 us, is longer than the 20 us sleep itself). 0 leaves the thread as created. Ignored elsewhere.
    std::uint32_t poll_timer_slack_ns = 0;
    // Local, never sent to the peer. A framed receive of this side announces the window for header and payload together (post_recv_framed)
    // instead of announcing the payload only after the header has arrived and was checked. The sender does not have to know. On by default;
    // BOLTCCL_VERBS_COMBINED_FRAMED_RECV=0 turns it off. The header check then runs on the link thread with the link lock held, and a
    // rejected header fails the whole link on an unleased link and closes the one channel on a leased link (see post_recv_framed).
    bool combined_framed_recv = true;
    // Local, never sent to the peer (K01 mitigation). A framed send (send_framed) whose header and payload together are at most this many bytes (capped at kMaxCoalescedFramedBytes and at one slot's payload)
    // is submitted as ONE link send instead of two, so that header and payload leave in one message and the receiver can never find a header-only message followed by a separate payload message of the same
    // frame. The wire format is unchanged (the receiver already accepts a joined segment; a receiver with the combined framed receive off cuts it at the header). 0 = off, the value of every setup that does
    // not say otherwise; the shipped 16 KiB profile sets 256 on the Linux rank only (native_config.cpp). BOLTCCL_VERBS_COALESCE_FRAMED_MAX chooses it explicitly.
    std::uint32_t coalesce_framed_max = 0;
    // Local, never sent to the peer. BCCL-6B instrumentation: count polls, empty polls, idle waits (and their measured length) and the sizes of posted operations in LinkStats. Off by default
    // (BOLTCCL_VERBS_POLL_COUNTERS=1 turns it on); off, none of the added counters is touched and no clock is read.
    bool poll_counters = false;
    // Local, never sent to the peer. What the thread that polls for completions does when a pass found nothing. Timed (default, unchanged):
    // sleep 20 us (200 us after 2000 idle passes in a row). Spin (DIAGNOSTIC, one CPU fully busy for as long as the link lives): poll again at once,
    // never sleep. Adaptive: poll again at once for at most spin_budget_us after the last activity, then fall back to the Timed behaviour; CPU use is
    // bounded by the budget per burst of traffic. BOLTCCL_VERBS_IDLE_POLICY (0, 1, 2) and BOLTCCL_VERBS_SPIN_US choose them.
    // Events (BCCL-6D, opt-in, non-hub links only): the thread sleeps until a completion event, a post by a caller or event_timeout_us, whichever is first; the CQ is armed, one more pass
    // follows the arm, and only then does the thread sleep, so a completion between the last poll and the arm is found by that pass. BOLTCCL_VERBS_IDLE_POLICY=3.
    enum class IdlePolicy : std::uint8_t { Timed = 0, Spin = 1, Adaptive = 2, Events = 3 };
    IdlePolicy idle_policy = IdlePolicy::Timed;
    std::uint32_t event_timeout_us = 1000; // the longest sleep of the Events policy (link timers and shutdown are noticed at least this often); BOLTCCL_VERBS_EVENT_TIMEOUT_US
    std::uint32_t spin_budget_us = 200;
    // Local, never sent to the peer. Linux, DIAGNOSTIC: the CPUs the polling thread is restricted to (its own thread only, not the process), for placement experiments on
    // machines with different core types. Empty (default) leaves the thread as created. BOLTCCL_VERBS_LINK_CPUS, a list such as 16-23 or 0-3,8. A refusal only costs speed.
    std::vector<int> poll_cpus;
    // Local. DIAGNOSTIC: when set (BOLTCCL_VERBS_LINK_REPORT=<prefix>), the link appends one JSON line with its mode and counters to <prefix>.<pid> as it is destroyed.
    // It reports which receive path and idle policy a link really ran, so a qualification run can tell a configuration that was requested from one that was used.
    std::string report_prefix;
    // Size of every registered slot, and so of the largest message: 4096, 16384, 65536 or 131072. Both sides must use the same value.
    std::uint32_t slot_bytes = static_cast<std::uint32_t>(kLinkSlotBytes);
    // 1 (default): the link of one communicator. 2: a hub link with leased channels (see above). Both sides must use the same value.
    std::uint32_t link_version = kLinkVersion;
};

constexpr std::uint32_t kMaxUnackedPureControl = 2;

// Parameters exchanged out of band by the bootstrap (not part of this layer's wire format). link_version is the VerbsLink protocol
// version, independent of the BoltCCL wire protocol and of the bootstrap record version.
struct LinkParams
{
    std::uint32_t link_version = kLinkVersion;
    std::uint16_t channels = 0;
    std::uint32_t slot_bytes = 0;
    std::uint32_t recv_data_slots = 0;
    std::uint32_t recv_ctl_slots = 0;
};
LinkParams local_link_params(const LinkConfig &c);

struct NegotiatedLink
{
    std::uint16_t channels = 0;
    std::uint32_t peer_data_credits = 0;
    std::uint32_t peer_ctl_slots = 0;
};
bool negotiate_link(const LinkParams &local, const LinkParams &remote, NegotiatedLink &out, std::string &why);

// Cumulative accounting, for tests and diagnostics. Data class (this side as sender): available = limit - (sent - peer_returned).
// This side as receiver: pending_return = processed - advertised.
struct CreditLedger
{
    std::uint32_t limit = 0;         // the peer's data slots
    std::uint32_t sent = 0;          // data-class messages this side sent
    std::uint32_t peer_returned = 0; // how many of them the peer reported processed and re-posted
    std::uint32_t processed = 0;     // data-class messages this side received, processed and re-posted
    std::uint32_t advertised = 0;    // how much of `processed` this side already reported to the peer
    std::uint32_t ctl_sent = 0, ctl_peer_acked = 0, ctl_processed = 0, ctl_advertised = 0;
    std::uint32_t available() const { return limit - (sent - peer_returned); }
    std::uint32_t unreturned() const { return sent - peer_returned; }
    std::uint32_t pending_return() const { return processed - advertised; }
    std::uint32_t ctl_unacked() const { return ctl_sent - ctl_peer_acked; }
};

// A channel-scoped happening on a leased link, delivered to the driving thread outside the link lock.
struct LinkEvent
{
    std::uint16_t channel = 0;
    LinkErr err = LinkErr::Ok; // PeerClosed (the peer closed the channel cleanly) or PeerAborted
    std::string message;
    // The channel's generation (ChannelInfo::epoch) when the event arose: the event belongs to the lease that held the channel then, not to one
    // that took the same channel after it was released.
    std::uint32_t epoch = 0;
};

enum class ChannelPhase : std::uint8_t
{
    Free = 0,
    Active,
    Dead, // retired for good (a lease whose set-up was never confirmed); never offered again
};

struct ChannelInfo
{
    ChannelPhase phase = ChannelPhase::Free;
    bool local_closed = false, peer_closed = false, released = false;
    std::uint32_t epoch = 0; // grows by one every time the channel returns to Free
    std::size_t send_queue = 0, recv_queue = 0;
    std::uint64_t sent_total = 0, received_total = 0, granted_total = 0, advertised_window = 0, peer_window = 0;
};

struct LinkStats
{
    std::uint64_t msgs_sent = 0, msgs_received = 0, data_segments_sent = 0, window_msgs_sent = 0, credit_msgs_sent = 0, heartbeats_sent = 0;
    std::uint64_t data_bytes_sent = 0, data_bytes_received = 0;
    std::uint64_t wire_bytes_sent = 0; // length of every SEND posted: header, payload and padding
    std::uint64_t credit_stalls = 0;
    std::uint32_t free_send_slots = 0, quarantined_send_slots = 0, posted_recv_slots = 0;
    // Completion accounting and backpressure evidence: successful and flushed completions, and high-water marks.
    std::uint64_t send_wcs = 0, recv_wcs = 0, flushed_wcs = 0;
    std::uint32_t max_posted_sends = 0, max_posted_recvs = 0, max_data_in_flight = 0;
    // Leased links: LeaseCtl messages sent and received, Data segments and bytes consumed and dropped on a locally closed channel.
    std::uint64_t lease_ctl_sent = 0, lease_ctl_received = 0, discarded_segments = 0, discarded_bytes = 0;
    // Data segments sent per channel, for fairness checks (leased links; empty otherwise).
    std::vector<std::uint64_t> segments_per_channel;
    // BCCL-6B, only with LinkConfig::poll_counters: progress() calls and those that found nothing; idle waits taken, how many ended early on local work, and their measured total length;
    // posted operation sizes in power-of-two buckets (bucket b counts sizes in [2^b, 2^(b+1)), bucket 0 also counts zero and one byte; the last bucket takes everything larger).
    std::uint64_t polls = 0, empty_polls = 0, idle_waits = 0, idle_wakeups_by_work = 0, idle_wait_ns = 0;
    // Idle waits split by the duration the caller asked for: bucket 0 requests of at most 20 us, bucket 1 up to 200 us, bucket 2 longer. Per bucket: waits, waits ended early on local work, measured
    // total length, and waits that overran the request by more than kIdleOverrunMarginNs (the default timer slack, 50 us).
    // BCCL-6B-3: frame headers rejected on a leased channel (the channel closed, the link kept).
    std::uint64_t head_rejections_leased = 0;
    // BCCL-6B-3, only with poll_counters and a Spin or Adaptive idle policy: bursts of consecutive idle passes that were polled at once instead of slept, those passes, and their measured length.
    std::uint64_t spin_episodes = 0, spin_passes = 0, spin_ns = 0;
    // BCCL-6B-3: framed receives posted (the combined path: header and payload announced together). Always counted; zero on a link that runs the plain receive.
    std::uint64_t framed_recvs_posted = 0;
    // BCCL-6B-3 stage stamps, only with poll_counters; every duration is on this host's clock. Per operation: send_handoff = posted to the first segment's emission starting; send_wire = that
    // to the terminal status (the copy into the send slot and the local completions); recv_wait = posted to the first byte arriving (it includes waiting for the peer); recv_deliver = first byte
    // to the terminal status (copies, header check, and for several segments the spacing between them). tx_copy, rx_copy and head_check are parts of send_wire and recv_deliver, counted
    // again here. post_lock_wait = callers waiting for the link lock in post_*. A caller that blocks: tail = terminal status to the notification (link-thread work still under the lock),
    // wake = notification to the caller running again; ready_waits = waits that found the operation finished. progress_*: the polling thread's passes (lock wait, passes with and without work).
    std::uint64_t post_calls = 0, post_lock_wait_ns = 0;
    std::uint64_t send_ops = 0, send_handoff_ns = 0, send_wire_ns = 0, recv_ops = 0, recv_wait_ns = 0, recv_deliver_ns = 0;
    std::uint64_t tx_copies = 0, tx_copy_ns = 0, rx_copies = 0, rx_copy_ns = 0, head_checks = 0, head_check_ns = 0;
    std::uint64_t wakes = 0, wake_tail_ns = 0, wake_ns = 0, ready_waits = 0;
    // BCCL-6C: send_handoff split. pickup = post to the first pass that saw the operation at the head of its queue; gate_peer = from then until the peer's window announcement arrived
    // (operations the window held back, counted in gated_ops); gate_local = the rest up to the first segment. window_grant = a receive posted to the Window message emitted for it.
    std::uint64_t send_pickup_ns = 0, send_gate_peer_ns = 0, send_gate_local_ns = 0, send_gated_ops = 0, window_grants = 0, window_grant_ns = 0;
    // Completion detection, an upper bound: for each pass that reaped a completion after a pass that reaped none, detect_gap_ns adds the time from the start of that earlier pass (the completion
    // arrived after its poll) to the start of this one; the part of it that follows an idle wait that ended by its timer, not by a post, is detect_timer_gap_ns (detect_timer_passes of the passes).
    std::uint64_t detect_passes = 0, detect_gap_ns = 0, detect_timer_passes = 0, detect_timer_gap_ns = 0;
    // BCCL-6D: the same bound split by what the pass reaped (a pass can count in both), and local send completion: emit to the send completion reaped, per kind of message. A send completion is
    // only the local buffer being free again (verbs_api.hpp), never delivery; delivery cannot be timed here, the two hosts' clocks are not aligned.
    std::uint64_t detect_send_passes = 0, detect_send_gap_ns = 0, detect_recv_passes = 0, detect_recv_gap_ns = 0;
    std::uint64_t window_send_dones = 0, window_send_done_ns = 0, data_send_dones = 0, data_send_done_ns = 0, ctl_send_dones = 0, ctl_send_done_ns = 0;
    // The Events policy (counted with the poll counters): arms, sleeps, and how each ended (a completion event, a post, the timeout); a timeout after which the next pass reaped completions is
    // a completion that did not wake the thread (a missed event, or an event kind the provider does not generate); events consumed, spurious ones among them; errors of the event calls.
    std::uint64_t event_arms = 0, event_waits = 0, event_wakeups_cq = 0, event_wakeups_kick = 0, event_timeouts = 0, event_timeouts_with_work = 0, event_spurious = 0, events_taken = 0, event_errors = 0;
    std::uint64_t event_wait_ns = 0;
    // What the pass after a wait reaped, by how the wait ended and by kind: a send completion that wakes the thread only after a timeout is a send completion that generates no event.
    std::uint64_t event_cq_send_work = 0, event_cq_recv_work = 0, event_timeout_send_work = 0, event_timeout_recv_work = 0;
    std::uint64_t busy_passes = 0, busy_pass_ns = 0, empty_pass_ns = 0, progress_lock_wait_ns = 0;
    static constexpr std::size_t kIdleBuckets = 3;
    static constexpr std::uint64_t kIdleOverrunMarginNs = 50000;
    std::uint64_t idle_req_waits[kIdleBuckets] = {}, idle_req_early[kIdleBuckets] = {}, idle_req_ns[kIdleBuckets] = {}, idle_req_overruns[kIdleBuckets] = {};
    static constexpr std::size_t kSizeBuckets = 28;
    std::uint64_t send_size_hist[kSizeBuckets] = {}, recv_size_hist[kSizeBuckets] = {};
};

class VerbsLink
{
public:
    // Registers the pools (16 KiB aligned, length a multiple of 16 KiB) and posts every receive. Throws boltccl::Error
    // (ResourceExhausted / InvalidArgument) when that is impossible; nothing stays registered then.
    VerbsLink(QueuePair &qp, MemoryRegistry &registry, const LinkConfig &cfg, const NegotiatedLink &neg);
    ~VerbsLink();
    VerbsLink(const VerbsLink &) = delete;
    VerbsLink &operator=(const VerbsLink &) = delete;

    // Submission never blocks. The buffer must stay valid until the operation is terminal. A rejection (bounded queue, bad channel,
    // closed link) is returned and does not fail the link. Zero-byte operations complete in order without wire traffic.
    LinkErr post_send(std::uint16_t channel, const void *data, std::size_t bytes, StreamOpPtr &out);
    LinkErr post_recv(std::uint16_t channel, void *data, std::size_t bytes, StreamOpPtr &out);
    // One operation that receives `head_bytes` (> 0) into `head` and then `bytes` into `data`, with the window for both announced at
    // once. `check(head)` runs exactly once, when the header is complete and before any byte is written to `data`, on the thread that
    // drives progress() and with the link's lock held: it must not call into the link. If it throws, nothing is written to `data` and
    // on an unleased link the whole link fails (LocalAbort): window that was announced cannot be taken back, so the stream cannot be kept in step.
    // On a leased link only this channel is closed (Abort, LocalAbort) and the rest of the announced window is consumed by the discard rule;
    // every other channel continues.
    using HeadCheck = std::function<void(const void *head)>;
    LinkErr post_recv_framed(std::uint16_t channel, void *head, std::size_t head_bytes, void *data, std::size_t bytes, HeadCheck check,
                             StreamOpPtr &out);
    bool combined_framed_recv() const; // LinkConfig::combined_framed_recv
    // The largest header+payload (bytes) that send_framed joins into one send on this link: LinkConfig::coalesce_framed_max capped at kMaxCoalescedFramedBytes and at one slot's payload; 0 = off.
    static constexpr std::size_t kMaxCoalescedFramedBytes = 256;
    std::size_t coalesce_framed_limit() const;
    // Cancels an operation that has had no wire effect. Cancelling one that has fails the link (CancelledMidTransfer).
    bool cancel(const StreamOpPtr &op);
    // Blocks (condition variable) until the operation is terminal or `timeout_ms` elapsed. Requires something to drive progress().
    bool wait(const StreamOpPtr &op, std::uint64_t timeout_ms);

    // Drive the state machine at logical/real time `now_ms` (monotonic). Returns true if anything happened.
    bool progress(std::uint64_t now_ms);
    // For the driving thread when progress() found nothing: sleeps up to `microseconds`, less if work is submitted meanwhile.
    void idle_wait(std::uint64_t microseconds);

    // ----- leased channels (link version 2 only; every call below returns InvalidArgument/false/no-op on a version 1 link) -----
    bool leased() const;
    std::uint16_t channel_count() const;
    // Free -> Active for both channels (a lease is two). ResourceExhausted if either is not Free (or Dead), InvalidArgument for a bad
    // number, Closed if the link is not Active. Never fails the link.
    LinkErr lease_open(std::uint16_t first, std::uint16_t second);
    // True when both channels are Free (not Active, not Dead).
    bool channels_free(std::uint16_t first, std::uint16_t second) const;
    // Blocks until both channels are Free or `timeout_ms` elapsed or the link is no longer Active.
    bool wait_channels_free(std::uint16_t first, std::uint16_t second, std::uint64_t timeout_ms);
    // Closes this side of an Active channel. abort = true: pending operations fail now (LocalAbort), the peer is told with an Abort entry.
    // abort = false: pending operations get up to shutdown_timeout_ms to finish, then the peer is told with a Goodbye entry. Idempotent.
    void channel_close(std::uint16_t channel, bool abort, LinkErr code, const std::string &reason);
    // The lease handle is gone: after the close was sent and the peer's arrived the channel returns to Free (Dead if `quarantine`).
    // Closes first (as an abort) if channel_close() was never called.
    void channel_release(std::uint16_t channel, bool quarantine = false);
    ChannelInfo channel_info(std::uint16_t channel) const;
    // Moves queued LinkEvents to `out`; false if there were none. Cheap when nothing is pending.
    bool take_events(std::vector<LinkEvent> &out);

    // Fail the link from outside (Transport::abort, communicator abort). Idempotent, any thread, never blocks on the peer.
    void fail_external(const std::string &reason);
    // Orderly shutdown, bounded by shutdown_timeout_ms.
    void close(std::uint64_t now_ms);
    bool closed() const;
    bool failed() const;
    LinkErr failure() const;
    std::string failure_message() const;

    CreditLedger ledger() const;
    LinkStats stats() const;
    bool poll_counters() const; // LinkConfig::poll_counters
    std::uint32_t poll_timer_slack_ns() const; // LinkConfig::poll_timer_slack_ns, for the thread that drives progress()
    const std::vector<int> &poll_cpus() const; // LinkConfig::poll_cpus
    LinkConfig::IdlePolicy idle_policy() const; // LinkConfig::idle_policy, for the thread that drives progress()
    std::uint32_t spin_budget_us() const; // LinkConfig::spin_budget_us
    // The Events policy, for the thread that drives progress(): events_available() is true when the policy is Events and the queue pair has events; events_arm() arms the completion queue
    // (once, until an event was taken); events_armed() says whether an arm is outstanding; events_wait() sleeps until a completion event, a kick or the timeout, takes the events and returns.
    bool events_available() const;
    void wake_poller(); // ends a sleep of the Events policy at once (shutdown); a no-op for the other policies
    bool events_armed() const;
    bool events_arm();
    void events_wait(std::uint64_t timeout_us);
    std::uint32_t event_timeout_us() const;
    void note_spin(std::uint64_t passes, std::uint64_t ns); // one finished burst of spun idle passes (counts only with poll_counters)
    // True when no slot can still be owned by the device (every send/recv work request has been completed or flushed).
    bool pools_quiescent() const;
    std::uint32_t quarantined_send_slots() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace boltccl::detail::verbs
