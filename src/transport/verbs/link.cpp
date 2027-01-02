#include "link.hpp"

#include <boltccl/error.hpp>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <unistd.h>

namespace boltccl::detail::verbs
{
namespace
{
// BCCL-6B-3 stage stamps: a clock read, taken only where LinkConfig::poll_counters is on.
inline std::uint64_t tick()
{
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}
// BOLTCCL_VERBS_LINK_REPORT: one JSON line per event ("open" when the link is created, "first_framed_recv" at the first combined receive, "close" as it is destroyed) appended to <prefix>.<pid>.
// An event that never comes (a process killed before it destroyed its link) is absent, which a checker must treat as missing evidence. Never throws.
struct CloseOutcome
{
    const char *state = "";
    const char *failure = "";
    bool goodbye_sent = false, peer_goodbye = false, quiescent = false, pools_released = false;
    int dereg_error = 0; // 0: both registrations were removed (or there were none); otherwise the first error number: the pools stay allocated
    bool qp_err_attempted = false; // the ERROR transition was issued at least once before the queue pair is released
    int qp_err_rc = 0;             // 0: the last attempt succeeded (or none was due); otherwise the provider's error number (the destructor warns once)
    std::uint32_t posted_sends_at_destroy = 0, posted_recvs_at_destroy = 0;
};
// The granted capacities of a link, written once with the "open" event: what the queue pair really granted and what the configured slots need of it, in the units the driver uses (messages for the
// work queues, 4096-byte frames for the receive ring). Diagnostic evidence for the 16 KiB admission, nothing is decided from it.
struct OpenCaps
{
    std::uint32_t slot_bytes = 0, send_slots = 0, recv_data = 0, recv_ctl = 0, frames_per_msg = 0;
    std::uint32_t qp_max_send_wr = 0, qp_max_recv_wr = 0, qp_max_msg_bytes = 0, rx_ring = 0;   // the granted values in messages, as the link counts them
    std::uint32_t depth_unit_frames = 0, req_send = 0, req_recv = 0, granted_send = 0, granted_recv = 0, need_send = 0, need_recv = 0;   // the raw depths in the provider's unit: requested, granted, and what this link needs
    std::uint64_t ring_required = 0;
};
void report_event(const LinkConfig &cfg, const char *event, bool leased, const LinkStats *v, const CloseOutcome *o = nullptr, const OpenCaps *oc = nullptr) noexcept
{
    try
    {
        char buf[1280];
        int n = std::snprintf(buf, sizeof buf, "{\"event\":\"%s\",\"leased\":%d,\"combined_framed_recv\":%d,\"coalesce_framed_max\":%u,\"idle_policy\":%d,\"spin_us\":%u,\"poll_counters\":%d,\"poll_cpus\":%zu", event,
                              leased ? 1 : 0, cfg.combined_framed_recv ? 1 : 0, cfg.coalesce_framed_max, static_cast<int>(cfg.idle_policy), cfg.spin_budget_us, cfg.poll_counters ? 1 : 0, cfg.poll_cpus.size());
        if (v != nullptr && n > 0 && static_cast<std::size_t>(n) < sizeof buf)
            n += std::snprintf(buf + n, sizeof buf - static_cast<std::size_t>(n),
                               ",\"framed_recvs_posted\":%llu,\"head_rejections_leased\":%llu,\"msgs_received\":%llu,\"data_segments_sent\":%llu,\"data_bytes_sent\":%llu,\"data_bytes_received\":%llu",
                               static_cast<unsigned long long>(v->framed_recvs_posted), static_cast<unsigned long long>(v->head_rejections_leased), static_cast<unsigned long long>(v->msgs_received),
                               static_cast<unsigned long long>(v->data_segments_sent), static_cast<unsigned long long>(v->data_bytes_sent), static_cast<unsigned long long>(v->data_bytes_received));
        // The close outcome (BCCL-7A): how the link ended, from this side. "state" is the link state when the destructor began (closed = the orderly close finished, whether by the
        // Goodbye exchange or by the shutdown deadline: "failure" says which; active or closing = it was destroyed without finishing one); the Goodbye flags are what this side sent and received.
        if (o != nullptr && n > 0 && static_cast<std::size_t>(n) < sizeof buf)
            n += std::snprintf(buf + n, sizeof buf - static_cast<std::size_t>(n),
                               ",\"state\":\"%s\",\"goodbye_sent\":%d,\"peer_goodbye\":%d,\"failure\":\"%s\",\"posted_sends_at_destroy\":%u,\"posted_recvs_at_destroy\":%u,\"quiescent\":%d,\"pools_released\":%d,\"dereg_error\":%d,\"qp_err_attempted\":%d,\"qp_err_rc\":%d",
                               o->state, o->goodbye_sent ? 1 : 0, o->peer_goodbye ? 1 : 0, o->failure, o->posted_sends_at_destroy, o->posted_recvs_at_destroy, o->quiescent ? 1 : 0, o->pools_released ? 1 : 0, o->dereg_error, o->qp_err_attempted ? 1 : 0, o->qp_err_rc);
        if (oc != nullptr && n > 0 && static_cast<std::size_t>(n) < sizeof buf)   // rx_ring: a number, 4294967295 = not applicable (no Linux receive ring), 4294967294 = unknown (not published)
            n += std::snprintf(buf + n, sizeof buf - static_cast<std::size_t>(n),
                               ",\"slot_bytes\":%u,\"frames_per_msg\":%u,\"send_slots\":%u,\"recv_data_slots\":%u,\"recv_ctl_slots\":%u,\"qp_max_send_wr\":%u,\"qp_max_recv_wr\":%u,\"qp_max_msg_bytes\":%u,\"rx_ring\":%u,\"ring_required\":%llu,\"depth_unit_frames\":%u,\"req_send_depth\":%u,\"req_recv_depth\":%u,\"granted_send_depth\":%u,\"granted_recv_depth\":%u,\"need_send_depth\":%u,\"need_recv_depth\":%u",
                               oc->slot_bytes, oc->frames_per_msg, oc->send_slots, oc->recv_data, oc->recv_ctl, oc->qp_max_send_wr, oc->qp_max_recv_wr, oc->qp_max_msg_bytes, oc->rx_ring,
                               static_cast<unsigned long long>(oc->ring_required), oc->depth_unit_frames, oc->req_send, oc->req_recv, oc->granted_send, oc->granted_recv, oc->need_send, oc->need_recv);
        if (n > 0 && static_cast<std::size_t>(n) + 3 < sizeof buf) std::snprintf(buf + n, sizeof buf - static_cast<std::size_t>(n), "}\n");
        const std::string path = cfg.report_prefix + "." + std::to_string(static_cast<long>(::getpid()));
        if (std::FILE *f = std::fopen(path.c_str(), "a"))
        {
            std::fputs(buf, f);
            std::fclose(f);
        }
    }
    catch (...)
    {
    }
}
} // namespace


const char *link_err_name(LinkErr e) noexcept
{
    switch (e)
    {
    case LinkErr::Ok: return "ok";
    case LinkErr::InvalidArgument: return "invalid_argument";
    case LinkErr::ResourceExhausted: return "resource_exhausted";
    case LinkErr::Closed: return "closed";
    case LinkErr::Cancelled: return "cancelled";
    case LinkErr::CancelledMidTransfer: return "cancelled_mid_transfer";
    case LinkErr::ProtocolViolation: return "protocol_violation";
    case LinkErr::MessageLoss: return "message_loss";
    case LinkErr::CreditViolation: return "credit_violation";
    case LinkErr::UnexpectedCompletion: return "unexpected_completion";
    case LinkErr::SendCompletionTimeout: return "send_completion_timeout";
    case LinkErr::PeerTimeout: return "peer_timeout";
    case LinkErr::NoProgressTimeout: return "no_progress_timeout";
    case LinkErr::PeerAborted: return "peer_aborted";
    case LinkErr::PeerClosed: return "peer_closed";
    case LinkErr::LocalFailure: return "local_failure";
    case LinkErr::LocalAbort: return "local_abort";
    case LinkErr::ShutdownTimeout: return "shutdown_timeout";
    }
    return "?";
}

boltccl::ErrorCode link_error_code(LinkErr e) noexcept
{
    switch (e)
    {
    case LinkErr::Ok: return boltccl::ErrorCode::Success;
    case LinkErr::InvalidArgument: return boltccl::ErrorCode::InvalidArgument;
    case LinkErr::ResourceExhausted: return boltccl::ErrorCode::ResourceExhausted;
    case LinkErr::ProtocolViolation:
    case LinkErr::CreditViolation: return boltccl::ErrorCode::ProtocolMismatch;
    case LinkErr::MessageLoss:
    case LinkErr::UnexpectedCompletion:
    case LinkErr::SendCompletionTimeout:
    case LinkErr::LocalFailure: return boltccl::ErrorCode::TransportError;
    case LinkErr::PeerTimeout:
    case LinkErr::NoProgressTimeout:
    case LinkErr::ShutdownTimeout: return boltccl::ErrorCode::Timeout;
    case LinkErr::PeerClosed: return boltccl::ErrorCode::PeerFailure;
    case LinkErr::Closed:
    case LinkErr::Cancelled:
    case LinkErr::CancelledMidTransfer:
    case LinkErr::PeerAborted:
    case LinkErr::LocalAbort: return boltccl::ErrorCode::Aborted;
    }
    return boltccl::ErrorCode::InternalError;
}

LinkParams local_link_params(const LinkConfig &c)
{
    LinkParams p;
    p.link_version = c.link_version;
    p.channels = c.channels;
    p.slot_bytes = c.slot_bytes;
    p.recv_data_slots = c.recv_data_slots;
    p.recv_ctl_slots = c.recv_ctl_slots;
    return p;
}

bool negotiate_link(const LinkParams &local, const LinkParams &remote, NegotiatedLink &out, std::string &why)
{
    if (remote.link_version != local.link_version)
    {
        why = "link protocol version mismatch";
        return false;
    }
    if (!link_slot_bytes_allowed(local.slot_bytes) || remote.slot_bytes != local.slot_bytes)
    {
        why = "slot sizes differ or are not allowed: " + std::to_string(local.slot_bytes) + " and " + std::to_string(remote.slot_bytes);
        return false;
    }
    if (remote.recv_data_slots == 0 || remote.recv_ctl_slots < 2 * kMaxUnackedPureControl || remote.channels == 0)
    {
        why = "peer receive resources unusable";
        return false;
    }
    out.channels = std::min(local.channels, remote.channels);
    out.peer_data_credits = remote.recv_data_slots;
    out.peer_ctl_slots = remote.recv_ctl_slots;
    return true;
}

namespace
{
constexpr std::size_t kPoolAlign = 16384; // Apple page size; also satisfies Linux

struct AlignedBuf
{
    void *p = nullptr;
    std::size_t size = 0;
    explicit AlignedBuf(std::size_t n)
    {
        size = (n + kPoolAlign - 1) / kPoolAlign * kPoolAlign;
        p = std::aligned_alloc(kPoolAlign, size);
        if (p != nullptr) std::memset(p, 0, size);
    }
    ~AlignedBuf() { std::free(p); }
    AlignedBuf(const AlignedBuf &) = delete;
    AlignedBuf &operator=(const AlignedBuf &) = delete;
    std::uint8_t *bytes() const { return static_cast<std::uint8_t *>(p); }
};

enum class SlotState : std::uint8_t
{
    Free,
    Posted,
};

constexpr std::uint64_t kKindSend = 1, kKindRecv = 2;
std::uint64_t make_wr(std::uint64_t kind, std::uint32_t gen, std::uint32_t slot)
{
    return (kind << 56) | (std::uint64_t(gen & 0xffffffu) << 32) | slot;
}
bool dec_i32(std::uint32_t later, std::uint32_t earlier) { return static_cast<std::int32_t>(later - earlier) >= 0; }
} // namespace

struct VerbsLink::Impl
{
    struct SendCtx
    {
        StreamOpPtr op;
        std::size_t len = 0;
        std::uint32_t pending_cqes = 0;
        bool all_emitted = false;
    };
    struct SendSlot
    {
        SlotState state = SlotState::Free;
        std::uint32_t gen = 0;
        std::uint64_t posted_at = 0;
        std::uint64_t t_emit_ns = 0; // stamps: when the work request was posted, in ns, and what it carried (0 control, 1 data, 2 window)
        std::uint8_t kind = 0;
        std::shared_ptr<SendCtx> ctx;
    };
    struct RecvSlot
    {
        SlotState state = SlotState::Free;
        std::uint32_t gen = 0;
    };
    struct SendOp
    {
        StreamOpPtr op;
        const std::uint8_t *ptr = nullptr;
        std::size_t len = 0, off = 0;
        std::shared_ptr<SendCtx> ctx;
    };
    struct RecvOp
    {
        StreamOpPtr op;
        std::uint8_t *ptr = nullptr;
        std::size_t len = 0, filled = 0; // len and filled count the header too
        // Framed receive only: the first head_len bytes go to `head`, the rest to `ptr`.
        std::uint8_t *head = nullptr;
        std::size_t head_len = 0;
        HeadCheck check;
    };
    struct Channel
    {
        std::deque<SendOp> sendq;
        std::deque<RecvOp> recvq;
        std::uint64_t sent_total = 0;      // stream bytes emitted
        std::uint64_t peer_window = 0;     // cumulative bytes the peer made room for
        std::uint64_t received_total = 0;  // stream bytes landed
        std::uint64_t granted_total = 0;   // cumulative bytes of posted receive buffers
        std::uint64_t grant_since_ns = 0, window_rx_ns = 0; // stamps: first receive posted since the last announcement; the peer's last announcement arrived
        std::uint64_t advertised_window = 0;
        std::uint64_t segments_sent = 0;
        // Leased links only (a version 1 link keeps every channel Active forever).
        ChannelPhase phase = ChannelPhase::Active;
        bool local_closed = false;  // this side closed or aborted: no new operations, nothing more is sent on the channel
        bool peer_closed = false;   // the peer's close arrived: nothing more arrives on the channel
        bool released = false;      // the lease handle is gone
        bool bye_sent = false;      // this side's close entry was emitted
        bool drain_close = false;   // clean close requested; waiting for the operations to finish
        bool quarantine = false;    // becomes Dead, not Free, when it retires
        std::uint64_t drain_deadline = 0;
        std::uint32_t epoch = 0;
    };
    enum class State
    {
        Active,
        Closing,
        Closed,
        Failed,
    };

    Impl(QueuePair &q, MemoryRegistry &r, const LinkConfig &c, const NegotiatedLink &n) : qp(q), reg(r), cfg(c), neg(n)
    {
        if (cfg.idle_policy == LinkConfig::IdlePolicy::Events && qp.event_fd() >= 0 && ::pipe(wake_fd) == 0)
            for (const int fd : wake_fd)
            {
                ::fcntl(fd, F_SETFL, ::fcntl(fd, F_GETFL, 0) | O_NONBLOCK);
                ::fcntl(fd, F_SETFD, FD_CLOEXEC);
            }
        else
            wake_fd[0] = wake_fd[1] = -1;
    }
    ~Impl()
    {
        for (const int fd : wake_fd)
            if (fd >= 0) ::close(fd);
    }
    // The Events policy: the pipe a post writes to when the thread is about to sleep (no eventfd on macOS), and the two flags. ev_sleeping is announced BEFORE the thread checks for work, the
    // poster reads it AFTER it counted the work, both under the link mutex and with sequentially consistent atomics, so one of the two always sees the other.
    int wake_fd[2] = {-1, -1};
    std::atomic<bool> ev_broken{false};
    std::atomic<bool> ev_sleeping{false};
    bool ev_armed = false;
    void wake_poller()
    {
        if (wake_fd[1] < 0) return;
        const char b = 1;
        (void)!::write(wake_fd[1], &b, 1); // a full pipe already holds a wake-up
    }

    QueuePair &qp;
    MemoryRegistry &reg;
    LinkConfig cfg;
    NegotiatedLink neg;
    mutable std::mutex mutex;
    std::condition_variable cv, work_cv;
    bool notify = false;
    std::uint64_t work = 0, work_seen = 0; // submissions not yet noticed by the driving thread

    std::uint64_t last_notify_ns = 0; // stamps: when the polling thread last notified waiting callers
    std::uint64_t prev_pass_start_ns = 0; // stamps (BCCL-6C): start of the previous pass, and whether it reaped a completion; whether the last idle wait ended by its timer
    bool prev_pass_reaped = true, idle_by_timer = false;
    bool ev_after_timeout = false, ev_after_event = false; // Events policy stamps: the last sleep ended by its timeout / by an event, judged by the next pass
    std::uint64_t post_stamp(std::uint64_t entered) // stamps: the caller got the lock; returns the time to put on its operation
    {
        if (!cfg.poll_counters) return 0;
        const std::uint64_t now_ns = tick();
        ++st.post_calls;
        st.post_lock_wait_ns += now_ns - entered;
        return now_ns;
    }
    void kick()
    {
        ++work;
        work_cv.notify_one();
        if (ev_sleeping.load(std::memory_order_seq_cst)) wake_poller();
    }

    State state = State::Active;
    LinkErr failure = LinkErr::Ok;
    std::string failure_msg;

    std::unique_ptr<AlignedBuf> send_pool, recv_pool;
    bool regs_done = false;
    std::vector<SendSlot> sslots;
    std::vector<RecvSlot> rslots;
    std::vector<std::uint32_t> free_send;
    std::uint32_t posted_send_count = 0, posted_recv_count = 0; // work requests the device may still own
    std::vector<Channel> channels;
    std::size_t rr = 0;

    // cumulative accounting
    std::uint32_t tx_seq = 0, rx_seq = 0;
    std::uint32_t data_sent = 0, data_peer_ret = 0, data_processed = 0, data_adv = 0;
    std::uint32_t ctl_sent = 0, ctl_peer_ack = 0, ctl_processed = 0, ctl_adv = 0;
    std::uint64_t now = 0, last_tx = 0, last_rx = 0, last_progress = 0, close_deadline = 0;
    bool close_after_drain = false; // close() of a FAILED link with sends still posted: finish when they are consumed or at close_deadline (BCCL-7K)
    bool timers_started = false, goodbye_sent = false, peer_goodbye = false, abort_sent = false, abort_held = false;
    LinkStats st;

    // ----- leased channels ---------------------------------------------------------------------------------------------------
    bool leased_mode() const { return cfg.link_version >= kLinkVersionLeased; }
    std::uint8_t wire_version() const { return static_cast<std::uint8_t>(cfg.link_version); }
    std::vector<LeaseCtlEntry> lease_out;      // close entries not yet emitted, in order
    bool lease_ctl_inflight = false;           // a LeaseCtl was sent and is not yet acknowledged
    std::uint32_t lease_ctl_seq = 0;           // ctl_sent right after that LeaseCtl
    bool lease_ack_owed = false;               // a LeaseCtl arrived: return the acknowledgement without waiting for a heartbeat
    std::vector<LinkEvent> events;
    std::atomic<bool> events_pending{false};
    static bool channel_usable(const Channel &c) { return c.phase == ChannelPhase::Active && !c.local_closed && !c.peer_closed && !c.drain_close; }
    void push_event(std::uint16_t channel, LinkErr e, const std::string &m)
    {
        events.push_back(LinkEvent{channel, e, m, channel < channels.size() ? channels[channel].epoch : 0u});
        events_pending.store(true, std::memory_order_release);
    }
    void fail_channel_ops(Channel &ch, LinkErr e, const std::string &msg)
    {
        for (SendOp &s : ch.sendq) finish_op(s.op, OpStatus::Failed, e, msg);
        for (RecvOp &r : ch.recvq) finish_op(r.op, OpStatus::Failed, e, msg);
        ch.sendq.clear();
        ch.recvq.clear();
    }
    void queue_close_entry(std::uint16_t c, LeaseCtlKind kind, LinkErr code)
    {
        LeaseCtlEntry e;
        e.channel = c;
        e.kind = kind;
        e.code = static_cast<std::uint8_t>(code);
        lease_out.push_back(e);
        kick();
    }
    void maybe_retire(std::uint16_t c)
    {
        Channel &ch = channels[c];
        if (ch.phase != ChannelPhase::Active || !ch.local_closed || !ch.peer_closed || !ch.released || !ch.bye_sent) return;
        const std::uint32_t next_epoch = ch.epoch + 1;
        const bool dead = ch.quarantine;
        ch = Channel{};
        ch.epoch = next_epoch;
        ch.phase = dead ? ChannelPhase::Dead : ChannelPhase::Free;
        notify = true;
    }
    // This side stops using the channel: pending operations fail now, the peer hears of it in the next LeaseCtl.
    void close_local(std::uint16_t c, LeaseCtlKind kind, LinkErr code, LinkErr op_err, const std::string &msg)
    {
        Channel &ch = channels[c];
        if (ch.local_closed) return;
        ch.local_closed = true;
        ch.drain_close = false;
        fail_channel_ops(ch, op_err, msg);
        queue_close_entry(c, kind, code);
        notify = true;
    }
    // Clean closes wait for their operations (bounded); everything else is immediate.
    void lease_housekeeping()
    {
        for (std::size_t i = 0; i < channels.size(); ++i)
        {
            Channel &ch = channels[i];
            if (!ch.drain_close || ch.local_closed) continue;
            if (ch.sendq.empty() && ch.recvq.empty())
                close_local(static_cast<std::uint16_t>(i), LeaseCtlKind::Goodbye, LinkErr::Ok, LinkErr::Closed, "channel closed");
            else if (now >= ch.drain_deadline)
                close_local(static_cast<std::uint16_t>(i), LeaseCtlKind::Goodbye, LinkErr::Ok, LinkErr::ShutdownTimeout,
                            "channel closed with operations outstanding");
        }
    }
    void handle_lease_ctl(const std::uint8_t *payload, std::uint32_t len);

    std::uint8_t *sbuf(std::uint32_t i) { return send_pool->bytes() + std::size_t(i) * cfg.slot_bytes; }
    std::uint8_t *rbuf(std::uint32_t i) { return recv_pool->bytes() + std::size_t(i) * cfg.slot_bytes; }
    std::uint32_t recv_total() const { return cfg.recv_data_slots + cfg.recv_ctl_slots; }

    bool can_data() const { return (data_sent - data_peer_ret) < neg.peer_data_credits && free_send.size() > 1; }
    bool can_pure_ctl() const { return (ctl_sent - ctl_peer_ack) < kMaxUnackedPureControl && !free_send.empty(); }
    bool can_final_ctl() const { return (ctl_sent - ctl_peer_ack) < neg.peer_ctl_slots && !free_send.empty(); }
    bool live() const { return state == State::Active || state == State::Closing; }

    // Send slots the device may still own once the link can no longer wait for it (failed or closed): never reused, never freed.
    std::uint32_t quarantined() const
    {
        if (state != State::Failed && state != State::Closed) return 0;
        std::uint32_t n = 0;
        for (const auto &s : sslots)
            if (s.state == SlotState::Posted) ++n;
        return n;
    }

    void finish_op(const StreamOpPtr &op, OpStatus s, LinkErr e, const std::string &m)
    {
        if (op && !op->terminal())
        {
            if (cfg.poll_counters)
            {
                op->t_done_ = tick();
                if (s == OpStatus::Done && op->t_start_ != 0 && op->t_post_ != 0)
                {
                    if (op->is_send_)
                    {
                        ++st.send_ops;
                        st.send_handoff_ns += op->t_start_ - op->t_post_;
                        if (op->t_seen_ >= op->t_post_ && op->t_start_ >= op->t_seen_)
                        {
                            st.send_pickup_ns += op->t_seen_ - op->t_post_;
                            if (op->t_window_ > op->t_seen_ && op->t_window_ <= op->t_start_)
                            {
                                st.send_gate_peer_ns += op->t_window_ - op->t_seen_;
                                st.send_gate_local_ns += op->t_start_ - op->t_window_;
                                ++st.send_gated_ops;
                            }
                            else
                                st.send_gate_local_ns += op->t_start_ - op->t_seen_;
                        }
                        st.send_wire_ns += op->t_done_ - op->t_start_;
                    }
                    else
                    {
                        ++st.recv_ops;
                        st.recv_wait_ns += op->t_start_ - op->t_post_;
                        st.recv_deliver_ns += op->t_done_ - op->t_start_;
                    }
                }
            }
            op->finish(s, e, m);
            notify = true;
        }
    }

    // ----- failure -----------------------------------------------------------------------------------------------------------
    void fail_all_ops(LinkErr e, const std::string &msg)
    {
        for (Channel &ch : channels)
        {
            for (SendOp &s : ch.sendq) finish_op(s.op, OpStatus::Failed, e, msg);
            for (RecvOp &r : ch.recvq) finish_op(r.op, OpStatus::Failed, e, msg);
            ch.sendq.clear();
            ch.recvq.clear();
        }
        // A peer that closed cleanly has consumed everything it asked for: a send whose segments are all posted only waits for its
        // own local completions and is not failed (expire_peer_closed_sends() bounds that wait).
        for (auto &s : sslots)
            if (s.ctx && !(e == LinkErr::PeerClosed && s.ctx->all_emitted)) finish_op(s.ctx->op, OpStatus::Failed, e, msg);
    }

    void expire_peer_closed_sends()
    {
        for (auto &s : sslots)
            if (s.state == SlotState::Posted && s.ctx && now - s.posted_at >= cfg.send_completion_timeout_ms)
                finish_op(s.ctx->op, OpStatus::Failed, LinkErr::SendCompletionTimeout, "a posted send did not complete after the peer closed");
    }

    void send_abort(LinkErr e, const std::string &msg)
    {
        if (abort_sent || !can_final_ctl() || qp.in_error()) return;
        abort_sent = true;
        LinkHeader h;
        h.type = MsgType::Abort;
        h.value = static_cast<std::uint64_t>(e);
        const std::string text = msg.substr(0, kMaxAbortText);
        emit(h, text.data(), text.size(), nullptr);
    }

    void fail(LinkErr e, const std::string &msg, bool notify_peer)
    {
        if (state == State::Failed || state == State::Closed) return;
        failure = e;
        failure_msg = msg;
        const bool was_live = live();
        state = State::Failed;
        if (notify_peer && was_live) send_abort(e, msg);
        fail_all_ops(e, msg);
        notify = true;
    }

    // ----- emission ----------------------------------------------------------------------------------------------------------
    bool emit(LinkHeader h, const void *payload, std::size_t n, std::shared_ptr<SendCtx> ctx)
    {
        if (free_send.empty()) return false;
        const std::uint32_t slot = free_send.back();
        free_send.pop_back();
        SendSlot &ss = sslots[slot];
        h.seq = tx_seq;
        h.data_ret = data_processed;
        h.ctl_ack = ctl_processed;
        h.payload_len = static_cast<std::uint32_t>(n);
        std::uint8_t *p = sbuf(slot);
        encode_link_header(h, p, wire_version());
        if (n > 0)
        {
            if (cfg.poll_counters)
            {
                const std::uint64_t t0 = tick();
                std::memcpy(p + kLinkHeaderBytes, payload, n);
                st.tx_copy_ns += tick() - t0;
                ++st.tx_copies;
            }
            else
                std::memcpy(p + kLinkHeaderBytes, payload, n);
        }
        ++ss.gen;
        ss.state = SlotState::Posted;
        ss.posted_at = now;
        ss.ctx = ctx;
        if (cfg.poll_counters)
        {
            ss.t_emit_ns = tick();
            ss.kind = h.type == MsgType::Window ? 2 : h.type == MsgType::Data ? 1 : 0;
        }
        // Above one frame every message has the slot size: the receive it lands in accepts no other number of frames. The bytes behind
        // the payload are whatever the slot held before, all of it sent to this same peer or zero.
        const std::size_t wire = cfg.slot_bytes == kFrameBytes ? kLinkHeaderBytes + n : cfg.slot_bytes;
        const int rc = qp.post_send(make_wr(kKindSend, ss.gen, slot), p, wire);
        if (rc != 0)
        {
            ss.state = SlotState::Free;
            ss.ctx.reset();
            free_send.push_back(slot);
            fail(LinkErr::LocalFailure, "post_send failed (" + std::to_string(rc) + ")", false);
            return false;
        }
        ++posted_send_count;
        st.max_posted_sends = std::max(st.max_posted_sends, posted_send_count);
        ++tx_seq;
        data_adv = data_processed;
        ctl_adv = ctl_processed;
        last_tx = now;
        ++st.msgs_sent;
        st.wire_bytes_sent += wire;
        if (is_data_class(h.type))
        {
            ++data_sent;
            st.max_data_in_flight = std::max(st.max_data_in_flight, data_sent - data_peer_ret);
        }
        else
            ++ctl_sent;
        if (ctx) ++ctx->pending_cqes;
        return true;
    }

    bool outstanding() const { return (data_sent - data_peer_ret) > 0 || posted_send_count > 0; }

    // stamps (BCCL-6C): every operation queued on the channel gets the time of the first pass that saw it, not only the one at the head, so that an operation behind another (the payload of a
    // framed message behind its header) is not booked as picked up late for the time it waits for the window. Stamped operations form a prefix of the queue: walk back from the tail.
    void stamp_seen(Channel &ch)
    {
        std::uint64_t t = 0;
        for (auto it = ch.sendq.rbegin(); it != ch.sendq.rend() && it->op->t_seen_ == 0; ++it)
            if (it->op->t_post_ != 0) it->op->t_seen_ = t != 0 ? t : (t = tick());
    }

    bool emit_pass()
    {
        bool any = false;
        // Window announcements (data class): tiny, unlock the peer's sends.
        for (std::size_t c = 0; c < channels.size() && live(); ++c)
        {
            Channel &ch = channels[c];
            if (ch.granted_total <= ch.advertised_window || ch.local_closed) continue;
            if (!can_data())
            {
                ++st.credit_stalls;
                continue;
            }
            LinkHeader h;
            h.type = MsgType::Window;
            h.channel = static_cast<std::uint16_t>(c);
            h.value = ch.granted_total;
            if (!emit(h, nullptr, 0, nullptr)) return any;
            ch.advertised_window = ch.granted_total;
            ++st.window_msgs_sent;
            if (cfg.poll_counters && ch.grant_since_ns != 0)
            {
                st.window_grant_ns += tick() - ch.grant_since_ns;
                ++st.window_grants;
                ch.grant_since_ns = 0;
            }
            any = true;
        }
        // Zero-length operations at the head of a queue complete in order, without wire traffic.
        for (Channel &ch : channels)
        {
            while (!ch.sendq.empty() && ch.sendq.front().len == 0)
            {
                finish_op(ch.sendq.front().op, OpStatus::Done, LinkErr::Ok, "");
                ch.sendq.pop_front();
                any = true;
            }
        }
        for (Channel &ch : channels)
        {
            while (!ch.recvq.empty() && ch.recvq.front().len == 0)
            {
                finish_op(ch.recvq.front().op, OpStatus::Done, LinkErr::Ok, "");
                ch.recvq.pop_front();
                any = true;
            }
        }
        // Data: round robin, one segment per channel per round, bounded by the peer's window and the data credits.
        bool progressed = true;
        std::size_t next_rr = rr; // leased links: the channel after the last one served, so a credit stall resumes where it stopped
        while (progressed && live())
        {
            progressed = false;
            for (std::size_t k = 0; k < channels.size(); ++k)
            {
                const std::size_t c = (rr + k) % channels.size();
                Channel &ch = channels[c];
                if (ch.sendq.empty() || ch.local_closed) continue;
                if (cfg.poll_counters) stamp_seen(ch);
                SendOp &s = ch.sendq.front();
                const std::uint64_t room = ch.peer_window - ch.sent_total;
                if (room == 0) continue;
                if (!can_data())
                {
                    ++st.credit_stalls;
                    continue;
                }
                if (!s.ctx)
                {
                    s.ctx = std::make_shared<SendCtx>();
                    s.ctx->op = s.op;
                    s.ctx->len = s.len;
                    if (cfg.poll_counters)
                    {
                        s.op->t_start_ = tick();
                        s.op->t_window_ = ch.window_rx_ns;
                    }
                }
                const std::size_t seg = static_cast<std::size_t>(std::min<std::uint64_t>({cfg.slot_bytes - kLinkHeaderBytes, s.len - s.off, room}));
                LinkHeader h;
                h.type = MsgType::Data;
                h.channel = static_cast<std::uint16_t>(c);
                h.value = ch.sent_total;
                if (!emit(h, s.ptr + s.off, seg, s.ctx)) return any;
                s.off += seg;
                ch.sent_total += seg;
                ++ch.segments_sent;
                st.data_bytes_sent += seg;
                ++st.data_segments_sent;
                s.op->bytes_.store(s.off, std::memory_order_release);
                any = progressed = true;
                next_rr = (c + 1) % channels.size();
                if (s.off == s.len)
                {
                    s.ctx->all_emitted = true;
                    ch.sendq.pop_front();
                }
            }
        }
        if (leased_mode())
            rr = next_rr;
        else
            rr = channels.empty() ? 0 : (rr + 1) % channels.size();
        if (!live()) return any;
        if (leased_mode())
        {
            if (lease_ctl_inflight && dec_i32(ctl_peer_ack, lease_ctl_seq)) lease_ctl_inflight = false;
            if (!lease_out.empty() && !lease_ctl_inflight && can_final_ctl())
            {
                const std::size_t n = std::min(lease_out.size(), kMaxLeaseCtlEntries);
                std::uint8_t body[kMaxLeaseCtlEntries * kLeaseCtlEntryBytes];
                encode_lease_ctl(lease_out.data(), n, body);
                LinkHeader h;
                h.type = MsgType::LeaseCtl;
                if (!emit(h, body, n * kLeaseCtlEntryBytes, nullptr)) return any;
                lease_ctl_inflight = true;
                lease_ctl_seq = ctl_sent;
                ++st.lease_ctl_sent;
                for (std::size_t i = 0; i < n; ++i)
                {
                    const std::uint16_t c = lease_out[i].channel;
                    if (channels[c].phase == ChannelPhase::Active)
                    {
                        channels[c].bye_sent = true;
                        maybe_retire(c);
                    }
                }
                lease_out.erase(lease_out.begin(), lease_out.begin() + static_cast<std::ptrdiff_t>(n));
                any = true;
            }
            if (lease_ack_owed)
            {
                if (ctl_processed == ctl_adv)
                    lease_ack_owed = false; // an outgoing message already carried it
                else if (can_pure_ctl())
                {
                    LinkHeader h;
                    h.type = MsgType::Credit;
                    if (!emit(h, nullptr, 0, nullptr)) return any;
                    ++st.credit_msgs_sent;
                    lease_ack_owed = false;
                    any = true;
                }
            }
        }
        if (cfg.heartbeat_interval_ms != 0 && now - last_tx >= cfg.heartbeat_interval_ms && can_pure_ctl())
        {
            LinkHeader h;
            h.type = MsgType::Heartbeat;
            if (!emit(h, nullptr, 0, nullptr)) return any;
            ++st.heartbeats_sent;
            any = true;
        }
        if ((data_processed - data_adv) >= cfg.credit_return_threshold && can_pure_ctl())
        {
            LinkHeader h;
            h.type = MsgType::Credit;
            if (!emit(h, nullptr, 0, nullptr)) return any;
            ++st.credit_msgs_sent;
            any = true;
        }
        return any;
    }

    // ----- completions -------------------------------------------------------------------------------------------------------
    void on_send_wc(const WorkCompletion &wc)
    {
        const std::uint32_t slot = static_cast<std::uint32_t>(wc.wr_id & 0xffffffffu);
        const std::uint32_t gen = static_cast<std::uint32_t>((wc.wr_id >> 32) & 0xffffffu);
        const bool valid_shape = (wc.wr_id >> 56) == kKindSend && slot < sslots.size();
        if (!valid_shape || sslots[slot].state != SlotState::Posted || (sslots[slot].gen & 0xffffffu) != gen)
        {
            fail(LinkErr::UnexpectedCompletion, "send completion for a work request that is not outstanding (duplicate or misassociated)", true);
            return;
        }
        // Completion ORDER is not assumed (it is only observed on the Mac side): a slot is released by its own valid completion, exactly once.
        --posted_send_count;
        SendSlot &ss = sslots[slot];
        ss.state = SlotState::Free;
        free_send.push_back(slot);
        std::shared_ptr<SendCtx> ctx = std::move(ss.ctx);
        ss.ctx.reset();
        last_progress = now;
        if (wc.status != WcStatus::Success)
        {
            if (live() && wc.status != WcStatus::WrFlushErr) fail(LinkErr::LocalFailure, "send completion error", true);
            return;
        }
        if (cfg.poll_counters && ss.t_emit_ns != 0)
        {
            const std::uint64_t dt = tick() - ss.t_emit_ns;
            ss.t_emit_ns = 0;
            if (ss.kind == 2) { ++st.window_send_dones; st.window_send_done_ns += dt; }
            else if (ss.kind == 1) { ++st.data_send_dones; st.data_send_done_ns += dt; }
            else { ++st.ctl_send_dones; st.ctl_send_done_ns += dt; }
        }
        if (ctx)
        {
            --ctx->pending_cqes;
            if (ctx->all_emitted && ctx->pending_cqes == 0) finish_op(ctx->op, OpStatus::Done, LinkErr::Ok, "");
        }
    }

    void repost(std::uint32_t slot)
    {
        RecvSlot &rs = rslots[slot];
        ++rs.gen;
        rs.state = SlotState::Posted;
        if (qp.post_recv(make_wr(kKindRecv, rs.gen, slot), rbuf(slot), cfg.slot_bytes) != 0)
        {
            rs.state = SlotState::Free;
            fail(LinkErr::LocalFailure, "reposting a receive failed", true);
            return;
        }
        ++posted_recv_count;
        st.max_posted_recvs = std::max(st.max_posted_recvs, posted_recv_count);
    }

    void on_recv_wc(const WorkCompletion &wc)
    {
        const std::uint32_t slot = static_cast<std::uint32_t>(wc.wr_id & 0xffffffffu);
        const std::uint32_t gen = static_cast<std::uint32_t>((wc.wr_id >> 32) & 0xffffffu);
        const bool valid_shape = (wc.wr_id >> 56) == kKindRecv && slot < rslots.size();
        if (!valid_shape || rslots[slot].state != SlotState::Posted || (rslots[slot].gen & 0xffffffu) != gen)
        {
            if (live()) fail(LinkErr::UnexpectedCompletion, "receive completion for a work request that is not outstanding (duplicate or misassociated)", true);
            return;
        }
        --posted_recv_count;
        rslots[slot].state = SlotState::Free;
        if (!live()) return; // draining after a failure or close
        if (wc.status != WcStatus::Success)
        {
            if (wc.status == WcStatus::LocLenErr)
                fail(LinkErr::ProtocolViolation, "incoming message does not fit a receive slot (QP in error)", true);
            else if (wc.status != WcStatus::WrFlushErr || state == State::Active)
                fail(LinkErr::LocalFailure, "receive completion error", true);
            return;
        }
        last_rx = now;
        LinkHeader h;
        std::string why;
        const std::uint8_t *buf = rbuf(slot);
        if (!decode_link_header(buf, wc.byte_len, h, why, cfg.slot_bytes, wire_version()))
        {
            fail(LinkErr::ProtocolViolation, "malformed message: " + why, true);
            return;
        }
        if (!handle(h, buf + kLinkHeaderBytes)) return;
        repost(slot);
        if (!live()) return;
        if (is_data_class(h.type))
            ++data_processed;
        else
            ++ctl_processed;
    }

    // Nothing may leave progress(): an exception there would end the driving thread.
    // What became of a received frame header: accepted (the segment goes on into the payload), rejected on a leased channel (only that channel
    // is closed, `r` is gone) or rejected on an unleased link (the whole link failed, `r` is gone).
    enum class Head { Accepted, ChannelClosed, LinkFailed };
    Head accept_head(const RecvOp &r, std::uint16_t channel)
    {
        std::string why;
        try
        {
            r.check(r.head);
            return Head::Accepted;
        }
        catch (const std::exception &e)
        {
            why = e.what();
        }
        catch (...)
        {
            why = "unknown error";
        }
        if (leased_mode())
        {
            // Attributable to this channel: every link-level check of the segment passed before the header was looked at (sequence, credits,
            // channel leased, active and open on both sides, stream position, inside the window this side announced). The announced window
            // cannot be taken back, but the discard rule consumes it: the channel is closed here, its remaining announced bytes are discarded
            // as they arrive, and no other channel is touched. The peer hears of it in the next LeaseCtl.
            ++st.head_rejections_leased;
            close_local(channel, LeaseCtlKind::Abort, LinkErr::LocalAbort, LinkErr::LocalAbort, "aborted: received frame header rejected: " + why);
            return Head::ChannelClosed;
        }
        // The peer is told when abort() is called, not here: until then it behaves as it does without the combined receive, and an owner
        // that aborts its peers by another route (the communicator's control connection) gets its reason there first.
        abort_held = true;
        fail(LinkErr::LocalAbort, "aborted: received frame header rejected: " + why, false);
        return Head::LinkFailed;
    }

    bool handle(const LinkHeader &h, const std::uint8_t *payload)
    {
        if (h.seq != rx_seq)
        {
            if (static_cast<std::int32_t>(h.seq - rx_seq) > 0)
                fail(LinkErr::MessageLoss, "sequence gap: expected " + std::to_string(rx_seq) + " got " + std::to_string(h.seq), true);
            else
                fail(LinkErr::ProtocolViolation, "duplicate or replayed sequence " + std::to_string(h.seq), true);
            return false;
        }
        ++rx_seq;
        ++st.msgs_received;
        if (!dec_i32(h.data_ret, data_peer_ret) || !dec_i32(data_sent, h.data_ret) || !dec_i32(h.ctl_ack, ctl_peer_ack) ||
            !dec_i32(ctl_sent, h.ctl_ack))
        {
            fail(LinkErr::CreditViolation, "peer reported a credit or acknowledgement count that is not between what was returned and what was sent", true);
            return false;
        }
        if (h.data_ret != data_peer_ret || h.ctl_ack != ctl_peer_ack) last_progress = now;
        data_peer_ret = h.data_ret;
        ctl_peer_ack = h.ctl_ack;
        if ((h.type == MsgType::Data || h.type == MsgType::Window) && h.channel >= channels.size())
        {
            fail(LinkErr::ProtocolViolation, "message for unknown channel " + std::to_string(h.channel), true);
            return false;
        }
        if (leased_mode() && (h.type == MsgType::Data || h.type == MsgType::Window))
        {
            const Channel &lc = channels[h.channel];
            if (lc.phase != ChannelPhase::Active)
            {
                fail(LinkErr::ProtocolViolation, "message for the unleased channel " + std::to_string(h.channel), true);
                return false;
            }
            if (lc.peer_closed)
            {
                fail(LinkErr::ProtocolViolation, "message on channel " + std::to_string(h.channel) + " after the peer closed it", true);
                return false;
            }
        }
        switch (h.type)
        {
        case MsgType::Window:
        {
            Channel &ch = channels[h.channel];
            if (ch.local_closed) break; // closed here: the window is of no use
            if (h.value < ch.peer_window)
            {
                fail(LinkErr::ProtocolViolation, "window moved backwards", true);
                return false;
            }
            ch.peer_window = h.value;
            if (cfg.poll_counters) ch.window_rx_ns = tick();
            last_progress = now;
            break;
        }
        case MsgType::Data:
        {
            Channel &ch = channels[h.channel];
            if (h.value != ch.received_total)
            {
                fail(LinkErr::ProtocolViolation, "data segment does not continue the stream", true);
                return false;
            }
            if (ch.received_total + h.payload_len > ch.advertised_window)
            {
                fail(LinkErr::ProtocolViolation, "data beyond the advertised window", true);
                return false;
            }
            if (ch.local_closed)
            {
                // Discard rule: the peer sent this before it heard of the close. Consumed like any segment (the slot is reposted and its
                // credit returned by the caller); its bytes belong to nobody.
                ch.received_total += h.payload_len;
                st.data_bytes_received += h.payload_len;
                ++st.discarded_segments;
                st.discarded_bytes += h.payload_len;
                last_progress = now;
                break;
            }
            std::size_t left = h.payload_len;
            const std::uint8_t *src = payload;
            while (left > 0)
            {
                if (ch.recvq.empty())
                {
                    fail(LinkErr::ProtocolViolation, "internal: window covers no posted buffer", true);
                    return false;
                }
                RecvOp &r = ch.recvq.front();
                const bool in_head = r.filled < r.head_len;
                const std::size_t n = std::min(left, (in_head ? r.head_len : r.len) - r.filled);
                if (cfg.poll_counters)
                {
                    const std::uint64_t t0 = tick();
                    if (r.filled == 0) r.op->t_start_ = t0;
                    std::memcpy(in_head ? r.head + r.filled : r.ptr + (r.filled - r.head_len), src, n);
                    st.rx_copy_ns += tick() - t0;
                    ++st.rx_copies;
                }
                else
                    std::memcpy(in_head ? r.head + r.filled : r.ptr + (r.filled - r.head_len), src, n);
                r.filled += n;
                src += n;
                left -= n;
                r.op->bytes_.store(r.filled, std::memory_order_release);
                // The gate of a framed receive: this segment may go on into the payload only if the header is accepted.
                if (in_head && r.filled == r.head_len)
                {
                    const std::uint64_t t_head = cfg.poll_counters ? tick() : 0;
                    const Head verdict = accept_head(r, h.channel); // `r` is gone after a rejection: the queues were cleared
                    if (cfg.poll_counters)
                    {
                        st.head_check_ns += tick() - t_head;
                        ++st.head_checks;
                    }
                    if (verdict == Head::LinkFailed) return false;
                    if (verdict == Head::ChannelClosed)
                    {
                        // The rest of this segment belongs to nobody. It is consumed like any segment (below the loop: stream position,
                        // statistics) and the caller reposts the slot and returns the credit; returning false here would leak a receive
                        // slot per rejection on a link that other leases share.
                        st.discarded_bytes += left;
                        ++st.discarded_segments;
                        break;
                    }
                }
                if (r.filled == r.len)
                {
                    finish_op(r.op, OpStatus::Done, LinkErr::Ok, "");
                    ch.recvq.pop_front();
                }
            }
            ch.received_total += h.payload_len;
            st.data_bytes_received += h.payload_len;
            last_progress = now;
            break;
        }
        case MsgType::Credit:
        case MsgType::Heartbeat:
            break;
        case MsgType::LeaseCtl:
            ++st.lease_ctl_received;
            handle_lease_ctl(payload, h.payload_len);
            if (state == State::Failed) return false;
            break;
        case MsgType::Abort:
            fail(LinkErr::PeerAborted,
                 "peer aborted (" + std::string(link_err_name(static_cast<LinkErr>(h.value))) + "): " +
                     std::string(reinterpret_cast<const char *>(payload), h.payload_len),
                 false);
            return false;
        case MsgType::Goodbye:
            peer_goodbye = true;
            if (state == State::Active)
            {
                // Answer before failing, so the closing peer does not wait out its shutdown deadline.
                if (!goodbye_sent && can_final_ctl() && !qp.in_error())
                {
                    LinkHeader reply;
                    reply.type = MsgType::Goodbye;
                    goodbye_sent = emit(reply, nullptr, 0, nullptr);
                }
                fail(LinkErr::PeerClosed, "peer closed the link", false);
                return false;
            }
            if (state == State::Closing && ops_pending()) fail_all_ops(LinkErr::PeerClosed, "peer closed with operations outstanding");
            break;
        }
        return true;
    }

    bool ops_pending() const
    {
        for (const Channel &ch : channels)
            if (!ch.sendq.empty() || !ch.recvq.empty()) return true;
        return false;
    }

    bool drained() const
    {
        if (ops_pending()) return false;
        return posted_send_count == 0;
    }

    void finish_closed()
    {
        state = State::Closed;
        qp.move_to_error();
        notify = true;
    }

    bool drain_completions()
    {
        bool any = false;
        WorkCompletion wcs[16];
        int n;
        while ((n = qp.poll(wcs, 16)) > 0)
        {
            any = true;
            for (int i = 0; i < n; ++i)
            {
                // The opcode of a failed completion is undefined in Verbs, so the queue is taken from the work-request id.
                const std::uint64_t kind = wcs[i].wr_id >> 56;
                const bool is_send = kind == kKindSend;
                if ((!is_send && kind != kKindRecv) || (wcs[i].status == WcStatus::Success && (wcs[i].opcode == WcOpcode::Send) != is_send))
                {
                    if (live()) fail(LinkErr::UnexpectedCompletion, "completion that does not belong to its work request (misassociated)", true);
                    continue;
                }
                if (wcs[i].status == WcStatus::Success)
                    ++(is_send ? st.send_wcs : st.recv_wcs);
                else if (wcs[i].status == WcStatus::WrFlushErr)
                    ++st.flushed_wcs;
                if (is_send)
                    on_send_wc(wcs[i]);
                else
                    on_recv_wc(wcs[i]);
            }
        }
        if (n < 0 && live()) fail(LinkErr::LocalFailure, "polling the completion queue failed (" + std::to_string(-n) + ")", false);
        return any;
    }

    bool progress(std::uint64_t t)
    {
        now = t;
        if (!timers_started)
        {
            timers_started = true;
            last_tx = last_rx = last_progress = t;
        }
        bool any = drain_completions();
        if (state == State::Closed) return any;
        if (state == State::Failed)
        {
            if (failure == LinkErr::PeerClosed) expire_peer_closed_sends();
            // BCCL-7K: the application closed this failed link while a send was still posted (typically the Goodbye sent in answer to the peer's). The queue pair goes to
            // error only when every posted send has had its completion consumed, or at the shutdown deadline: until then the device keeps its slot and no send is flushed.
            if (close_after_drain && (posted_send_count == 0 || t >= close_deadline))
            {
                finish_closed();
                any = true;
            }
            return any;
        }
        if (!outstanding()) last_progress = t;
        // Oldest posted send without its completion.
        bool send_overdue = false;
        for (const auto &ss : sslots)
            if (ss.state == SlotState::Posted && t - ss.posted_at >= cfg.send_completion_timeout_ms) send_overdue = true;
        if (send_overdue)
        {
            fail(LinkErr::SendCompletionTimeout, "a posted send did not complete within " + std::to_string(cfg.send_completion_timeout_ms) + " ms", true);
            return true;
        }
        if (cfg.failure_threshold_ms != 0 && t - last_rx >= cfg.failure_threshold_ms)
        {
            fail(LinkErr::PeerTimeout, "no message from the peer for " + std::to_string(t - last_rx) + " ms", true);
            return true;
        }
        if (cfg.no_progress_timeout_ms != 0 && outstanding() && t - last_progress >= cfg.no_progress_timeout_ms)
        {
            fail(LinkErr::NoProgressTimeout, "outstanding link data made no progress for " + std::to_string(t - last_progress) + " ms", true);
            return true;
        }
        if (leased_mode()) lease_housekeeping();
        any |= emit_pass();
        if (state == State::Closing)
        {
            if (!goodbye_sent && drained() && can_final_ctl())
            {
                LinkHeader h;
                h.type = MsgType::Goodbye;
                if (emit(h, nullptr, 0, nullptr)) goodbye_sent = true;
                any = true;
            }
            if (goodbye_sent && peer_goodbye && posted_send_count == 0)
                finish_closed();
            else if (t >= close_deadline)
            {
                failure = LinkErr::ShutdownTimeout;
                failure_msg = "shutdown deadline reached";
                fail_all_ops(LinkErr::ShutdownTimeout, failure_msg);
                finish_closed();
            }
        }
        return any;
    }
};

void VerbsLink::Impl::handle_lease_ctl(const std::uint8_t *payload, std::uint32_t len)
{
    std::vector<LeaseCtlEntry> entries;
    std::string why;
    if (!decode_lease_ctl(payload, len, entries, why))
    {
        fail(LinkErr::ProtocolViolation, "malformed lease control: " + why, true);
        return;
    }
    lease_ack_owed = true;
    for (const LeaseCtlEntry &e : entries)
    {
        if (e.channel >= channels.size())
        {
            fail(LinkErr::ProtocolViolation, "lease control for unknown channel " + std::to_string(e.channel), true);
            return;
        }
        Channel &ch = channels[e.channel];
        if (ch.phase == ChannelPhase::Dead) continue; // a retired, never-confirmed lease: nothing left to say
        if (ch.phase == ChannelPhase::Free)
        {
            // Only a lease whose set-up failed on this side can be closed by the peer: answer so that the peer can retire it.
            queue_close_entry(e.channel, LeaseCtlKind::Goodbye, LinkErr::Ok);
            continue;
        }
        if (ch.peer_closed)
        {
            fail(LinkErr::ProtocolViolation, "second close of channel " + std::to_string(e.channel), true);
            return;
        }
        ch.peer_closed = true;
        const bool abort = e.kind == LeaseCtlKind::Abort;
        if (!ch.local_closed)
        {
            // Answer before anything else, so the closing peer does not wait for this side's application.
            const std::string text = abort ? "peer aborted channel " + std::to_string(e.channel) + " (" + link_err_name(static_cast<LinkErr>(e.code)) + ")"
                                           : "peer closed channel " + std::to_string(e.channel);
            const LinkErr err = abort ? LinkErr::PeerAborted : LinkErr::PeerClosed;
            ch.local_closed = true;
            ch.drain_close = false;
            fail_channel_ops(ch, err, text);
            queue_close_entry(e.channel, LeaseCtlKind::Goodbye, LinkErr::Ok);
            push_event(e.channel, err, text);
            notify = true;
        }
        maybe_retire(e.channel);
    }
}

// ----- public surface --------------------------------------------------------------------------------------------------------

VerbsLink::VerbsLink(QueuePair &qp, MemoryRegistry &registry, const LinkConfig &cfg, const NegotiatedLink &neg)
    : impl_(new Impl(qp, registry, cfg, neg))
{
    Impl &m = *impl_;
    if (cfg.recv_data_slots == 0 || cfg.recv_ctl_slots < 2 * kMaxUnackedPureControl || cfg.credit_return_threshold == 0 ||
        cfg.credit_return_threshold > cfg.recv_data_slots || cfg.send_slots < 3 || neg.channels == 0 || cfg.channels == 0 ||
        !link_slot_bytes_allowed(cfg.slot_bytes) || (cfg.link_version != kLinkVersion && cfg.link_version != kLinkVersionLeased))
        throw boltccl::Error(boltccl::ErrorCode::InvalidArgument, "invalid_argument: invalid VerbsLink configuration");
    const QueuePairCaps caps = qp.caps();
    if (m.recv_total() > caps.max_recv_wr || cfg.send_slots > caps.max_send_wr || cfg.slot_bytes > caps.max_msg_bytes)
        throw boltccl::Error(boltccl::ErrorCode::ResourceExhausted, "resource_exhausted: link queue depths exceed the QP capabilities");
    m.send_pool.reset(new AlignedBuf(std::size_t(cfg.send_slots) * cfg.slot_bytes));
    m.recv_pool.reset(new AlignedBuf(std::size_t(m.recv_total()) * cfg.slot_bytes));
    if (m.send_pool->p == nullptr || m.recv_pool->p == nullptr)
        throw boltccl::Error(boltccl::ErrorCode::ResourceExhausted, "resource_exhausted: cannot allocate the registered pools");
    if (!registry.register_region(m.send_pool->p, m.send_pool->size))
        throw boltccl::Error(boltccl::ErrorCode::ResourceExhausted, "resource_exhausted: cannot register the send pool");
    if (!registry.register_region(m.recv_pool->p, m.recv_pool->size))
    {
        if (registry.unregister_region(m.send_pool->p) != 0) (void)m.send_pool.release(); // still registered: the memory must outlive the registration
        throw boltccl::Error(boltccl::ErrorCode::ResourceExhausted, "resource_exhausted: cannot register the receive pool");
    }
    m.regs_done = true;
    m.sslots.resize(cfg.send_slots);
    m.rslots.resize(m.recv_total());
    for (std::uint32_t i = cfg.send_slots; i-- > 0;) m.free_send.push_back(i);
    m.channels.resize(neg.channels);
    if (m.leased_mode())
        for (auto &ch : m.channels) ch.phase = ChannelPhase::Free;
    for (std::uint32_t i = 0; i < m.recv_total(); ++i)
    {
        m.rslots[i].gen = 1;
        m.rslots[i].state = SlotState::Posted;
        if (qp.post_recv(make_wr(kKindRecv, 1, i), m.rbuf(i), cfg.slot_bytes) != 0)
        {
            m.rslots[i].state = SlotState::Free;
            qp.move_to_error();
            m.drain_completions();
            if (m.posted_recv_count == 0)
            {
                if (registry.unregister_region(m.send_pool->p) != 0) (void)m.send_pool.release();
                if (registry.unregister_region(m.recv_pool->p) != 0) (void)m.recv_pool.release();
            }
            else
            {
                (void)m.send_pool.release(); // receives already posted may still name the pool
                (void)m.recv_pool.release();
            }
            throw boltccl::Error(boltccl::ErrorCode::ResourceExhausted, "resource_exhausted: post_recv failed during setup");
        }
        ++m.posted_recv_count;
        m.st.max_posted_recvs = std::max(m.st.max_posted_recvs, m.posted_recv_count);
    }
    if (!cfg.report_prefix.empty())
    {
        OpenCaps oc;
        oc.slot_bytes = cfg.slot_bytes;
        oc.send_slots = cfg.send_slots;
        oc.recv_data = cfg.recv_data_slots;
        oc.recv_ctl = cfg.recv_ctl_slots;
        oc.frames_per_msg = (cfg.slot_bytes + 4095u) / 4096u;
        oc.qp_max_send_wr = caps.max_send_wr;
        oc.qp_max_recv_wr = caps.max_recv_wr;
        oc.qp_max_msg_bytes = caps.max_msg_bytes;
        oc.rx_ring = caps.rx_ring_descriptors;
        oc.ring_required = oc.frames_per_msg <= 1 ? 0 : rx_ring_required(cfg.slot_bytes, m.recv_total());   // the one rule of ring_admission.hpp
        oc.depth_unit_frames = caps.depth_unit_frames;
        oc.req_send = caps.requested_send_depth;
        oc.req_recv = caps.requested_recv_depth;
        oc.granted_send = caps.granted_send_depth;
        oc.granted_recv = caps.granted_recv_depth;
        oc.need_send = cfg.send_slots * (caps.depth_unit_frames ? oc.frames_per_msg : 1u);   // what this link needs, in the provider's unit
        oc.need_recv = m.recv_total() * (caps.depth_unit_frames ? oc.frames_per_msg : 1u);
        report_event(cfg, "open", m.leased_mode(), nullptr, nullptr, &oc);
    }
}

VerbsLink::~VerbsLink()
{
    Impl &m = *impl_;
    // BCCL-7A: the outcome of the close is recorded, so the "close" report line states how it ended instead of only that it happened. Everything below is read before the
    // link is torn down (a link destroyed in state Active or Closing never completed the orderly close: no Goodbye exchange), and the line is written once the teardown
    // decisions are made, before any device memory is released (a release that blocks must not take the evidence with it).
    CloseOutcome outcome;
    {
        std::lock_guard<std::mutex> lock(m.mutex);
        outcome.state = m.state == Impl::State::Active ? "active" : m.state == Impl::State::Closing ? "closing" : m.state == Impl::State::Closed ? "closed" : "failed";
        outcome.goodbye_sent = m.goodbye_sent;
        outcome.peer_goodbye = m.peer_goodbye;
        outcome.failure = link_err_name(m.failure);
        outcome.posted_sends_at_destroy = m.posted_send_count;
        outcome.posted_recvs_at_destroy = m.posted_recv_count;
    }
    {
        std::lock_guard<std::mutex> lock(m.mutex);
        m.fail_all_ops(LinkErr::Cancelled, "link destroyed");
        m.state = Impl::State::Closed;
        m.qp.move_to_error();
        m.drain_completions(); // collect flush completions that are already visible
    }
    const bool quiescent = m.posted_send_count == 0 && m.posted_recv_count == 0;
    // The registrations are removed first, and only a pool whose registration is really gone is freed: a pool whose deregistration fails (or that the device may still own) is
    // leaked on purpose, because the device could still write to it. The close line is written after this step so that it states what actually happened.
    if (m.regs_done && quiescent)
    {
        const int e_send = m.reg.unregister_region(m.send_pool->p);
        const int e_recv = m.reg.unregister_region(m.recv_pool->p);
        if (e_send != 0) (void)m.send_pool.release();
        if (e_recv != 0) (void)m.recv_pool.release();
        outcome.dereg_error = e_send != 0 ? e_send : e_recv;
        outcome.pools_released = e_send == 0 && e_recv == 0;
    }
    else if (m.regs_done)
    {
        // The device may still own a slot: never unregister or free memory it can write to. Leak the pools on purpose.
        (void)m.send_pool.release();
        (void)m.recv_pool.release();
    }
    outcome.quiescent = quiescent;
    outcome.qp_err_attempted = m.qp.error_attempted();
    outcome.qp_err_rc = m.qp.error_rc();
    if (!m.cfg.report_prefix.empty())
    {
        LinkStats v;
        bool leased;
        {
            std::lock_guard<std::mutex> lock(m.mutex);
            v = m.st;
            leased = m.leased_mode();
        }
        report_event(m.cfg, "close", leased, &v, &outcome);
    }
}

namespace
{
std::size_t size_bucket(std::size_t bytes)
{
    std::size_t b = 0;
    while (b + 1 < LinkStats::kSizeBuckets && (bytes >> (b + 1)) != 0) ++b;
    return b;
}
} // namespace

LinkErr VerbsLink::post_send(std::uint16_t channel, const void *data, std::size_t bytes, StreamOpPtr &out)
{
    Impl &m = *impl_;
    const std::uint64_t entered = m.cfg.poll_counters ? tick() : 0;
    std::lock_guard<std::mutex> lock(m.mutex);
    if (m.state != Impl::State::Active) return LinkErr::Closed;
    if (channel >= m.channels.size() || (bytes > 0 && data == nullptr)) return LinkErr::InvalidArgument;
    Impl::Channel &ch = m.channels[channel];
    if (m.leased_mode() && !Impl::channel_usable(ch)) return LinkErr::Closed;
    if (ch.sendq.size() >= m.cfg.max_pending_ops) return LinkErr::ResourceExhausted;
    auto op = std::make_shared<StreamOp>();
    op->channel_ = channel;
    op->t_post_ = m.post_stamp(entered);
    op->is_send_ = true;
    Impl::SendOp s;
    s.op = op;
    s.ptr = static_cast<const std::uint8_t *>(data);
    s.len = bytes;
    if (m.cfg.poll_counters) ++m.st.send_size_hist[size_bucket(bytes)];
    ch.sendq.push_back(std::move(s));
    m.kick();
    out = op;
    return LinkErr::Ok;
}

LinkErr VerbsLink::post_recv(std::uint16_t channel, void *data, std::size_t bytes, StreamOpPtr &out)
{
    Impl &m = *impl_;
    const std::uint64_t entered = m.cfg.poll_counters ? tick() : 0;
    std::lock_guard<std::mutex> lock(m.mutex);
    if (m.state != Impl::State::Active) return LinkErr::Closed;
    if (channel >= m.channels.size() || (bytes > 0 && data == nullptr)) return LinkErr::InvalidArgument;
    Impl::Channel &ch = m.channels[channel];
    if (m.leased_mode() && !Impl::channel_usable(ch)) return LinkErr::Closed;
    if (ch.recvq.size() >= m.cfg.max_pending_ops) return LinkErr::ResourceExhausted;
    auto op = std::make_shared<StreamOp>();
    op->channel_ = channel;
    op->t_post_ = m.post_stamp(entered);
    Impl::RecvOp r;
    r.op = op;
    r.ptr = static_cast<std::uint8_t *>(data);
    r.len = bytes;
    if (m.cfg.poll_counters) ++m.st.recv_size_hist[size_bucket(bytes)];
    ch.granted_total += bytes;
    if (m.cfg.poll_counters && bytes > 0 && ch.grant_since_ns == 0) ch.grant_since_ns = op->t_post_;
    if (bytes == 0 && ch.recvq.empty())
        m.finish_op(op, OpStatus::Done, LinkErr::Ok, "");
    else
        ch.recvq.push_back(std::move(r));
    out = op;
    m.kick();
    m.cv.notify_all();
    return LinkErr::Ok;
}

LinkErr VerbsLink::post_recv_framed(std::uint16_t channel, void *head, std::size_t head_bytes, void *data, std::size_t bytes,
                                    HeadCheck check, StreamOpPtr &out)
{
    Impl &m = *impl_;
    const std::uint64_t entered = m.cfg.poll_counters ? tick() : 0;
    std::lock_guard<std::mutex> lock(m.mutex);
    if (m.state != Impl::State::Active) return LinkErr::Closed;
    if (channel >= m.channels.size() || head == nullptr || head_bytes == 0 || !check || (bytes > 0 && data == nullptr))
        return LinkErr::InvalidArgument;
    Impl::Channel &ch = m.channels[channel];
    if (m.leased_mode() && !Impl::channel_usable(ch)) return LinkErr::Closed;
    if (ch.recvq.size() >= m.cfg.max_pending_ops) return LinkErr::ResourceExhausted;
    auto op = std::make_shared<StreamOp>();
    op->channel_ = channel;
    op->t_post_ = m.post_stamp(entered);
    Impl::RecvOp r;
    r.op = op;
    r.ptr = static_cast<std::uint8_t *>(data);
    r.len = head_bytes + bytes;
    if (m.cfg.poll_counters) ++m.st.recv_size_hist[size_bucket(r.len)];
    r.head = static_cast<std::uint8_t *>(head);
    r.head_len = head_bytes;
    r.check = std::move(check);
    ch.granted_total += r.len;
    if (m.cfg.poll_counters && ch.grant_since_ns == 0) ch.grant_since_ns = op->t_post_;
    ch.recvq.push_back(std::move(r));
    if (++m.st.framed_recvs_posted == 1 && !m.cfg.report_prefix.empty()) report_event(m.cfg, "first_framed_recv", m.leased_mode(), nullptr);
    out = op;
    m.kick();
    m.cv.notify_all();
    return LinkErr::Ok;
}

bool VerbsLink::cancel(const StreamOpPtr &op)
{
    Impl &m = *impl_;
    std::lock_guard<std::mutex> lock(m.mutex);
    if (!op || op->terminal() || op->channel_ >= m.channels.size()) return false;
    Impl::Channel &ch = m.channels[op->channel_];
    bool result = false;
    if (op->is_send_)
    {
        for (auto it = ch.sendq.begin(); it != ch.sendq.end(); ++it)
            if (it->op == op)
            {
                if (it->off == 0 && !it->ctx)
                {
                    ch.sendq.erase(it);
                    m.finish_op(op, OpStatus::Cancelled, LinkErr::Cancelled, "cancelled before any wire effect");
                    result = true;
                }
                else
                    m.fail(LinkErr::CancelledMidTransfer, "send cancelled after part of it was posted", true);
                break;
            }
    }
    else
    {
        std::uint64_t start = ch.received_total;
        for (auto it = ch.recvq.begin(); it != ch.recvq.end(); ++it)
        {
            if (it->op == op)
            {
                // Withdrawable only while no part of it (and nothing after it) was ever announced to the sender.
                if (it->filled == 0 && ch.advertised_window <= start)
                {
                    ch.granted_total -= it->len;
                    ch.recvq.erase(it);
                    m.finish_op(op, OpStatus::Cancelled, LinkErr::Cancelled, "cancelled before its window was announced");
                    result = true;
                }
                else
                    m.fail(LinkErr::CancelledMidTransfer, "receive cancelled after its buffer space was announced", true);
                break;
            }
            start += it->len - it->filled;
        }
    }
    m.cv.notify_all();
    return result;
}

bool VerbsLink::wait(const StreamOpPtr &op, std::uint64_t timeout_ms)
{
    Impl &m = *impl_;
    std::unique_lock<std::mutex> lock(m.mutex);
    const bool ready = m.cfg.poll_counters && op->terminal();
    const bool ok = m.cv.wait_for(lock, std::chrono::milliseconds(timeout_ms), [&] { return op->terminal(); });
    if (ok && m.cfg.poll_counters)
    {
        if (ready)
            ++m.st.ready_waits;
        else if (op->t_done_ != 0)
        {
            const std::uint64_t back = tick();
            const std::uint64_t notified = std::max(op->t_done_, m.last_notify_ns);
            ++m.st.wakes;
            m.st.wake_tail_ns += notified - op->t_done_;
            m.st.wake_ns += back > notified ? back - notified : 0;
        }
    }
    return ok;
}

void VerbsLink::idle_wait(std::uint64_t microseconds)
{
    Impl &m = *impl_;
    std::unique_lock<std::mutex> lock(m.mutex);
    if (!m.cfg.poll_counters)
    {
        m.work_cv.wait_for(lock, std::chrono::microseconds(microseconds), [&] { return m.work != m.work_seen; });
        m.work_seen = m.work;
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const bool woken = m.work_cv.wait_for(lock, std::chrono::microseconds(microseconds), [&] { return m.work != m.work_seen; });
    m.work_seen = m.work;
    ++m.st.idle_waits;
    m.idle_by_timer = !woken;
    if (woken) ++m.st.idle_wakeups_by_work;
    const auto elapsed = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
    m.st.idle_wait_ns += elapsed;
    const std::size_t b = microseconds <= 20 ? 0 : microseconds <= 200 ? 1 : 2;
    ++m.st.idle_req_waits[b];
    if (woken) ++m.st.idle_req_early[b];
    m.st.idle_req_ns[b] += elapsed;
    if (elapsed > microseconds * 1000 + LinkStats::kIdleOverrunMarginNs) ++m.st.idle_req_overruns[b];
}

bool VerbsLink::events_available() const { return impl_->wake_fd[0] >= 0 && !impl_->ev_broken.load(std::memory_order_acquire); }

void VerbsLink::wake_poller() { impl_->wake_poller(); }

std::uint32_t VerbsLink::event_timeout_us() const { return impl_->cfg.event_timeout_us; }

bool VerbsLink::events_armed() const
{
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->ev_armed;
}

// Arms the completion queue (one-shot). The caller then runs one more pass before it sleeps: a completion that was added after its last poll and before this arm is found by that pass.
bool VerbsLink::events_arm()
{
    Impl &m = *impl_;
    std::lock_guard<std::mutex> lock(m.mutex);
    if (m.ev_armed) return true;
    if (m.qp.arm_events() != 0)
    {
        // An arm that fails once is not tried again: the policy then runs as the timed one (events_available() is false), instead of failing on every pass.
        m.ev_broken.store(true, std::memory_order_release);
        if (m.cfg.poll_counters) ++m.st.event_errors;
        return false;
    }
    m.ev_armed = true;
    if (m.cfg.poll_counters) ++m.st.event_arms;
    return true;
}

void VerbsLink::events_wait(std::uint64_t timeout_us)
{
    Impl &m = *impl_;
    const bool counters = m.cfg.poll_counters;
    const std::uint64_t t0 = counters ? tick() : 0;
    // Announce, then look for work: a poster that counted work after this look sees the announcement and writes the pipe (Impl::kick).
    m.ev_sleeping.store(true, std::memory_order_seq_cst);
    bool woke_for_work = false;
    {
        std::lock_guard<std::mutex> lock(m.mutex);
        if (m.work != m.work_seen)
        {
            m.work_seen = m.work;
            woke_for_work = true;
        }
    }
    bool cq = false, kick = woke_for_work;
    if (!woke_for_work)
    {
        pollfd p[2] = {{m.qp.event_fd(), POLLIN, 0}, {m.wake_fd[0], POLLIN, 0}};
        const int ms = static_cast<int>(std::max<std::uint64_t>(1, (timeout_us + 999) / 1000)); // poll() has a resolution of 1 ms
        const int rc = ::poll(p, 2, ms);
        m.ev_sleeping.store(false, std::memory_order_seq_cst);
        if (rc < 0 && errno != EINTR && counters)
        {
            std::lock_guard<std::mutex> lock(m.mutex);
            ++m.st.event_errors;
        }
        if (rc > 0 && (p[1].revents & POLLIN))
        {
            char buf[64];
            while (::read(m.wake_fd[0], buf, sizeof buf) > 0)
            {
            }
            kick = true;
        }
        if (rc > 0 && (p[0].revents & (POLLERR | POLLHUP | POLLNVAL)))
        {
            // A descriptor that reports an error would end every later wait at once, a spin that no counter would show: count it, stop using events on this link (the thread falls back to the timed sleep)
            m.ev_broken.store(true, std::memory_order_release);
            if (counters)
            {
                std::lock_guard<std::mutex> lock(m.mutex);
                ++m.st.event_errors;
            }
        }
        if (rc > 0 && (p[0].revents & (POLLIN | POLLERR | POLLHUP)))
        {
            std::lock_guard<std::mutex> lock(m.mutex);
            for (int i = 0; i < 64; ++i)
            {
                const int e = m.qp.take_event();
                if (e == 0)
                {
                    cq = true;
                    if (counters) ++m.st.events_taken;
                    continue;
                }
                if (e != EAGAIN && counters) ++m.st.event_errors;
                break;
            }
            if (cq) m.ev_armed = false; // the arm was used up
        }
    }
    else
        m.ev_sleeping.store(false, std::memory_order_seq_cst);
    {
        std::lock_guard<std::mutex> lock(m.mutex);
        m.work_seen = m.work;
        if (counters)
        {
            ++m.st.event_waits;
            m.st.event_wait_ns += tick() - t0;
            if (cq) ++m.st.event_wakeups_cq;
            else if (kick) ++m.st.event_wakeups_kick;
            else
            {
                ++m.st.event_timeouts;
                m.ev_after_timeout = true;
            }
            if (cq) m.ev_after_event = true;
        }
    }
}

bool VerbsLink::progress(std::uint64_t now_ms)
{
    Impl &m = *impl_;
    bool any;
    {
        const std::uint64_t entered = m.cfg.poll_counters ? tick() : 0;
        std::lock_guard<std::mutex> lock(m.mutex);
        const std::uint64_t locked = m.cfg.poll_counters ? tick() : 0;
        const std::uint64_t wcs0 = m.st.send_wcs + m.st.recv_wcs, swcs0 = m.st.send_wcs, rwcs0 = m.st.recv_wcs;
        any = m.progress(now_ms);
        if (m.cfg.poll_counters)
        {
            const bool reaped = m.st.send_wcs + m.st.recv_wcs > wcs0;
            if (reaped && !m.prev_pass_reaped && m.prev_pass_start_ns != 0)
            {
                const std::uint64_t gap = locked - m.prev_pass_start_ns;
                ++m.st.detect_passes;
                m.st.detect_gap_ns += gap;
                if (m.st.send_wcs > swcs0) { ++m.st.detect_send_passes; m.st.detect_send_gap_ns += gap; }
                if (m.st.recv_wcs > rwcs0) { ++m.st.detect_recv_passes; m.st.detect_recv_gap_ns += gap; }
                if (m.idle_by_timer)
                {
                    ++m.st.detect_timer_passes;
                    m.st.detect_timer_gap_ns += gap;
                }
            }
            m.prev_pass_reaped = reaped;
            m.prev_pass_start_ns = locked;
            m.idle_by_timer = false;
            if (m.ev_after_timeout && reaped)
            {
                ++m.st.event_timeouts_with_work;
                if (m.st.send_wcs > swcs0) ++m.st.event_timeout_send_work;
                if (m.st.recv_wcs > rwcs0) ++m.st.event_timeout_recv_work;
            }
            if (m.ev_after_event && !reaped) ++m.st.event_spurious;
            if (m.ev_after_event && reaped)
            {
                if (m.st.send_wcs > swcs0) ++m.st.event_cq_send_work;
                if (m.st.recv_wcs > rwcs0) ++m.st.event_cq_recv_work;
            }
            m.ev_after_timeout = m.ev_after_event = false;
            ++m.st.polls;
            if (!any) ++m.st.empty_polls;
            m.st.progress_lock_wait_ns += locked - entered;
            const std::uint64_t spent = tick() - locked;
            if (any)
            {
                ++m.st.busy_passes;
                m.st.busy_pass_ns += spent;
            }
            else
                m.st.empty_pass_ns += spent;
        }
        if (m.notify)
        {
            m.notify = false;
            if (m.cfg.poll_counters) m.last_notify_ns = tick();
            m.cv.notify_all();
        }
    }
    return any;
}

bool VerbsLink::leased() const { return impl_->leased_mode(); }

std::uint16_t VerbsLink::channel_count() const
{
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return static_cast<std::uint16_t>(impl_->channels.size());
}

LinkErr VerbsLink::lease_open(std::uint16_t first, std::uint16_t second)
{
    Impl &m = *impl_;
    std::lock_guard<std::mutex> lock(m.mutex);
    if (!m.leased_mode() || first == second || first >= m.channels.size() || second >= m.channels.size()) return LinkErr::InvalidArgument;
    if (m.state != Impl::State::Active) return LinkErr::Closed;
    Impl::Channel &a = m.channels[first], &b = m.channels[second];
    if (a.phase != ChannelPhase::Free || b.phase != ChannelPhase::Free) return LinkErr::ResourceExhausted;
    a.phase = b.phase = ChannelPhase::Active;
    return LinkErr::Ok;
}

bool VerbsLink::channels_free(std::uint16_t first, std::uint16_t second) const
{
    std::lock_guard<std::mutex> lock(impl_->mutex);
    const Impl &m = *impl_;
    return m.leased_mode() && first < m.channels.size() && second < m.channels.size() && m.channels[first].phase == ChannelPhase::Free &&
           m.channels[second].phase == ChannelPhase::Free;
}

bool VerbsLink::wait_channels_free(std::uint16_t first, std::uint16_t second, std::uint64_t timeout_ms)
{
    Impl &m = *impl_;
    std::unique_lock<std::mutex> lock(m.mutex);
    if (!m.leased_mode() || first >= m.channels.size() || second >= m.channels.size()) return false;
    return m.cv.wait_for(lock, std::chrono::milliseconds(timeout_ms), [&] {
        return m.state != Impl::State::Active ||
               (m.channels[first].phase == ChannelPhase::Free && m.channels[second].phase == ChannelPhase::Free);
    }) && m.state == Impl::State::Active;
}

void VerbsLink::channel_close(std::uint16_t channel, bool abort, LinkErr code, const std::string &reason)
{
    Impl &m = *impl_;
    std::lock_guard<std::mutex> lock(m.mutex);
    if (!m.leased_mode() || channel >= m.channels.size()) return;
    Impl::Channel &ch = m.channels[channel];
    if (ch.phase != ChannelPhase::Active || ch.local_closed || m.state == Impl::State::Failed || m.state == Impl::State::Closed) return;
    if (abort)
        m.close_local(channel, LeaseCtlKind::Abort, code, LinkErr::LocalAbort, "aborted: " + reason);
    else
    {
        ch.drain_close = true;
        ch.drain_deadline = m.now + m.cfg.shutdown_timeout_ms;
        m.kick();
    }
    m.cv.notify_all();
}

void VerbsLink::channel_release(std::uint16_t channel, bool quarantine)
{
    Impl &m = *impl_;
    std::lock_guard<std::mutex> lock(m.mutex);
    if (!m.leased_mode() || channel >= m.channels.size()) return;
    Impl::Channel &ch = m.channels[channel];
    if (ch.phase != ChannelPhase::Active) return;
    ch.released = true;
    ch.quarantine = ch.quarantine || quarantine;
    // A clean close that is still draining finishes by itself; anything else that was not closed is an abort.
    if (m.state == Impl::State::Active && !ch.local_closed && !ch.drain_close)
        m.close_local(channel, LeaseCtlKind::Abort, LinkErr::LocalAbort, LinkErr::LocalAbort, "aborted: lease released");
    m.maybe_retire(channel);
    m.kick();
    m.cv.notify_all();
}

ChannelInfo VerbsLink::channel_info(std::uint16_t channel) const
{
    std::lock_guard<std::mutex> lock(impl_->mutex);
    ChannelInfo i;
    if (channel >= impl_->channels.size()) return i;
    const Impl::Channel &ch = impl_->channels[channel];
    i.phase = ch.phase;
    i.local_closed = ch.local_closed;
    i.peer_closed = ch.peer_closed;
    i.released = ch.released;
    i.epoch = ch.epoch;
    i.send_queue = ch.sendq.size();
    i.recv_queue = ch.recvq.size();
    i.sent_total = ch.sent_total;
    i.received_total = ch.received_total;
    i.granted_total = ch.granted_total;
    i.advertised_window = ch.advertised_window;
    i.peer_window = ch.peer_window;
    return i;
}

bool VerbsLink::take_events(std::vector<LinkEvent> &out)
{
    Impl &m = *impl_;
    if (!m.events_pending.load(std::memory_order_acquire)) return false;
    std::lock_guard<std::mutex> lock(m.mutex);
    m.events_pending.store(false, std::memory_order_release);
    if (m.events.empty()) return false;
    for (auto &e : m.events) out.push_back(std::move(e));
    m.events.clear();
    return true;
}

void VerbsLink::fail_external(const std::string &reason)
{
    Impl &m = *impl_;
    std::lock_guard<std::mutex> lock(m.mutex);
    m.fail(LinkErr::LocalAbort, "aborted: " + reason, true);
    if (m.abort_held && m.state == Impl::State::Failed) m.send_abort(LinkErr::LocalAbort, "aborted: " + reason);
    m.kick();
    m.notify = false;
    m.cv.notify_all();
}

void VerbsLink::close(std::uint64_t now_ms)
{
    Impl &m = *impl_;
    std::lock_guard<std::mutex> lock(m.mutex);
    m.now = now_ms;
    m.kick();
    if (m.state == Impl::State::Active)
    {
        m.state = Impl::State::Closing;
        m.close_deadline = now_ms + m.cfg.shutdown_timeout_ms;
    }
    else if (m.state == Impl::State::Failed)
    {
        if (m.posted_send_count == 0)
            m.finish_closed();
        else
        {
            m.close_after_drain = true; // BCCL-7K: wait (bounded) for the posted sends instead of flushing them
            m.close_deadline = now_ms + m.cfg.shutdown_timeout_ms;
        }
        m.cv.notify_all();
    }
}

bool VerbsLink::closed() const
{
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->state == Impl::State::Closed;
}
bool VerbsLink::failed() const
{
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->failure != LinkErr::Ok;
}
LinkErr VerbsLink::failure() const
{
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->failure;
}
std::string VerbsLink::failure_message() const
{
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->failure_msg;
}
CreditLedger VerbsLink::ledger() const
{
    std::lock_guard<std::mutex> lock(impl_->mutex);
    const Impl &m = *impl_;
    CreditLedger l;
    l.limit = m.neg.peer_data_credits;
    l.sent = m.data_sent;
    l.peer_returned = m.data_peer_ret;
    l.processed = m.data_processed;
    l.advertised = m.data_adv;
    l.ctl_sent = m.ctl_sent;
    l.ctl_peer_acked = m.ctl_peer_ack;
    l.ctl_processed = m.ctl_processed;
    l.ctl_advertised = m.ctl_adv;
    return l;
}
bool VerbsLink::poll_counters() const { return impl_->cfg.poll_counters; }
std::uint32_t VerbsLink::poll_timer_slack_ns() const { return impl_->cfg.poll_timer_slack_ns; }
const std::vector<int> &VerbsLink::poll_cpus() const { return impl_->cfg.poll_cpus; }
LinkConfig::IdlePolicy VerbsLink::idle_policy() const { return impl_->cfg.idle_policy; }
std::uint32_t VerbsLink::spin_budget_us() const { return impl_->cfg.spin_budget_us; }
void VerbsLink::note_spin(std::uint64_t passes, std::uint64_t ns)
{
    Impl &m = *impl_;
    if (!m.cfg.poll_counters) return;
    std::lock_guard<std::mutex> lock(m.mutex);
    ++m.st.spin_episodes;
    m.st.spin_passes += passes;
    m.st.spin_ns += ns;
}
bool VerbsLink::combined_framed_recv() const { return impl_->cfg.combined_framed_recv; }
std::size_t VerbsLink::coalesce_framed_limit() const
{
    const std::size_t want = impl_->cfg.coalesce_framed_max;
    if (want == 0) return 0;
    return std::min<std::size_t>({want, kMaxCoalescedFramedBytes, static_cast<std::size_t>(impl_->cfg.slot_bytes) - kLinkHeaderBytes});
}

LinkStats VerbsLink::stats() const
{
    std::lock_guard<std::mutex> lock(impl_->mutex);
    LinkStats s = impl_->st;
    s.free_send_slots = static_cast<std::uint32_t>(impl_->free_send.size());
    s.quarantined_send_slots = impl_->quarantined();
    s.posted_recv_slots = impl_->posted_recv_count;
    if (impl_->leased_mode())
        for (const auto &ch : impl_->channels) s.segments_per_channel.push_back(ch.segments_sent);
    return s;
}
bool VerbsLink::pools_quiescent() const
{
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->posted_send_count == 0 && impl_->posted_recv_count == 0;
}
std::uint32_t VerbsLink::quarantined_send_slots() const
{
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->quarantined();
}

} // namespace boltccl::detail::verbs
