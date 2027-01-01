#pragma once

// Experimental (BCCL-1) protocol endpoint: ONE physical UC QP multiplexing several logical channels, with explicit receiver readiness,
// receiver credits, segmentation/reassembly, sequence numbers, bounded shutdown and communicator-style fatal error propagation.
// Single-threaded state machine core (progress() is the only place completions are polled and the only place messages are posted);
// the public methods are mutex-guarded so a producer thread and a progress thread may use one endpoint.
//
// Design rules (see the BCCL-1 architecture documents):
//  * a logical message is posted only after the receiver announced a buffer for it (Ready), so received segments always land directly in
//    their destination and a registered receive slot is never held by a slow consumer: no cross-channel head-of-line blocking;
//  * receive slots: recv_data_slots (credit limited) + recv_ctl_slots (Credit/Abort/Goodbye, bounded by construction, see Config);
//  * a Send Work completes when the local send completions of all its segments were polled: it does NOT mean the peer got the data;
//  * any protocol or transport failure is fatal for the whole endpoint (all channels), mirroring a communicator failure; there is no
//    replay, no retransmission and no fallback to another transport.

#include "verbs_iface.hpp"
#include "vproto_wire.hpp"

#include <atomic>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace tbccl::experimental::vproto
{

enum class Err : int
{
    Ok = 0,
    InvalidArgument,
    ResourceExhausted, // a submission was rejected (bounded queue full); does not fail the endpoint
    Closed,            // submission after close()/failure
    Cancelled,
    CancelledMidTransfer, // cancel of an operation with wire effect: the endpoint fails
    ProtocolViolation,    // malformed or unexpected message
    MessageLoss,          // sequence gap: UC dropped a message
    CreditViolation,
    Truncated, // message larger than the receiver's announced buffer
    PeerTimeout,
    PeerAborted,
    PeerClosed,
    LocalFailure, // QP/CQ error or post failure
    ShutdownTimeout,
};
const char *err_name(Err e) noexcept;

enum class OpStatus : int
{
    Pending = 0,
    Done,
    Failed,
    Cancelled,
};

// The completion handle (the analogue of tbccl::Work).
class Op
{
public:
    OpStatus status() const noexcept { return static_cast<OpStatus>(status_.load(std::memory_order_acquire)); }
    bool terminal() const noexcept { return status() != OpStatus::Pending; }
    Err err() const noexcept { return status() == OpStatus::Pending ? Err::Ok : err_; }
    const std::string &message() const noexcept { return message_; } // valid once terminal
    std::size_t bytes() const noexcept { return bytes_; }

private:
    friend class Endpoint;
    void finish(OpStatus st, Err e, std::string msg, std::size_t bytes)
    {
        err_ = e;
        message_ = std::move(msg);
        bytes_ = bytes;
        status_.store(static_cast<int>(st), std::memory_order_release);
    }
    std::atomic<int> status_{0};
    Err err_ = Err::Ok;
    std::string message_;
    std::size_t bytes_ = 0;
    std::uint16_t channel_ = 0;
    bool is_send_ = false;
};

struct Config
{
    std::uint16_t channels = 4;
    std::uint32_t slot_bytes = 4096;      // registered receive/send slot: header + payload
    std::uint32_t recv_data_slots = 16;   // credits granted to the peer
    std::uint32_t credit_threshold = 4;   // return credits explicitly once this many are owed
    std::uint32_t send_slots = 8;         // registered send slots (= max outstanding send WRs); one is reserved for control
    std::uint32_t max_pending_ops = 64;   // per channel and direction
    std::uint32_t max_message_bytes = 1u << 30;
    std::uint64_t heartbeat_interval = 50; // logical ticks; 0 disables
    std::uint64_t peer_timeout = 500;      // ticks without any received message while heartbeats are enabled; 0 disables
    std::uint64_t shutdown_timeout = 200;
    // Control slots: every Credit message returns >= credit_threshold credits, so the number of Credit messages that can be in
    // flight toward a peer that has not yet processed any is bounded by (recv_data_slots / credit_threshold) + 1; two more for Abort and
    // Goodbye and one slack.
    std::uint32_t recv_ctl_slots() const { return (recv_data_slots + credit_threshold - 1) / credit_threshold + 3; }
};

// Exchanged out of band during bootstrap (over the existing TCP control connection) BEFORE either side posts its first SEND, after both
// sides reached RTR with all receives posted: UC has no connection acknowledgement and a SEND without a posted receive is lost.
struct Params
{
    std::uint32_t wire_version = kWireVersion;
    std::uint16_t channels = 0;
    std::uint32_t slot_bytes = 0;
    std::uint32_t recv_data_slots = 0;
    std::uint32_t recv_ctl_slots = 0;
};
Params local_params(const Config &c);

struct Negotiated
{
    std::uint16_t channels = 0;       // min of both sides
    std::uint32_t max_payload = 0;    // peer's slot_bytes - header
    std::uint32_t initial_credits = 0; // peer's recv_data_slots
};
bool negotiate(const Params &local, const Params &remote, Negotiated &out, std::string &why);

struct Stats
{
    std::uint64_t msgs_sent = 0, msgs_received = 0, data_segments_sent = 0, credit_msgs_sent = 0, ready_sent = 0, heartbeats_sent = 0;
    std::uint64_t credit_stalls = 0; // passes in which a data-class message was ready but no credit was available
    std::uint32_t credits = 0, owed = 0, free_send_slots = 0;
    std::uint32_t max_unreturned_peak = 0;
};

class Endpoint
{
public:
    // Registers its slot pools with `mr` and posts all receives. Throws std::runtime_error when a resource limit makes that impossible.
    Endpoint(VerbsQp &qp, MrRegistry &mr, const Config &cfg, const Negotiated &neg);
    ~Endpoint();
    Endpoint(const Endpoint &) = delete;
    Endpoint &operator=(const Endpoint &) = delete;

    // Submission never blocks. `data` must stay valid until the Op is terminal. Returns Err::Ok and sets `out`, or a rejection that
    // does not fail the endpoint.
    Err post_send(std::uint16_t channel, const void *data, std::size_t bytes, std::shared_ptr<Op> &out);
    Err post_recv(std::uint16_t channel, void *data, std::size_t capacity, std::shared_ptr<Op> &out);
    // Cancels an operation that has had no wire effect. An operation with wire effect cannot be withdrawn without desynchronising the
    // peer: the endpoint fails with CancelledMidTransfer and false is returned.
    bool cancel(const std::shared_ptr<Op> &op);

    // Drive the state machine: poll completions, emit messages, run timers. Returns true if anything happened.
    bool progress(std::uint64_t now);

    // Begin orderly shutdown; finishes (closed() == true) within shutdown_timeout ticks whatever the peer does.
    void close(std::uint64_t now);
    // Move the QP to the error state and release posted work (idempotent).
    void abandon();

    bool closed() const;
    bool failed() const;
    Err failure() const;
    std::string failure_message() const;
    Stats stats() const;

private:
    struct SendCtx
    {
        std::shared_ptr<Op> op;
        std::uint32_t pending_cqes = 0;
        bool all_posted = false;
        std::size_t len = 0;
    };
    struct SendOp
    {
        std::shared_ptr<Op> op;
        const std::uint8_t *ptr = nullptr;
        std::size_t len = 0;
        std::size_t offset = 0;
        bool started = false;
        std::uint32_t msg_id = 0;
        std::shared_ptr<SendCtx> ctx;
    };
    struct RecvOp
    {
        std::shared_ptr<Op> op;
        std::uint8_t *ptr = nullptr;
        std::size_t cap = 0;
        bool ready_sent = false;
        std::uint32_t msg_id = 0;
        std::size_t received = 0;
        bool have_total = false;
        std::size_t total = 0;
    };
    struct Grant
    {
        std::uint32_t msg_id;
        std::uint32_t cap;
    };
    struct Channel
    {
        std::deque<SendOp> sendq;
        std::deque<RecvOp> recvq;
        std::deque<Grant> grants;
        std::uint32_t next_send_id = 0;   // id of the next message this side starts sending
        std::uint32_t next_ready_id = 0;  // id assigned to the next Ready this side emits
        std::uint32_t next_grant_id = 0;  // id expected on the next received Ready
    };
    enum class State
    {
        Active,
        Closing,
        Closed,
        Failed,
    };

    std::uint8_t *send_slot(std::uint32_t i) { return send_pool_.data() + std::size_t(i) * cfg_.slot_bytes; }
    std::uint8_t *recv_slot(std::uint32_t i) { return recv_pool_.data() + std::size_t(i) * cfg_.slot_bytes; }
    static std::uint64_t wr_send(std::uint32_t slot) { return (std::uint64_t(1) << 32) | slot; }
    static std::uint64_t wr_recv(std::uint32_t slot) { return (std::uint64_t(2) << 32) | slot; }

    bool can_send_data_class() const { return credits_ > 0 && free_send_.size() > 1; }
    bool can_send_control() const { return !free_send_.empty(); }
    bool emit(Header h, const void *payload, std::size_t payload_len, std::shared_ptr<SendCtx> ctx, std::uint64_t now);
    void on_recv_cqe(std::uint32_t slot, std::uint32_t byte_len, std::uint64_t now);
    void on_send_cqe(std::uint32_t slot);
    void handle_message(const Header &h, const std::uint8_t *payload);
    void fail(Err e, const std::string &msg, bool notify_peer);
    void fail_all_ops(Err e, const std::string &msg);
    void finish_closed();
    bool drained() const;
    bool ops_pending() const; // an operation that still needs the peer (queued sends / posted receives)
    bool emit_pass(std::uint64_t now);
    Err post_common(std::uint16_t channel, std::size_t bytes, bool send, const void *data);

    mutable std::mutex mutex_;
    VerbsQp &qp_;
    MrRegistry &mr_;
    Config cfg_;
    Negotiated neg_;
    State state_ = State::Active;
    Err failure_ = Err::Ok;
    std::string failure_msg_;

    std::vector<std::uint8_t> send_pool_, recv_pool_;
    std::vector<std::uint32_t> free_send_;
    std::vector<std::shared_ptr<SendCtx>> slot_ctx_;
    std::uint32_t recv_slots_total_ = 0;

    std::vector<Channel> channels_;
    std::size_t rr_ = 0;

    std::uint32_t credits_ = 0; // data-class messages this side may still send
    std::uint32_t owed_ = 0;    // data-class messages received and reposted, not yet returned to the peer
    std::uint32_t tx_seq_ = 0, rx_seq_ = 0;
    std::uint64_t last_tx_ = 0, last_rx_ = 0, now_ = 0, close_deadline_ = 0;
    bool timers_started_ = false;
    bool goodbye_sent_ = false, peer_goodbye_ = false, abort_sent_ = false;
    Stats stats_;
};

} // namespace tbccl::experimental::vproto
