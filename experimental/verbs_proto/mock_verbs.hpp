#pragma once

// Deterministic in-process fabric implementing VerbsQp with UC semantics and fault injection. Assumptions encoded here (each is a
// statement about UC that must be confirmed against the BoltDMA capability contract before any real transport relies on it):
//  * a SEND for which the peer has no receive posted is silently dropped (counted in dropped_no_recv);
//  * (BoltDMA contract) a RECV only accepts a message with exactly ceil(recv_len/4096) frames; a different bucket or a larger message
//    is LocLenErr and the QP goes to Err (strict_buckets, default on); zero-length SEND is refused;
//  * a SEND larger than the posted receive buffer produces a LocLenErr receive completion and moves the receiving QP to Err;
//  * messages on one QP are delivered in order, but any message may be lost without error (UC is unreliable);
//  * a Send completion is local only: it is generated whether or not the message is delivered, including when the peer is gone;
//  * on QP error every posted receive is flushed with WrFlushErr; post_send on an Err QP fails.

#include "verbs_iface.hpp"

#include <atomic>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <set>
#include <vector>

namespace tbccl::experimental::vproto
{

class MockFabric;

struct FabricStats
{
    std::uint64_t delivered = 0;
    std::uint64_t dropped_injected = 0;
    std::uint64_t dropped_no_recv = 0;
    std::uint64_t dropped_dead_peer = 0;
    std::uint64_t len_errors = 0;
};

class MockQp final : public VerbsQp
{
public:
    int post_send(std::uint64_t wr_id, const void *data, std::size_t bytes) override;
    int post_recv(std::uint64_t wr_id, void *data, std::size_t bytes) override;
    int poll_cq(Wc *out, int max) override;
    QpState state() const override;
    void modify_to_error() override;
    QpCaps caps() const override { return caps_; }

    // Fault injection on this QP's transmit side (all affect only messages posted after the call).
    void drop_next_tx(unsigned count);
    void corrupt_next_tx(std::size_t byte_offset, std::uint8_t xor_mask);
    void set_cqe_delay(std::uint64_t ticks); // extra ticks before any completion of this QP becomes visible
    // The remote side vanishes without any notification: later messages to it are dropped, sends here still complete locally.
    void kill_peer_silently();
    // Inject raw bytes as if the peer had sent them (malformed-message tests).
    void inject_incoming(std::vector<std::uint8_t> bytes);

    std::size_t posted_recvs() const;
    std::size_t outstanding_sends() const;

private:
    friend class MockFabric;
    struct RecvWr
    {
        std::uint64_t id;
        std::uint8_t *ptr;
        std::size_t len;
    };
    struct Cqe
    {
        std::uint64_t ready_tick;
        Wc wc;
    };
    struct Incoming
    {
        std::uint64_t deliver_tick;
        std::vector<std::uint8_t> bytes;
    };

    MockQp(MockFabric &fabric, QpCaps caps) : fabric_(fabric), caps_(caps) {}
    void to_error_locked();

    MockFabric &fabric_;
    QpCaps caps_;
    MockQp *peer_ = nullptr;
    QpState state_ = QpState::Rts;
    std::deque<RecvWr> recvq_;
    std::deque<Cqe> cq_;
    std::deque<Incoming> incoming_;
    std::size_t sends_outstanding_ = 0; // posted, completion not yet polled
    unsigned drop_tx_ = 0;
    bool corrupt_pending_ = false;
    std::size_t corrupt_offset_ = 0;
    std::uint8_t corrupt_mask_ = 0;
    std::uint64_t cqe_delay_ = 0;
    bool peer_dead_ = false; // messages sent TO this qp's peer are dropped
    bool self_dead_ = false;  // messages arriving here are dropped
};

class MockFabric final : public MrRegistry
{
public:
    explicit MockFabric(std::uint64_t latency_ticks = 1, std::size_t max_regions = 64, bool strict_buckets = true)
        : latency_(latency_ticks), max_regions_(max_regions), strict_buckets_(strict_buckets) {}
    // Two connected QPs (UC, already in RTS).
    std::pair<MockQp *, MockQp *> make_pair(QpCaps caps = QpCaps());
    // Advance logical time by one tick and deliver due messages.
    void step();
    std::uint64_t now() const { return now_.load(); }
    FabricStats stats() const;

    // Registered-memory model shared by both endpoints (one registry is enough for the prototype).
    bool register_region(void *base, std::size_t bytes) override;
    void unregister_region(void *base) override;
    std::size_t region_count() const;

private:
    friend class MockQp;
    bool covered_locked(const void *p, std::size_t n) const;
    void deliver_locked(MockQp &dst, MockQp::Incoming &msg);

    mutable std::mutex mutex_;
    std::atomic<std::uint64_t> now_{0};
    std::uint64_t latency_;
    std::size_t max_regions_;
    bool strict_buckets_;
    std::vector<std::unique_ptr<MockQp>> qps_;
    std::vector<std::pair<std::uint8_t *, std::size_t>> regions_;
    FabricStats stats_;
};

} // namespace tbccl::experimental::vproto
