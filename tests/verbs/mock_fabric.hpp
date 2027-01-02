#pragma once

// Deterministic asynchronous mock Verbs fabric for the VerbsLink tests. Behaviours follow the BoltDMA capability contract (draft):
// UC, one-frame receive bucket, silent drop without a posted receive, local-only send completion, flush on QP error, in-order
// completions per queue, zero-length SEND refused. Fault injection covers lost/duplicated/misassociated/withheld completions, lost and
// corrupted messages, silent peer death. Send buffers are read when the message is delivered (not when posted), so a link that recycles a
// send slot before its completion corrupts what the peer receives.

#include "../../src/transport/verbs/verbs_api.hpp"

#include <atomic>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <random>
#include <vector>

namespace verbs_test
{
using namespace boltccl::detail::verbs;

class TestFabric;

struct FabricStats
{
    std::uint64_t delivered = 0, dropped_injected = 0, dropped_no_recv = 0, dropped_dead_peer = 0, len_errors = 0;
};

class TestQp final : public QueuePair
{
public:
    int post_send(std::uint64_t wr_id, const void *data, std::size_t bytes) override;
    int post_recv(std::uint64_t wr_id, void *data, std::size_t bytes) override;
    int poll(WorkCompletion *out, int max) override;
    bool in_error() const override;
    void move_to_error() override;
    QueuePairCaps caps() const override { return caps_; }
    ~TestQp() override;

    // Completion events (BCCL-6D): a descriptor written when the armed CQ has a visible entry; the arm is one-shot. With report_unread false an arm ignores entries that were already
    // visible when it was made (the worst case a provider may be): only the link's pass after the arm finds them.
    int event_fd() const override;
    int arm_events() override;
    int take_event() override;
    void set_events_report_unread(bool on);
    void set_arm_failure(int error); // arm_events() fails with this error number
    void set_events_broken(); // the descriptor of the events reports a hang-up, as a descriptor the provider cannot use may
    std::uint64_t events_fired() const;

    // message faults (transmit side of this QP)
    void drop_next_tx(unsigned n);
    void corrupt_next_tx(std::size_t offset, std::uint8_t mask);
    void kill_peer_silently();
    void inject_incoming(std::vector<std::uint8_t> bytes);
    // completion faults (this QP's CQ)
    void drop_next_send_cqe(unsigned n);       // missing completion
    void duplicate_next_send_cqe(unsigned n);  // the same completion delivered twice
    void misassociate_next_send_cqe(std::uint64_t xor_mask); // wrong work-request id
    void drop_next_recv_cqe(unsigned n);
    void duplicate_next_recv_cqe(unsigned n);
    void misassociate_next_recv_cqe(std::uint64_t xor_mask);
    void set_cqe_delay(std::uint64_t ticks);
    void set_random_cqe_delay(std::uint64_t max_ticks, std::uint32_t seed); // per-completion, order within a kind preserved
    void set_reorder_send_completions(std::uint32_t seed); // send completions become visible in a shuffled order
    void hold_completions(bool hold, bool sends = true, bool recvs = true);   // withhold until released
    void set_garbage_error_opcode(); // failed completions carry the wrong opcode, as Verbs allows
    void set_poll_error(int err);    // every later poll() returns -err (a revoked device)

    std::size_t posted_recvs() const;
    std::size_t outstanding_sends() const;
    // Every post_recv / post_send call ever made on this QP, accepted or not (BCCL-7I: a refused admission must make none).
    void set_depth_evidence(std::uint32_t unit_frames, std::uint32_t req_s, std::uint32_t req_r, std::uint32_t grant_s, std::uint32_t grant_r); // the raw depth evidence caps() reports
    void set_rx_ring(std::uint32_t descriptors); // what caps() reports as the receive ring of this endpoint
    std::size_t recv_post_calls() const;
    std::size_t send_post_calls() const;

private:
    friend class TestFabric;
    struct RecvWr
    {
        std::uint64_t id;
        std::uint8_t *ptr;
        std::size_t len;
    };
    struct Cqe
    {
        std::uint64_t ready;
        WorkCompletion wc;
    };
    struct Incoming
    {
        std::uint64_t deliver;
        const std::uint8_t *src = nullptr; // read at delivery time
        std::size_t len = 0;
        std::vector<std::uint8_t> bytes; // raw injected / corrupted
        bool use_bytes = false;
        bool corrupt = false;
        std::size_t corrupt_off = 0;
        std::uint8_t corrupt_mask = 0;
    };
    TestQp(TestFabric &f, QueuePairCaps c) : fabric_(f), caps_(c) {}
    void push_cqe_locked(const WorkCompletion &wc);
    void to_error_locked();

    TestFabric &fabric_;
    QueuePairCaps caps_;
    TestQp *peer_ = nullptr;
    bool error_ = false;
    std::deque<RecvWr> recvq_;
    std::deque<Cqe> cq_;
    std::deque<Incoming> incoming_;
    std::size_t sends_outstanding_ = 0;
    std::size_t recv_post_calls_ = 0, send_post_calls_ = 0;
    unsigned drop_tx_ = 0;
    bool corrupt_pending_ = false;
    std::size_t corrupt_off_ = 0;
    std::uint8_t corrupt_mask_ = 0;
    bool peer_dead_ = false, self_dead_ = false;
    unsigned drop_scq_ = 0, dup_scq_ = 0, drop_rcq_ = 0, dup_rcq_ = 0;
    bool misassoc_s_ = false, misassoc_r_ = false;
    std::uint64_t misassoc_s_mask_ = 0, misassoc_r_mask_ = 0;
    std::uint64_t cqe_delay_ = 0, rand_max_ = 0;
    std::mt19937 rng_{1};
    std::uint64_t last_ready_send_ = 0, last_ready_recv_ = 0;
    bool hold_s_ = false, hold_r_ = false;
    bool reorder_s_ = false;
    bool garbage_opcode_ = false;
    int poll_error_ = 0;
    mutable int ev_pipe_[2] = {-1, -1};
    mutable int ev_broken_fd_ = -1;
    bool broken_ = false;
    int arm_error_ = 0;
    bool armed_ = false, report_unread_ = true;
    std::uint64_t arm_tick_ = 0, fired_ = 0; // an entry made visible after the arm's tick (ready > arm_tick_) fires it; entries visible at the arm are the link's to find
    void ensure_pipe_locked() const;
    bool visible_after_arm_locked(std::uint64_t now) const;
};

class TestFabric final : public MemoryRegistry
{
public:
    explicit TestFabric(std::uint64_t latency = 1, std::size_t max_regions = 64) : latency_(latency), max_regions_(max_regions) {}
    std::pair<TestQp *, TestQp *> make_pair(QueuePairCaps caps = QueuePairCaps());
    void step();
    std::uint64_t now() const { return now_.load(); }
    FabricStats stats() const;
    bool register_region(void *base, std::size_t bytes) override;
    int unregister_region(void *base) override;
    // Test control: the next n unregistrations fail (EBUSY) and leave the region registered.
    void fail_unregister(int n) { std::lock_guard<std::mutex> lock(mutex_); fail_unregister_ = n; }
    int unregister_failures() const { std::lock_guard<std::mutex> lock(mutex_); return unregister_failures_; }
    std::size_t region_count() const;
    std::vector<std::pair<std::uint8_t *, std::size_t>> regions() const;

private:
    friend class TestQp;
    bool covered_locked(const void *p, std::size_t n) const;
    void deliver_locked(TestQp &dst, TestQp::Incoming &m);

    mutable std::mutex mutex_;
    std::atomic<std::uint64_t> now_{0};
    std::uint64_t latency_;
    std::size_t max_regions_;
    int fail_unregister_ = 0, unregister_failures_ = 0;
    std::vector<std::unique_ptr<TestQp>> qps_;
    std::vector<std::pair<std::uint8_t *, std::size_t>> regions_;
    FabricStats stats_;
};

} // namespace verbs_test
