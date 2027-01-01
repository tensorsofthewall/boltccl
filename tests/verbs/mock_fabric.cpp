#include "mock_fabric.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>

namespace verbs_test
{

#define LOCKED2(stmt) do { std::lock_guard<std::mutex> lock2(fabric_.mutex_); stmt; } while (0)

std::pair<TestQp *, TestQp *> TestFabric::make_pair(QueuePairCaps caps)
{
    std::lock_guard<std::mutex> lock(mutex_);
    qps_.emplace_back(new TestQp(*this, caps));
    qps_.emplace_back(new TestQp(*this, caps));
    TestQp *a = qps_[qps_.size() - 2].get(), *b = qps_[qps_.size() - 1].get();
    a->peer_ = b;
    b->peer_ = a;
    return {a, b};
}

bool TestFabric::register_region(void *base, std::size_t bytes)
{
    std::lock_guard<std::mutex> lock(mutex_);
    if (regions_.size() >= max_regions_) return false;
    regions_.emplace_back(static_cast<std::uint8_t *>(base), bytes);
    return true;
}

int TestFabric::unregister_region(void *base)
{
    std::lock_guard<std::mutex> lock(mutex_);
    if (fail_unregister_ > 0)
    {
        --fail_unregister_;
        ++unregister_failures_;
        return EBUSY;
    }
    regions_.erase(std::remove_if(regions_.begin(), regions_.end(), [&](const auto &r) { return r.first == base; }), regions_.end());
    return 0;
}

std::size_t TestFabric::region_count() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return regions_.size();
}

std::vector<std::pair<std::uint8_t *, std::size_t>> TestFabric::regions() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return regions_;
}

bool TestFabric::covered_locked(const void *p, std::size_t n) const
{
    const auto *b = static_cast<const std::uint8_t *>(p);
    for (const auto &r : regions_)
        if (b >= r.first && b + n <= r.first + r.second) return true;
    return false;
}

FabricStats TestFabric::stats() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return stats_;
}

void TestQp::push_cqe_locked(const WorkCompletion &wc)
{
    const bool send = wc.opcode == WcOpcode::Send;
    std::uint64_t ready = fabric_.now_.load() + cqe_delay_;
    if (rand_max_ > 0) ready += rng_() % (rand_max_ + 1);
    std::uint64_t &last = send ? last_ready_send_ : last_ready_recv_;
    if (!(send && reorder_s_))
    {
        ready = std::max(ready, last); // in-order within a kind
        last = ready;
    }
    unsigned &drop = send ? drop_scq_ : drop_rcq_;
    unsigned &dup = send ? dup_scq_ : dup_rcq_;
    bool &mis = send ? misassoc_s_ : misassoc_r_;
    const std::uint64_t mask = send ? misassoc_s_mask_ : misassoc_r_mask_;
    WorkCompletion w = wc;
    if (drop > 0)
    {
        --drop;
        return;
    }
    if (mis)
    {
        mis = false;
        w.wr_id ^= mask;
    }
    cq_.push_back({ready, w});
    if (dup > 0)
    {
        --dup;
        cq_.push_back({ready, w});
    }
}

TestQp::~TestQp()
{
    for (const int fd : ev_pipe_)
        if (fd >= 0) ::close(fd);
    if (ev_broken_fd_ >= 0) ::close(ev_broken_fd_);
}

void TestQp::set_arm_failure(int error)
{
    std::lock_guard<std::mutex> lock(fabric_.mutex_);
    arm_error_ = error;
}

void TestQp::set_events_broken()
{
    std::lock_guard<std::mutex> lock(fabric_.mutex_);
    broken_ = true;
}

void TestQp::ensure_pipe_locked() const
{
    if (ev_pipe_[0] >= 0) return;
    if (::pipe(ev_pipe_) != 0) return;
    for (const int fd : ev_pipe_) ::fcntl(fd, F_SETFL, ::fcntl(fd, F_GETFL, 0) | O_NONBLOCK);
}

int TestQp::event_fd() const
{
    std::lock_guard<std::mutex> lock(fabric_.mutex_);
    ensure_pipe_locked();
    if (broken_)
    {
        if (ev_broken_fd_ < 0)
        {
            int p[2];
            if (::pipe(p) == 0)
            {
                ::close(p[1]); // a read end with no writer: poll() reports POLLHUP at once and for ever
                ev_broken_fd_ = p[0];
            }
        }
        return ev_broken_fd_;
    }
    return ev_pipe_[0];
}

int TestQp::arm_events()
{
    std::lock_guard<std::mutex> lock(fabric_.mutex_);
    if (arm_error_ != 0) return arm_error_;
    ensure_pipe_locked();
    armed_ = true;
    arm_tick_ = report_unread_ ? 0 : fabric_.now_.load();
    return 0;
}

int TestQp::take_event()
{
    std::lock_guard<std::mutex> lock(fabric_.mutex_);
    char b;
    return ev_pipe_[0] >= 0 && ::read(ev_pipe_[0], &b, 1) == 1 ? 0 : EAGAIN;
}

void TestQp::set_events_report_unread(bool on) { LOCKED2(report_unread_ = on); }
std::uint64_t TestQp::events_fired() const
{
    std::lock_guard<std::mutex> lock(fabric_.mutex_);
    return fired_;
}

bool TestQp::visible_after_arm_locked(std::uint64_t now) const
{
    for (const auto &c : cq_)
        if (c.ready > arm_tick_ && c.ready <= now && !(c.wc.opcode == WcOpcode::Send ? hold_s_ : hold_r_)) return true;
    return false;
}

void TestQp::to_error_locked()
{
    if (error_) return;
    error_ = true;
    for (const auto &r : recvq_) push_cqe_locked(WorkCompletion{r.id, WcStatus::WrFlushErr, WcOpcode::Recv, 0});
    recvq_.clear();
    incoming_.clear();
}

void TestFabric::deliver_locked(TestQp &dst, TestQp::Incoming &m)
{
    if (dst.error_ || dst.self_dead_)
    {
        ++stats_.dropped_dead_peer;
        return;
    }
    std::vector<std::uint8_t> bytes;
    if (m.use_bytes)
        bytes = m.bytes;
    else
    {
        // Sender-side DMA read happens now: the sender must still own the buffer.
        bytes.assign(m.src, m.src + m.len);
        if (m.corrupt && m.corrupt_off < bytes.size()) bytes[m.corrupt_off] ^= m.corrupt_mask;
    }
    if (dst.recvq_.empty())
    {
        ++stats_.dropped_no_recv;
        return;
    }
    TestQp::RecvWr wr = dst.recvq_.front();
    dst.recvq_.pop_front();
    const std::size_t fb = kFrameBytes;
    const bool bucket_ok = (bytes.size() + fb - 1) / fb == (wr.len + fb - 1) / fb;
    if (bytes.size() > wr.len || !bucket_ok)
    {
        ++stats_.len_errors;
        dst.push_cqe_locked(WorkCompletion{wr.id, WcStatus::LocLenErr, WcOpcode::Recv, 0});
        dst.to_error_locked();
        return;
    }
    std::memcpy(wr.ptr, bytes.data(), bytes.size());
    ++stats_.delivered;
    dst.push_cqe_locked(WorkCompletion{wr.id, WcStatus::Success, WcOpcode::Recv, static_cast<std::uint32_t>(bytes.size())});
}

void TestFabric::step()
{
    std::lock_guard<std::mutex> lock(mutex_);
    const std::uint64_t t = ++now_;
    for (auto &q : qps_)
        while (!q->incoming_.empty() && q->incoming_.front().deliver <= t)
        {
            TestQp::Incoming m = std::move(q->incoming_.front());
            q->incoming_.pop_front();
            deliver_locked(*q, m);
        }
    // completion events: an armed queue with a visible entry (entries pushed after the arm only, unless the arm reports what was already there) writes its descriptor once
    for (auto &q : qps_)
        if (q->armed_ && q->ev_pipe_[1] >= 0 && q->visible_after_arm_locked(t))
        {
            q->armed_ = false;
            ++q->fired_;
            const char b = 1;
            (void)!::write(q->ev_pipe_[1], &b, 1);
        }
}

int TestQp::post_send(std::uint64_t wr_id, const void *data, std::size_t bytes)
{
    std::lock_guard<std::mutex> lock(fabric_.mutex_);
    ++send_post_calls_;
    if (error_) return EIO;
    if (bytes == 0) return EINVAL;
    if (bytes > caps_.max_msg_bytes) return EMSGSIZE;
    if (sends_outstanding_ >= caps_.max_send_wr) return ENOMEM;
    if (!fabric_.covered_locked(data, bytes)) return EINVAL;
    ++sends_outstanding_;
    const std::uint64_t now = fabric_.now_.load();
    Incoming m;
    m.deliver = now + fabric_.latency_;
    m.src = static_cast<const std::uint8_t *>(data);
    m.len = bytes;
    if (corrupt_pending_)
    {
        corrupt_pending_ = false;
        m.corrupt = true;
        m.corrupt_off = corrupt_off_;
        m.corrupt_mask = corrupt_mask_;
    }
    // The send completion exists once the data has been read (delivery time), never before.
    const std::uint64_t save_delay = cqe_delay_;
    cqe_delay_ += fabric_.latency_;
    push_cqe_locked(WorkCompletion{wr_id, WcStatus::Success, WcOpcode::Send, 0});
    cqe_delay_ = save_delay;
    if (drop_tx_ > 0 || peer_dead_)
    {
        // The DMA read still happens (the data left the host) but the peer never sees it: model as delivery to nowhere.
        if (drop_tx_ > 0)
        {
            --drop_tx_;
            ++fabric_.stats_.dropped_injected;
        }
        else
            ++fabric_.stats_.dropped_dead_peer;
        return 0;
    }
    peer_->incoming_.push_back(std::move(m));
    return 0;
}

int TestQp::post_recv(std::uint64_t wr_id, void *data, std::size_t bytes)
{
    std::lock_guard<std::mutex> lock(fabric_.mutex_);
    ++recv_post_calls_;
    if (recvq_.size() >= caps_.max_recv_wr) return ENOMEM;
    if (!fabric_.covered_locked(data, bytes)) return EINVAL;
    if (error_)
    {
        push_cqe_locked(WorkCompletion{wr_id, WcStatus::WrFlushErr, WcOpcode::Recv, 0});
        return 0;
    }
    recvq_.push_back({wr_id, static_cast<std::uint8_t *>(data), bytes});
    return 0;
}

int TestQp::poll(WorkCompletion *out, int max)
{
    std::lock_guard<std::mutex> lock(fabric_.mutex_);
    int n = 0;
    if (poll_error_ != 0) return -poll_error_;
    const std::uint64_t now = fabric_.now_.load();
    // Completions are released in queue order; a withheld kind blocks only itself (sends and receives are separate in-order streams).
    for (auto it = cq_.begin(); it != cq_.end() && n < max;)
    {
        const bool send = it->wc.opcode == WcOpcode::Send;
        if (send && reorder_s_)
        {
            if (it->ready > now || hold_s_)
            {
                ++it; // a later entry may be ready earlier
                continue;
            }
        }
        else if (it->ready > now || (send ? hold_s_ : hold_r_))
        {
            // keep per-kind order: skip every later entry of this kind
            const WcOpcode kind = it->wc.opcode;
            ++it;
            while (it != cq_.end() && it->wc.opcode == kind) ++it;
            continue;
        }
        out[n] = it->wc;
        if (garbage_opcode_ && out[n].status != WcStatus::Success) out[n].opcode = send ? WcOpcode::Recv : WcOpcode::Send;
        ++n;
        if (send && sends_outstanding_ > 0) --sends_outstanding_;
        it = cq_.erase(it);
    }
    return n;
}

bool TestQp::in_error() const
{
    std::lock_guard<std::mutex> lock(fabric_.mutex_);
    return error_;
}

void TestQp::move_to_error()
{
    std::lock_guard<std::mutex> lock(fabric_.mutex_);
    to_error_locked();
}

#define LOCKED(stmt)                                      \
    do                                                    \
    {                                                     \
        std::lock_guard<std::mutex> lock(fabric_.mutex_); \
        stmt;                                             \
    } while (0)

void TestQp::drop_next_tx(unsigned n) { LOCKED(drop_tx_ += n); }
void TestQp::corrupt_next_tx(std::size_t o, std::uint8_t m) { LOCKED((corrupt_pending_ = true, corrupt_off_ = o, corrupt_mask_ = m)); }
void TestQp::drop_next_send_cqe(unsigned n) { LOCKED(drop_scq_ += n); }
void TestQp::duplicate_next_send_cqe(unsigned n) { LOCKED(dup_scq_ += n); }
void TestQp::misassociate_next_send_cqe(std::uint64_t m) { LOCKED((misassoc_s_ = true, misassoc_s_mask_ = m)); }
void TestQp::drop_next_recv_cqe(unsigned n) { LOCKED(drop_rcq_ += n); }
void TestQp::duplicate_next_recv_cqe(unsigned n) { LOCKED(dup_rcq_ += n); }
void TestQp::misassociate_next_recv_cqe(std::uint64_t m) { LOCKED((misassoc_r_ = true, misassoc_r_mask_ = m)); }
void TestQp::set_reorder_send_completions(std::uint32_t seed) { LOCKED((reorder_s_ = true, rng_.seed(seed), rand_max_ = 12)); }
void TestQp::set_cqe_delay(std::uint64_t t) { LOCKED(cqe_delay_ = t); }
void TestQp::set_random_cqe_delay(std::uint64_t mx, std::uint32_t seed) { LOCKED((rand_max_ = mx, rng_.seed(seed))); }
void TestQp::hold_completions(bool hold, bool s, bool r)
{
    LOCKED((hold_s_ = hold && s, hold_r_ = hold && r));
}

void TestQp::set_garbage_error_opcode()
{
    LOCKED(garbage_opcode_ = true);
}

void TestQp::set_poll_error(int err)
{
    LOCKED(poll_error_ = err);
}

void TestQp::kill_peer_silently()
{
    std::lock_guard<std::mutex> lock(fabric_.mutex_);
    peer_dead_ = true;
    peer_->self_dead_ = true;
    peer_->peer_dead_ = true;
    peer_->incoming_.clear();
}

void TestQp::inject_incoming(std::vector<std::uint8_t> bytes)
{
    std::lock_guard<std::mutex> lock(fabric_.mutex_);
    Incoming m;
    m.deliver = fabric_.now_.load() + fabric_.latency_;
    m.use_bytes = true;
    m.bytes = std::move(bytes);
    incoming_.push_back(std::move(m));
}

std::size_t TestQp::posted_recvs() const
{
    std::lock_guard<std::mutex> lock(fabric_.mutex_);
    return recvq_.size();
}
void TestQp::set_depth_evidence(std::uint32_t unit_frames, std::uint32_t req_s, std::uint32_t req_r, std::uint32_t grant_s, std::uint32_t grant_r)
{
    std::lock_guard<std::mutex> lock(fabric_.mutex_);
    caps_.depth_unit_frames = unit_frames;
    caps_.requested_send_depth = req_s;
    caps_.requested_recv_depth = req_r;
    caps_.granted_send_depth = grant_s;
    caps_.granted_recv_depth = grant_r;
}
void TestQp::set_rx_ring(std::uint32_t descriptors)
{
    std::lock_guard<std::mutex> lock(fabric_.mutex_);
    caps_.rx_ring_descriptors = descriptors;
}
std::size_t TestQp::recv_post_calls() const
{
    std::lock_guard<std::mutex> lock(fabric_.mutex_);
    return recv_post_calls_;
}
std::size_t TestQp::send_post_calls() const
{
    std::lock_guard<std::mutex> lock(fabric_.mutex_);
    return send_post_calls_;
}
std::size_t TestQp::outstanding_sends() const
{
    std::lock_guard<std::mutex> lock(fabric_.mutex_);
    return sends_outstanding_;
}

} // namespace verbs_test
