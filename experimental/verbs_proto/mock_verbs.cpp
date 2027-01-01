#include "mock_verbs.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>

namespace tbccl::experimental::vproto
{

std::pair<MockQp *, MockQp *> MockFabric::make_pair(QpCaps caps)
{
    std::lock_guard<std::mutex> lock(mutex_);
    qps_.emplace_back(new MockQp(*this, caps));
    qps_.emplace_back(new MockQp(*this, caps));
    MockQp *a = qps_[qps_.size() - 2].get();
    MockQp *b = qps_[qps_.size() - 1].get();
    a->peer_ = b;
    b->peer_ = a;
    return {a, b};
}

bool MockFabric::register_region(void *base, std::size_t bytes)
{
    std::lock_guard<std::mutex> lock(mutex_);
    if (regions_.size() >= max_regions_) return false;
    regions_.emplace_back(static_cast<std::uint8_t *>(base), bytes);
    return true;
}

void MockFabric::unregister_region(void *base)
{
    std::lock_guard<std::mutex> lock(mutex_);
    regions_.erase(std::remove_if(regions_.begin(), regions_.end(), [&](const auto &r) { return r.first == base; }), regions_.end());
}

std::size_t MockFabric::region_count() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return regions_.size();
}

bool MockFabric::covered_locked(const void *p, std::size_t n) const
{
    const auto *b = static_cast<const std::uint8_t *>(p);
    for (const auto &r : regions_)
        if (b >= r.first && b + n <= r.first + r.second) return true;
    return false;
}

FabricStats MockFabric::stats() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return stats_;
}

void MockQp::to_error_locked()
{
    if (state_ == QpState::Err) return;
    state_ = QpState::Err;
    for (const auto &r : recvq_) cq_.push_back({fabric_.now_.load(), Wc{r.id, WcStatus::WrFlushErr, WcOpcode::Recv, 0}});
    recvq_.clear();
    incoming_.clear();
}

void MockFabric::deliver_locked(MockQp &dst, MockQp::Incoming &msg)
{
    if (dst.state_ != QpState::Rts || dst.self_dead_)
    {
        ++stats_.dropped_dead_peer;
        return;
    }
    if (dst.recvq_.empty())
    {
        ++stats_.dropped_no_recv;
        return;
    }
    MockQp::RecvWr wr = dst.recvq_.front();
    dst.recvq_.pop_front();
    const std::uint64_t ready = now_.load() + dst.cqe_delay_;
    const std::size_t fb = kFrameBytes;
    const bool bucket_ok = !strict_buckets_ || (msg.bytes.size() + fb - 1) / fb == (wr.len + fb - 1) / fb;
    if (msg.bytes.size() > wr.len || !bucket_ok)
    {
        ++stats_.len_errors;
        dst.cq_.push_back({ready, Wc{wr.id, WcStatus::LocLenErr, WcOpcode::Recv, 0}});
        dst.to_error_locked();
        return;
    }
    std::memcpy(wr.ptr, msg.bytes.data(), msg.bytes.size());
    ++stats_.delivered;
    dst.cq_.push_back({ready, Wc{wr.id, WcStatus::Success, WcOpcode::Recv, static_cast<std::uint32_t>(msg.bytes.size())}});
}

void MockFabric::step()
{
    std::lock_guard<std::mutex> lock(mutex_);
    const std::uint64_t t = ++now_;
    for (auto &q : qps_)
    {
        while (!q->incoming_.empty() && q->incoming_.front().deliver_tick <= t)
        {
            MockQp::Incoming msg = std::move(q->incoming_.front());
            q->incoming_.pop_front();
            deliver_locked(*q, msg);
        }
    }
}

int MockQp::post_send(std::uint64_t wr_id, const void *data, std::size_t bytes)
{
    std::lock_guard<std::mutex> lock(fabric_.mutex_);
    if (state_ != QpState::Rts) return EIO;
    if (bytes == 0) return EINVAL; // zero-length SEND is refused
    if (bytes > caps_.max_msg_bytes) return EMSGSIZE;
    if (sends_outstanding_ >= caps_.max_send_wr) return ENOMEM;
    if (!fabric_.covered_locked(data, bytes)) return EINVAL;
    ++sends_outstanding_;
    const std::uint64_t now = fabric_.now_.load();
    cq_.push_back({now + cqe_delay_, Wc{wr_id, WcStatus::Success, WcOpcode::Send, 0}});
    std::vector<std::uint8_t> copy(static_cast<const std::uint8_t *>(data), static_cast<const std::uint8_t *>(data) + bytes);
    if (corrupt_pending_)
    {
        corrupt_pending_ = false;
        if (corrupt_offset_ < copy.size()) copy[corrupt_offset_] ^= corrupt_mask_;
    }
    if (drop_tx_ > 0)
    {
        --drop_tx_;
        ++fabric_.stats_.dropped_injected;
        return 0;
    }
    if (peer_dead_)
    {
        ++fabric_.stats_.dropped_dead_peer;
        return 0;
    }
    peer_->incoming_.push_back({now + fabric_.latency_, std::move(copy)});
    return 0;
}

int MockQp::post_recv(std::uint64_t wr_id, void *data, std::size_t bytes)
{
    std::lock_guard<std::mutex> lock(fabric_.mutex_);
    if (recvq_.size() >= caps_.max_recv_wr) return ENOMEM;
    if (!fabric_.covered_locked(data, bytes)) return EINVAL;
    if (state_ == QpState::Err)
    {
        cq_.push_back({fabric_.now_.load(), Wc{wr_id, WcStatus::WrFlushErr, WcOpcode::Recv, 0}});
        return 0;
    }
    recvq_.push_back({wr_id, static_cast<std::uint8_t *>(data), bytes});
    return 0;
}

int MockQp::poll_cq(Wc *out, int max)
{
    std::lock_guard<std::mutex> lock(fabric_.mutex_);
    int n = 0;
    const std::uint64_t now = fabric_.now_.load();
    while (n < max && !cq_.empty() && cq_.front().ready_tick <= now)
    {
        out[n] = cq_.front().wc;
        if (out[n].opcode == WcOpcode::Send && sends_outstanding_ > 0) --sends_outstanding_;
        cq_.pop_front();
        ++n;
    }
    return n;
}

QpState MockQp::state() const
{
    std::lock_guard<std::mutex> lock(fabric_.mutex_);
    return state_;
}

void MockQp::modify_to_error()
{
    std::lock_guard<std::mutex> lock(fabric_.mutex_);
    to_error_locked();
}

void MockQp::drop_next_tx(unsigned count)
{
    std::lock_guard<std::mutex> lock(fabric_.mutex_);
    drop_tx_ += count;
}

void MockQp::corrupt_next_tx(std::size_t off, std::uint8_t mask)
{
    std::lock_guard<std::mutex> lock(fabric_.mutex_);
    corrupt_pending_ = true;
    corrupt_offset_ = off;
    corrupt_mask_ = mask;
}

void MockQp::set_cqe_delay(std::uint64_t ticks)
{
    std::lock_guard<std::mutex> lock(fabric_.mutex_);
    cqe_delay_ = ticks;
}

void MockQp::kill_peer_silently()
{
    std::lock_guard<std::mutex> lock(fabric_.mutex_);
    peer_dead_ = true;
    peer_->self_dead_ = true; // nothing reaches the dead side ...
    peer_->peer_dead_ = true; // ... and nothing it might still have queued reaches us
    peer_->incoming_.clear();
}

void MockQp::inject_incoming(std::vector<std::uint8_t> bytes)
{
    std::lock_guard<std::mutex> lock(fabric_.mutex_);
    incoming_.push_back({fabric_.now_.load() + fabric_.latency_, std::move(bytes)});
}

std::size_t MockQp::posted_recvs() const
{
    std::lock_guard<std::mutex> lock(fabric_.mutex_);
    return recvq_.size();
}

std::size_t MockQp::outstanding_sends() const
{
    std::lock_guard<std::mutex> lock(fabric_.mutex_);
    return sends_outstanding_;
}

} // namespace tbccl::experimental::vproto
