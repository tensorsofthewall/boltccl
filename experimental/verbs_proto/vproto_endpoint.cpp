#include "vproto_endpoint.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace tbccl::experimental::vproto
{

const char *err_name(Err e) noexcept
{
    switch (e)
    {
    case Err::Ok: return "ok";
    case Err::InvalidArgument: return "invalid_argument";
    case Err::ResourceExhausted: return "resource_exhausted";
    case Err::Closed: return "closed";
    case Err::Cancelled: return "cancelled";
    case Err::CancelledMidTransfer: return "cancelled_mid_transfer";
    case Err::ProtocolViolation: return "protocol_violation";
    case Err::MessageLoss: return "message_loss";
    case Err::CreditViolation: return "credit_violation";
    case Err::Truncated: return "truncated";
    case Err::PeerTimeout: return "peer_timeout";
    case Err::PeerAborted: return "peer_aborted";
    case Err::PeerClosed: return "peer_closed";
    case Err::LocalFailure: return "local_failure";
    case Err::ShutdownTimeout: return "shutdown_timeout";
    }
    return "?";
}

Params local_params(const Config &c)
{
    Params p;
    p.channels = c.channels;
    p.slot_bytes = c.slot_bytes;
    p.recv_data_slots = c.recv_data_slots;
    p.recv_ctl_slots = c.recv_ctl_slots();
    return p;
}

bool negotiate(const Params &local, const Params &remote, Negotiated &out, std::string &why)
{
    if (remote.wire_version != local.wire_version)
    {
        why = "wire version mismatch";
        return false;
    }
    if (remote.slot_bytes <= kHeaderBytes || remote.recv_data_slots == 0 || remote.channels == 0)
    {
        why = "peer parameters unusable";
        return false;
    }
    out.channels = std::min(local.channels, remote.channels);
    out.max_payload = remote.slot_bytes - static_cast<std::uint32_t>(kHeaderBytes);
    out.initial_credits = remote.recv_data_slots;
    return true;
}

Endpoint::Endpoint(VerbsQp &qp, MrRegistry &mr, const Config &cfg, const Negotiated &neg) : qp_(qp), mr_(mr), cfg_(cfg), neg_(neg)
{
    if (cfg_.slot_bytes > kFrameBytes)
        throw std::invalid_argument("vproto: slot_bytes above the frame size would mix receive buckets");
    if (cfg_.slot_bytes <= kHeaderBytes || cfg_.recv_data_slots == 0 || cfg_.credit_threshold == 0 ||
        cfg_.credit_threshold > cfg_.recv_data_slots || cfg_.send_slots < 2 || neg_.channels == 0)
        throw std::invalid_argument("vproto: invalid configuration");
    recv_slots_total_ = cfg_.recv_data_slots + cfg_.recv_ctl_slots();
    if (recv_slots_total_ > qp_.caps().max_recv_wr || cfg_.send_slots > qp_.caps().max_send_wr)
        throw std::runtime_error("resource_exhausted: queue depth exceeds the QP capabilities");
    if (cfg_.slot_bytes > qp_.caps().max_msg_bytes) throw std::runtime_error("resource_exhausted: slot larger than the QP maximum message");
    send_pool_.assign(std::size_t(cfg_.send_slots) * cfg_.slot_bytes, 0);
    recv_pool_.assign(std::size_t(recv_slots_total_) * cfg_.slot_bytes, 0);
    if (!mr_.register_region(send_pool_.data(), send_pool_.size())) throw std::runtime_error("resource_exhausted: cannot register the send pool");
    if (!mr_.register_region(recv_pool_.data(), recv_pool_.size()))
    {
        mr_.unregister_region(send_pool_.data());
        throw std::runtime_error("resource_exhausted: cannot register the receive pool");
    }
    slot_ctx_.resize(cfg_.send_slots);
    for (std::uint32_t i = cfg_.send_slots; i-- > 0;) free_send_.push_back(i);
    channels_.resize(neg_.channels);
    credits_ = neg_.initial_credits;
    for (std::uint32_t i = 0; i < recv_slots_total_; ++i)
        if (qp_.post_recv(wr_recv(i), recv_slot(i), cfg_.slot_bytes) != 0)
        {
            mr_.unregister_region(send_pool_.data());
            mr_.unregister_region(recv_pool_.data());
            throw std::runtime_error("resource_exhausted: post_recv failed during setup");
        }
}

Endpoint::~Endpoint()
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        fail_all_ops(Err::Cancelled, "endpoint destroyed");
    }
    abandon();
    mr_.unregister_region(send_pool_.data());
    mr_.unregister_region(recv_pool_.data());
}

void Endpoint::abandon()
{
    qp_.modify_to_error();
}

Err Endpoint::post_common(std::uint16_t channel, std::size_t bytes, bool send, const void *data)
{
    if (state_ != State::Active) return Err::Closed;
    if (channel >= channels_.size() || bytes > cfg_.max_message_bytes || (bytes > 0 && data == nullptr)) return Err::InvalidArgument;
    if (!send && bytes > 0xffffffffu) return Err::InvalidArgument;
    Channel &ch = channels_[channel];
    if ((send ? ch.sendq.size() : ch.recvq.size()) >= cfg_.max_pending_ops) return Err::ResourceExhausted;
    return Err::Ok;
}

Err Endpoint::post_send(std::uint16_t channel, const void *data, std::size_t bytes, std::shared_ptr<Op> &out)
{
    std::lock_guard<std::mutex> lock(mutex_);
    Err e = post_common(channel, bytes, true, data);
    if (e != Err::Ok) return e;
    auto op = std::make_shared<Op>();
    op->channel_ = channel;
    op->is_send_ = true;
    SendOp s;
    s.op = op;
    s.ptr = static_cast<const std::uint8_t *>(data);
    s.len = bytes;
    channels_[channel].sendq.push_back(std::move(s));
    out = op;
    return Err::Ok;
}

Err Endpoint::post_recv(std::uint16_t channel, void *data, std::size_t capacity, std::shared_ptr<Op> &out)
{
    std::lock_guard<std::mutex> lock(mutex_);
    Err e = post_common(channel, capacity, false, data);
    if (e != Err::Ok) return e;
    auto op = std::make_shared<Op>();
    op->channel_ = channel;
    RecvOp r;
    r.op = op;
    r.ptr = static_cast<std::uint8_t *>(data);
    r.cap = capacity;
    channels_[channel].recvq.push_back(std::move(r));
    out = op;
    return Err::Ok;
}

bool Endpoint::cancel(const std::shared_ptr<Op> &op)
{
    std::lock_guard<std::mutex> lock(mutex_);
    if (!op || op->terminal() || op->channel_ >= channels_.size()) return false;
    Channel &ch = channels_[op->channel_];
    if (op->is_send_)
    {
        for (auto it = ch.sendq.begin(); it != ch.sendq.end(); ++it)
            if (it->op == op)
            {
                if (!it->started)
                {
                    ch.sendq.erase(it);
                    op->finish(OpStatus::Cancelled, Err::Cancelled, "cancelled before any wire effect", 0);
                    return true;
                }
                fail(Err::CancelledMidTransfer, "send cancelled after its first segment was posted", true);
                return false;
            }
        return false; // every segment already posted: it completes with the local send completions
    }
    for (auto it = ch.recvq.begin(); it != ch.recvq.end(); ++it)
        if (it->op == op)
        {
            if (!it->ready_sent)
            {
                ch.recvq.erase(it);
                op->finish(OpStatus::Cancelled, Err::Cancelled, "cancelled before its Ready was posted", 0);
                return true;
            }
            fail(Err::CancelledMidTransfer, "receive cancelled after its buffer was announced", true);
            return false;
        }
    return false;
}

bool Endpoint::emit(Header h, const void *payload, std::size_t payload_len, std::shared_ptr<SendCtx> ctx, std::uint64_t now)
{
    if (free_send_.empty()) return false; // callers check; never post without a registered send slot
    const std::uint32_t slot = free_send_.back();
    free_send_.pop_back();
    h.seq = tx_seq_;
    h.credits = owed_;
    h.payload_len = static_cast<std::uint32_t>(payload_len);
    std::uint8_t *p = send_slot(slot);
    encode_header(h, p);
    if (payload_len > 0) std::memcpy(p + kHeaderBytes, payload, payload_len);
    const int rc = qp_.post_send(wr_send(slot), p, kHeaderBytes + payload_len);
    if (rc != 0)
    {
        free_send_.push_back(slot);
        fail(Err::LocalFailure, "post_send failed (" + std::to_string(rc) + ")", false);
        return false;
    }
    ++tx_seq_;
    owed_ = 0;
    last_tx_ = now;
    ++stats_.msgs_sent;
    if (is_data_class(h.type)) --credits_;
    if (ctx)
    {
        ++ctx->pending_cqes;
        slot_ctx_[slot] = std::move(ctx);
    }
    return true;
}

void Endpoint::fail_all_ops(Err e, const std::string &msg)
{
    for (Channel &ch : channels_)
    {
        for (SendOp &s : ch.sendq)
            if (!s.op->terminal()) s.op->finish(OpStatus::Failed, e, msg, 0);
        for (RecvOp &r : ch.recvq)
            if (!r.op->terminal()) r.op->finish(OpStatus::Failed, e, msg, r.received);
        ch.sendq.clear();
        ch.recvq.clear();
        ch.grants.clear();
    }
    for (auto &ctx : slot_ctx_)
        if (ctx && !ctx->op->terminal()) ctx->op->finish(OpStatus::Failed, e, msg, 0);
}

void Endpoint::fail(Err e, const std::string &msg, bool notify_peer)
{
    if (state_ == State::Failed || state_ == State::Closed) return;
    if (notify_peer && !abort_sent_ && can_send_control())
    {
        abort_sent_ = true;
        Header h;
        h.type = MsgType::Abort;
        h.msg_id = static_cast<std::uint32_t>(e);
        const std::string text = msg.substr(0, kMaxAbortText);
        state_ = State::Failed; // emit() must not recurse into fail() usefully; failure of the abort itself is ignored
        failure_ = e;
        failure_msg_ = msg;
        emit(h, text.data(), text.size(), nullptr, now_);
    }
    state_ = State::Failed;
    failure_ = e;
    failure_msg_ = msg;
    fail_all_ops(e, msg);
}

void Endpoint::on_send_cqe(std::uint32_t slot)
{
    std::shared_ptr<SendCtx> ctx = std::move(slot_ctx_[slot]);
    slot_ctx_[slot].reset();
    free_send_.push_back(slot);
    if (ctx)
    {
        --ctx->pending_cqes;
        if (ctx->all_posted && ctx->pending_cqes == 0 && !ctx->op->terminal()) ctx->op->finish(OpStatus::Done, Err::Ok, "", ctx->len);
    }
}

void Endpoint::handle_message(const Header &h, const std::uint8_t *payload)
{
    if (h.seq != rx_seq_)
    {
        if (static_cast<std::int32_t>(h.seq - rx_seq_) > 0)
            fail(Err::MessageLoss, "sequence gap: expected " + std::to_string(rx_seq_) + " got " + std::to_string(h.seq), true);
        else
            fail(Err::ProtocolViolation, "duplicate or replayed message sequence " + std::to_string(h.seq), true);
        return;
    }
    ++rx_seq_;
    if (static_cast<std::uint64_t>(credits_) + h.credits > neg_.initial_credits)
    {
        fail(Err::CreditViolation, "peer returned more credits than were ever granted", true);
        return;
    }
    credits_ += h.credits;
    ++stats_.msgs_received;
    if ((h.type == MsgType::Data || h.type == MsgType::Ready) && h.channel >= channels_.size())
    {
        fail(Err::ProtocolViolation, "message for unknown channel " + std::to_string(h.channel), true);
        return;
    }
    switch (h.type)
    {
    case MsgType::Ready:
    {
        Channel &ch = channels_[h.channel];
        if (h.msg_id != ch.next_grant_id)
        {
            fail(Err::ProtocolViolation, "out-of-order Ready", true);
            return;
        }
        if (ch.grants.size() >= cfg_.max_pending_ops)
        {
            fail(Err::ProtocolViolation, "peer announced more receive buffers than the pending-operation bound", true);
            return;
        }
        ++ch.next_grant_id;
        ch.grants.push_back({h.msg_id, h.total});
        break;
    }
    case MsgType::Data:
    {
        Channel &ch = channels_[h.channel];
        if (ch.recvq.empty() || !ch.recvq.front().ready_sent)
        {
            fail(Err::ProtocolViolation, "data for a message no receive buffer was announced for", true);
            return;
        }
        RecvOp &r = ch.recvq.front();
        if (h.msg_id != r.msg_id || h.offset != r.received || (r.have_total && h.total != r.total))
        {
            fail(Err::ProtocolViolation, "data segment does not continue the current message", true);
            return;
        }
        if (h.total > r.cap)
        {
            fail(Err::Truncated, "incoming message of " + std::to_string(h.total) + " bytes exceeds the posted " + std::to_string(r.cap), true);
            return;
        }
        r.have_total = true;
        r.total = h.total;
        if (h.payload_len > 0) std::memcpy(r.ptr + h.offset, payload, h.payload_len);
        r.received += h.payload_len;
        if (r.received == r.total)
        {
            r.op->finish(OpStatus::Done, Err::Ok, "", r.total);
            ch.recvq.pop_front();
        }
        break;
    }
    case MsgType::Credit:
    case MsgType::Heartbeat:
        break;
    case MsgType::Abort:
        fail(Err::PeerAborted, "peer aborted (" + std::string(err_name(static_cast<Err>(h.msg_id))) + "): " + std::string(reinterpret_cast<const char *>(payload), h.payload_len), false);
        break;
    case MsgType::Goodbye:
        peer_goodbye_ = true;
        if (state_ == State::Active)
            fail(Err::PeerClosed, "peer closed the connection", false);
        else if (state_ == State::Closing && ops_pending())
            fail_all_ops(Err::PeerClosed, "peer closed with operations outstanding");
        break;
    }
}

void Endpoint::on_recv_cqe(std::uint32_t slot, std::uint32_t byte_len, std::uint64_t)
{
    Header h;
    std::string why;
    const std::uint8_t *p = recv_slot(slot);
    if (!decode_header(p, byte_len, h, why))
    {
        fail(Err::ProtocolViolation, "malformed message: " + why, true);
        return;
    }
    handle_message(h, p + kHeaderBytes);
    if (state_ == State::Failed || state_ == State::Closed) return;
    if (qp_.post_recv(wr_recv(slot), recv_slot(slot), cfg_.slot_bytes) != 0)
    {
        fail(Err::LocalFailure, "reposting a receive failed", true);
        return;
    }
    if (is_data_class(h.type)) ++owed_;
}

bool Endpoint::ops_pending() const
{
    for (const Channel &ch : channels_)
        if (!ch.sendq.empty() || !ch.recvq.empty()) return true;
    return false;
}

bool Endpoint::drained() const
{
    for (const Channel &ch : channels_)
        if (!ch.sendq.empty() || !ch.recvq.empty()) return false;
    return free_send_.size() == cfg_.send_slots;
}

bool Endpoint::emit_pass(std::uint64_t now)
{
    bool any = false;
    // Ready announcements first: they unlock the peer's sends and are tiny.
    for (std::size_t c = 0; c < channels_.size(); ++c)
        for (RecvOp &r : channels_[c].recvq)
        {
            if (r.ready_sent) continue;
            if (!can_send_data_class())
            {
                ++stats_.credit_stalls;
                break;
            }
            Header h;
            h.type = MsgType::Ready;
            h.channel = static_cast<std::uint16_t>(c);
            h.msg_id = channels_[c].next_ready_id;
            h.total = static_cast<std::uint32_t>(r.cap);
            if (!emit(h, nullptr, 0, nullptr, now)) return any;
            r.msg_id = h.msg_id;
            r.ready_sent = true;
            ++channels_[c].next_ready_id;
            ++stats_.ready_sent;
            any = true;
        }
    // Data segments, one per channel per round, so one channel cannot monopolise the QP.
    bool progressed = true;
    while (progressed && (state_ == State::Active || state_ == State::Closing))
    {
        progressed = false;
        for (std::size_t k = 0; k < channels_.size(); ++k)
        {
            Channel &ch = channels_[(rr_ + k) % channels_.size()];
            if (ch.sendq.empty()) continue;
            SendOp &s = ch.sendq.front();
            if (!s.started && ch.grants.empty()) continue;
            if (!can_send_data_class())
            {
                ++stats_.credit_stalls;
                continue;
            }
            if (!s.started)
            {
                const Grant g = ch.grants.front();
                ch.grants.pop_front();
                if (g.msg_id != ch.next_send_id)
                {
                    fail(Err::ProtocolViolation, "grant does not match the next message", true);
                    return any;
                }
                if (s.len > g.cap)
                {
                    fail(Err::Truncated, "send of " + std::to_string(s.len) + " bytes exceeds the receiver's buffer of " + std::to_string(g.cap), true);
                    return any;
                }
                s.started = true;
                s.msg_id = g.msg_id;
                ++ch.next_send_id;
                s.ctx = std::make_shared<SendCtx>();
                s.ctx->op = s.op;
                s.ctx->len = s.len;
            }
            const std::size_t seg = std::min<std::size_t>(neg_.max_payload, s.len - s.offset);
            Header h;
            h.type = MsgType::Data;
            h.channel = static_cast<std::uint16_t>((rr_ + k) % channels_.size());
            h.msg_id = s.msg_id;
            h.offset = static_cast<std::uint32_t>(s.offset);
            h.total = static_cast<std::uint32_t>(s.len);
            if (!emit(h, s.ptr + s.offset, seg, s.ctx, now)) return any;
            ++stats_.data_segments_sent;
            s.offset += seg;
            any = progressed = true;
            if (s.offset == s.len)
            {
                s.ctx->all_posted = true;
                ch.sendq.pop_front();
            }
        }
    }
    rr_ = channels_.empty() ? 0 : (rr_ + 1) % channels_.size();
    if (state_ != State::Active && state_ != State::Closing) return any;
    if (cfg_.heartbeat_interval != 0 && now - last_tx_ >= cfg_.heartbeat_interval && can_send_data_class())
    {
        Header h;
        h.type = MsgType::Heartbeat;
        if (!emit(h, nullptr, 0, nullptr, now)) return any;
        ++stats_.heartbeats_sent;
        any = true;
    }
    if (owed_ >= cfg_.credit_threshold && can_send_control())
    {
        Header h;
        h.type = MsgType::Credit;
        if (!emit(h, nullptr, 0, nullptr, now)) return any;
        ++stats_.credit_msgs_sent;
        any = true;
    }
    return any;
}

void Endpoint::finish_closed()
{
    state_ = State::Closed;
    qp_.modify_to_error();
}

bool Endpoint::progress(std::uint64_t now)
{
    std::lock_guard<std::mutex> lock(mutex_);
    now_ = now;
    if (!timers_started_)
    {
        timers_started_ = true;
        last_rx_ = last_tx_ = now;
    }
    bool any = false;
    Wc wcs[16];
    int n;
    while ((n = qp_.poll_cq(wcs, 16)) > 0)
    {
        any = true;
        for (int i = 0; i < n; ++i)
        {
            const Wc &wc = wcs[i];
            const std::uint32_t slot = static_cast<std::uint32_t>(wc.wr_id & 0xffffffffu);
            const bool live = state_ == State::Active || state_ == State::Closing;
            if (wc.opcode == WcOpcode::Send)
            {
                if (slot < slot_ctx_.size()) on_send_cqe(slot);
                if (wc.status != WcStatus::Success && live && wc.status != WcStatus::WrFlushErr)
                    fail(Err::LocalFailure, "send completion error", true);
                continue;
            }
            if (!live) continue;
            if (wc.status != WcStatus::Success)
            {
                if (wc.status == WcStatus::LocLenErr)
                    fail(Err::ProtocolViolation, "incoming message larger than a receive slot", true);
                else if (wc.status != WcStatus::WrFlushErr || state_ == State::Active)
                    fail(Err::LocalFailure, "receive completion error", true);
                continue;
            }
            last_rx_ = now;
            on_recv_cqe(slot, wc.byte_len, now);
        }
    }
    if (state_ == State::Closed || state_ == State::Failed) return any;
    if (cfg_.peer_timeout != 0 && cfg_.heartbeat_interval != 0 && now - last_rx_ > cfg_.peer_timeout)
    {
        fail(Err::PeerTimeout, "no message from the peer for " + std::to_string(now - last_rx_) + " ticks", true);
        return true;
    }
    any |= emit_pass(now);
    if (state_ == State::Closing)
    {
        if (!goodbye_sent_ && drained() && can_send_control())
        {
            Header h;
            h.type = MsgType::Goodbye;
            if (emit(h, nullptr, 0, nullptr, now)) goodbye_sent_ = true;
            any = true;
        }
        if (goodbye_sent_ && peer_goodbye_ && free_send_.size() == cfg_.send_slots)
            finish_closed();
        else if (now >= close_deadline_)
        {
            fail_all_ops(Err::ShutdownTimeout, "shutdown deadline reached");
            failure_ = Err::ShutdownTimeout;
            failure_msg_ = "shutdown deadline reached";
            finish_closed();
        }
    }
    return any;
}

void Endpoint::close(std::uint64_t now)
{
    std::lock_guard<std::mutex> lock(mutex_);
    if (state_ == State::Active)
    {
        state_ = State::Closing;
        close_deadline_ = now + cfg_.shutdown_timeout;
    }
    else if (state_ == State::Failed)
        finish_closed();
}

bool Endpoint::closed() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return state_ == State::Closed;
}
bool Endpoint::failed() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return failure_ != Err::Ok;
}
Err Endpoint::failure() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return failure_;
}
std::string Endpoint::failure_message() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return failure_msg_;
}
Stats Endpoint::stats() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    Stats s = stats_;
    s.credits = credits_;
    s.owed = owed_;
    s.free_send_slots = static_cast<std::uint32_t>(free_send_.size());
    return s;
}

} // namespace tbccl::experimental::vproto
