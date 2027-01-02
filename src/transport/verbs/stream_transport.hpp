#pragma once

// Byte-stream adaptation: boltccl::Transport over one channel of a VerbsLink. The Transport contract is an exact-byte-count stream, and
// the two peers of a transfer may issue different call sequences for the same bytes (a host direct-path sender issues one send(total)
// while a staged CUDA receiver posts a header receive plus one receive per chunk). A channel is therefore a byte stream: segment and call
// boundaries are unrelated.
//
// Blocking calls wait on the link's completion condition variable and need something to drive VerbsLink::progress() (LinkRunner).
// send() returns when the local send completions of all its segments arrived: that says the buffer is reusable, never that the peer got
// the bytes (the same meaning as a TCP send returning).

#include "link.hpp"

#include <boltccl/transport.hpp>

#include <atomic>
#include <functional>
#include <memory>
#include <thread>
#include <vector>

namespace boltccl::detail::verbs
{

class VerbsStreamTransport final : public boltccl::Transport
{
public:
    // `leased`: the channel belongs to a lease on a hub link, so abort() ends this channel and no other (see VerbsLink::channel_close).
    VerbsStreamTransport(std::shared_ptr<VerbsLink> link, std::uint16_t channel, std::string peer_label, bool leased = false);

    void send(const void *data, std::size_t bytes) override;
    void recv(void *data, std::size_t bytes) override;
    // The posted-receive capability: the same post as recv(), the wait is separate (see boltccl::PostedRecv). Posted receives complete in post order on this channel.
    std::unique_ptr<boltccl::PostedRecv> post_recv(void *data, std::size_t bytes) override;
    bool can_post_recv() const noexcept override { return true; }
    // The header and payload of a send are posted back to back (one wait). A receive validates the header before posting the payload
    // receive, so a bad header never opens window for payload bytes. With LinkConfig::combined_framed_recv it posts both as one receive
    // instead: validate() then runs on the thread driving the link, payload bytes of a rejected frame may arrive but are never written to
    // `data`, and the rejection fails the whole link.
    void send_framed(const void *header, std::size_t header_bytes, const void *data, std::size_t bytes) override;
    void recv_framed(
        void *header, std::size_t header_bytes, void *data, std::size_t bytes, const std::function<void(const void *)> &validate) override;
    boltccl::TransportCapabilities capabilities() const noexcept override;
    std::string peer_name() const override { return label_; }
    // Fails the whole link: every blocked call on every channel of the link wakes and throws "aborted: ...". On a leased channel it
    // aborts that channel only; the calls blocked on it throw the same way and the other leases of the link are not touched.
    void abort(const std::string &reason) override;

private:
    void wait_ok(const StreamOpPtr &op, const char *what);
    std::shared_ptr<VerbsLink> link_;
    std::uint16_t channel_;
    std::string label_;
    bool leased_;
};

// Drives VerbsLink::progress() from one thread with a monotonic millisecond clock until stopped.
class LinkRunner
{
public:
    // `on_failure` runs once, on the driving thread and outside any link lock, when the link has failed. `on_events` runs there too, with
    // the channel-scoped events of a leased link, before a failure is reported.
    explicit LinkRunner(std::shared_ptr<VerbsLink> link, std::function<std::uint64_t()> clock = nullptr,
                        std::function<void(LinkErr, const std::string &)> on_failure = nullptr,
                        std::function<void(const std::vector<LinkEvent> &)> on_events = nullptr);
    ~LinkRunner();
    LinkRunner(const LinkRunner &) = delete;
    LinkRunner &operator=(const LinkRunner &) = delete;
    void stop();

private:
    std::shared_ptr<VerbsLink> link_;
    std::function<std::uint64_t()> clock_;
    std::shared_ptr<std::atomic<bool>> stop_ = std::make_shared<std::atomic<bool>>(false); // shared with the thread: see stop()
    std::thread thread_;
};

std::uint64_t steady_ms();

} // namespace boltccl::detail::verbs
