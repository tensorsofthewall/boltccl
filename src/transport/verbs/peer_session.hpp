#pragma once

// Everything native that belongs to one peer: the endpoint, the link on it and the thread that drives the link.
//
// Teardown order (the destructor): close the link (bounded), stop the thread, destroy the link (which unregisters its pools only if
// every work request was returned), destroy the endpoint (queue pair first). Every transport on the link must be gone before.

#include "link.hpp"
#include "native/native_verbs.hpp"
#include "stream_transport.hpp"

#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace boltccl::detail::verbs
{

// What a communicator holds of its native transport: the link its two data transports run on, which of the link's channels are
// theirs, and the failure handler. The channels of a session of its own are 0 and 1; a lease on a hub has the pair it was given.
class NativeBinding
{
public:
    virtual ~NativeBinding() = default;
    virtual const std::shared_ptr<VerbsLink> &link() const = 0;
    virtual void set_failure_handler(std::function<void(const std::string &)> handler) = 0;
    virtual std::uint16_t data_channel() const { return 0; }
    virtual std::uint16_t coll_channel() const { return 1; }
    // True when the channels are leased from a hub link (their abort ends the lease, not the link).
    virtual bool leased() const { return false; }
};

// Observers of a session that is shared (a hub): every link failure and every channel event, on the driving thread, outside any lock.
struct SessionHooks
{
    std::function<void(LinkErr, const std::string &)> on_link_failure;
    std::function<void(const std::vector<LinkEvent> &)> on_events;
};

class NativePeerSession final : public NativeBinding
{
public:
    NativePeerSession(std::unique_ptr<NativeEndpoint> endpoint, std::shared_ptr<VerbsLink> link);
    // A shared session: the hooks see every failure (including a clean close by the peer) and the channel events.
    NativePeerSession(std::unique_ptr<NativeEndpoint> endpoint, std::shared_ptr<VerbsLink> link, SessionHooks hooks);
    ~NativePeerSession() override;
    NativePeerSession(const NativePeerSession &) = delete;
    NativePeerSession &operator=(const NativePeerSession &) = delete;

    const std::shared_ptr<VerbsLink> &link() const override { return link_; }

    // Called (from the driving thread, or at once if it already happened) when the link fails for a reason other than this side's
    // abort or the peer closing cleanly. Passing nullptr returns only after a running call finished. The handler must not block.
    void set_failure_handler(std::function<void(const std::string &)> handler) override;

    // The orderly part of the destructor (close the link, bounded, and let flush completions surface), runnable once ahead of it. True
    // when no slot can still be owned by the device, i.e. the pools can be reclaimed and a later queue pair can be opened.
    bool shutdown();

private:
    std::mutex mutex_;
    std::function<void(const std::string &)> handler_;
    std::string failure_;
    std::unique_ptr<NativeEndpoint> endpoint_;
    std::shared_ptr<VerbsLink> link_;
    std::unique_ptr<LinkRunner> runner_;
    bool shut_down_ = false;
    bool reclaimable_ = false;
};

} // namespace boltccl::detail::verbs
