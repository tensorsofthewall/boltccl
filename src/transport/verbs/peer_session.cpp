#include "peer_session.hpp"

#include <chrono>
#include <thread>

namespace boltccl::detail::verbs
{

NativePeerSession::NativePeerSession(std::unique_ptr<NativeEndpoint> endpoint, std::shared_ptr<VerbsLink> link, SessionHooks hooks)
    : endpoint_(std::move(endpoint)), link_(std::move(link))
{
    runner_ = std::make_unique<LinkRunner>(link_, nullptr, std::move(hooks.on_link_failure), std::move(hooks.on_events));
}

NativePeerSession::NativePeerSession(std::unique_ptr<NativeEndpoint> endpoint, std::shared_ptr<VerbsLink> link)
    : endpoint_(std::move(endpoint)), link_(std::move(link))
{
    runner_ = std::make_unique<LinkRunner>(link_, nullptr, [this](LinkErr error, const std::string &message) {
        if (error == LinkErr::PeerClosed || error == LinkErr::LocalAbort) return;
        std::lock_guard<std::mutex> lock(mutex_);
        failure_ = "native link failed: " + std::string(link_err_name(error)) + ": " + message;
        if (handler_) handler_(failure_);
    });
}

void NativePeerSession::set_failure_handler(std::function<void(const std::string &)> handler)
{
    std::lock_guard<std::mutex> lock(mutex_);
    handler_ = std::move(handler);
    if (handler_ && !failure_.empty()) handler_(failure_);
}

bool NativePeerSession::shutdown()
{
    if (shut_down_) return reclaimable_;
    shut_down_ = true;
    set_failure_handler(nullptr);
    link_->close(steady_ms());
    // The link bounds its own shutdown; the margin only covers the driving thread's scheduling.
    auto wait_for = [](const std::function<bool()> &done, std::uint64_t limit_ms) {
        const std::uint64_t until = steady_ms() + limit_ms;
        while (!done() && steady_ms() < until) std::this_thread::sleep_for(std::chrono::microseconds(100));
    };
    wait_for([this] { return link_->closed(); }, LinkConfig().shutdown_timeout_ms + 500);
    wait_for([this] { return link_->pools_quiescent(); }, 500); // flush completions; on expiry the memory stays allocated
    reclaimable_ = link_->pools_quiescent() && link_->quarantined_send_slots() == 0;
    return reclaimable_;
}

NativePeerSession::~NativePeerSession()
{
    shutdown();
    runner_.reset();
    link_.reset();
    endpoint_.reset();
}

} // namespace boltccl::detail::verbs
