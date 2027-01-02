#include "stream_transport.hpp"

#include <boltccl/error.hpp>

#include <chrono>
#include <cstring>
#include <exception>
#include <optional>

#ifdef __linux__
#include <sched.h>
#include <sys/prctl.h>
#endif

namespace boltccl::detail::verbs
{

namespace
{
// A few pauses between two polling passes: the link lock is released and taken again by every pass, and an unfair mutex would otherwise
// let this thread starve the application threads that post operations.
inline void cpu_relax()
{
    for (int i = 0; i < 8; ++i)
    {
#if defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#elif defined(__aarch64__)
        asm volatile("yield" ::: "memory");
#endif
    }
}
} // namespace

std::uint64_t steady_ms()
{
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}

VerbsStreamTransport::VerbsStreamTransport(std::shared_ptr<VerbsLink> link, std::uint16_t channel, std::string peer_label, bool leased)
    : link_(std::move(link)), channel_(channel), label_(std::move(peer_label)), leased_(leased)
{
}

void VerbsStreamTransport::wait_ok(const StreamOpPtr &op, const char *what)
{
    // The link guarantees every operation becomes terminal (failure, timeout, close), so this wait is bounded by the link's own timers.
    while (!link_->wait(op, 1000))
    {
    }
    if (op->status() == OpStatus::Done) return;
    const boltccl::ErrorCode code = link_error_code(op->err());
    // Transport::abort() contract: blocked calls throw "aborted: ...".
    if (code == boltccl::ErrorCode::Aborted && op->err() != LinkErr::Cancelled)
        throw boltccl::Error(code, "aborted: " + std::string(what) + ": " + link_err_name(op->err()) + ": " + op->message());
    throw boltccl::Error(code, std::string(what) + ": " + link_err_name(op->err()) + ": " + op->message());
}

void VerbsStreamTransport::send(const void *data, std::size_t bytes)
{
    StreamOpPtr op;
    const LinkErr e = link_->post_send(channel_, data, bytes, op);
    if (e != LinkErr::Ok) throw boltccl::Error(link_error_code(e), std::string("send: ") + link_err_name(e));
    wait_ok(op, "send");
}

void VerbsStreamTransport::recv(void *data, std::size_t bytes)
{
    StreamOpPtr op;
    const LinkErr e = link_->post_recv(channel_, data, bytes, op);
    if (e != LinkErr::Ok) throw boltccl::Error(link_error_code(e), std::string("recv: ") + link_err_name(e));
    wait_ok(op, "recv");
}

namespace
{
class VerbsPostedRecv final : public boltccl::PostedRecv
{
public:
    VerbsPostedRecv(VerbsStreamTransport &owner, std::shared_ptr<VerbsLink> link) : owner_(owner), link_(std::move(link)) {}
    // The handle exists before the receive is posted, so nothing can fail between the post and the handle that tracks it. A handle that is destroyed with its receive not terminal ends
    // it first (aborts the transport: a receive from a peer that is alive but silent would otherwise stay pending) and then waits: the buffer must not be written after the owner let go of it.
    // The worker always waits (or aborts and waits) before it lets go, so this is a backstop and is not reached on any path of the product.
    ~VerbsPostedRecv() override
    {
        if (op_ && !op_->terminal())
        {
            try { owner_.abort("a posted receive was dropped before it was terminal"); } catch (...) {}
        }
        if (op_) wait_terminal();
    }
    LinkErr post(std::uint16_t channel, void *data, std::size_t bytes) { return link_->post_recv(channel, data, bytes, op_); }
    void wait() override
    {
        wait_terminal();
        if (op_->status() == OpStatus::Done) return;
        const boltccl::ErrorCode code = link_error_code(op_->err());
        if (code == boltccl::ErrorCode::Aborted && op_->err() != LinkErr::Cancelled)
            throw boltccl::Error(code, "aborted: recv: " + std::string(link_err_name(op_->err())) + ": " + op_->message());
        throw boltccl::Error(code, std::string("recv: ") + link_err_name(op_->err()) + ": " + op_->message());
    }
    void wait_terminal() noexcept override
    {
        // Terminal means the link no longer writes into the buffer. A receive becomes terminal when the peer's bytes arrive, the link fails or closes, or the transport is aborted; a receive from a
        // live peer that stays silent is NOT ended by the link's timers, so a caller that gives up on one aborts the transport first (the worker does, on every failure path).
        while (!link_->wait(op_, 1000))
        {
        }
    }

private:
    VerbsStreamTransport &owner_;
    std::shared_ptr<VerbsLink> link_;
    StreamOpPtr op_;
};
} // namespace

std::unique_ptr<boltccl::PostedRecv> VerbsStreamTransport::post_recv(void *data, std::size_t bytes)
{
    auto handle = std::make_unique<VerbsPostedRecv>(*this, link_); // before the post: no allocation after it
    const LinkErr e = handle->post(channel_, data, bytes);
    if (e != LinkErr::Ok) throw boltccl::Error(link_error_code(e), std::string("recv: ") + link_err_name(e));
    return handle;
}

void VerbsStreamTransport::send_framed(const void *header, std::size_t header_bytes, const void *data, std::size_t bytes)
{
    // Opt-in small-message coalescing (LinkConfig::coalesce_framed_max, default off): header and payload leave as ONE link send from a fixed stack buffer. Lifetime: the link copies the
    // bytes into a send slot while it holds its lock (emit), and fail()/abort clear the send queue under that lock, so the buffer is never read once the operation is terminal; wait_ok()
    // returns or throws only after the operation is terminal, and nothing between the post and wait_ok() can throw. Zero-length, null and oversized frames take the unchanged two-send path.
    if (const std::size_t limit = link_->coalesce_framed_limit();
        limit != 0 && header_bytes != 0 && bytes != 0 && header != nullptr && data != nullptr && header_bytes <= limit && bytes <= limit - header_bytes)
    {
        std::uint8_t joined[VerbsLink::kMaxCoalescedFramedBytes];
        std::memcpy(joined, header, header_bytes);
        std::memcpy(joined + header_bytes, data, bytes);
        StreamOpPtr op;
        const LinkErr e = link_->post_send(channel_, joined, header_bytes + bytes, op);
        if (e != LinkErr::Ok) throw boltccl::Error(link_error_code(e), std::string("send: ") + link_err_name(e)); // nothing was queued: no frame was started, no abort
        wait_ok(op, "send");
        return;
    }
    StreamOpPtr h, d;
    LinkErr e = link_->post_send(channel_, header, header_bytes, h);
    if (e != LinkErr::Ok) throw boltccl::Error(link_error_code(e), std::string("send: ") + link_err_name(e));
    e = link_->post_send(channel_, data, bytes, d);
    if (e != LinkErr::Ok)
    {
        // The stream is now in the middle of a frame: this channel is unusable. On a leased channel that ends the lease, not the link.
        abort("send_framed could not post its payload after the header");
        throw boltccl::Error(link_error_code(e), std::string("send: ") + link_err_name(e));
    }
    wait_ok(h, "send");
    wait_ok(d, "send");
}

void VerbsStreamTransport::recv_framed(
    void *header, std::size_t header_bytes, void *data, std::size_t bytes, const std::function<void(const void *)> &validate)
{
    if (!link_->combined_framed_recv() || header_bytes == 0)
    {
        recv(header, header_bytes);
        validate(header);
        recv(data, bytes);
        return;
    }
    // Written by the driving thread under the link lock, read here only after wait_ok() took that lock.
    std::exception_ptr rejected;
    StreamOpPtr op;
    const LinkErr e = link_->post_recv_framed(
        channel_, header, header_bytes, data, bytes,
        [&validate, &rejected](const void *h) {
            try
            {
                validate(h);
            }
            catch (...)
            {
                rejected = std::current_exception();
                throw;
            }
        },
        op);
    if (e != LinkErr::Ok) throw boltccl::Error(link_error_code(e), std::string("recv: ") + link_err_name(e));
    try
    {
        wait_ok(op, "recv");
    }
    catch (...)
    {
        if (rejected) std::rethrow_exception(rejected); // the caller sees the validator's own error, as without the switch
        throw;
    }
}

boltccl::TransportCapabilities VerbsStreamTransport::capabilities() const noexcept
{
    boltccl::TransportCapabilities c;
    c.reliable = true;  // loss is detected and fails the link; it is never silent
    c.ordered = true;
    c.supports_zero_copy = false;
    c.supports_registered_memory = true;
    c.supports_direct_device_memory = false;
    c.preferred_chunk_alignment = 1;
    c.max_in_flight = 1;
    return c;
}

void VerbsStreamTransport::abort(const std::string &reason)
{
    if (leased_)
        link_->channel_close(channel_, /*abort=*/true, LinkErr::LocalAbort, reason);
    else
        link_->fail_external(reason);
}

LinkRunner::LinkRunner(std::shared_ptr<VerbsLink> link, std::function<std::uint64_t()> clock,
                       std::function<void(LinkErr, const std::string &)> on_failure,
                       std::function<void(const std::vector<LinkEvent> &)> on_events)
    : link_(std::move(link)), clock_(clock ? std::move(clock) : std::function<std::uint64_t()>(steady_ms))
{
    // The thread keeps its own copies of everything it uses after a callback: a callback may end up destroying this runner (see stop()).
    thread_ = std::thread([weak = std::weak_ptr<VerbsLink>(link_), clock = clock_, stop = stop_, on_failure = std::move(on_failure), on_events = std::move(on_events)] {
        // Between callbacks the thread holds the link only through a local that it drops before it calls one, so that the link is never
        // destroyed here, after what it refers to (a callback can end up destroying the runner and its owner, see stop()).
        {
            const auto first = weak.lock();
#ifdef __linux__
            (void)::prctl(PR_SET_NAME, "boltccl-link", 0, 0, 0); // visible in /proc/<pid>/task/<tid>/comm: placement samples can tell this thread from the application's
            // Per thread. A refusal only costs speed, so it is not an error.
            if (first)
                if (const std::uint32_t slack = first->poll_timer_slack_ns()) (void)::prctl(PR_SET_TIMERSLACK, static_cast<unsigned long>(slack), 0, 0, 0);
            if (first && !first->poll_cpus().empty())
            {
                cpu_set_t set;
                CPU_ZERO(&set);
                for (const int c : first->poll_cpus())
                    if (c >= 0 && c < CPU_SETSIZE) CPU_SET(c, &set);
                (void)::sched_setaffinity(0, sizeof set, &set); // this thread only
            }
#endif
        }
        std::uint32_t idle = 0;
        bool reported = false;
        LinkConfig::IdlePolicy policy = LinkConfig::IdlePolicy::Timed;
        std::chrono::steady_clock::duration budget{};
        if (const auto first = weak.lock())
        {
            policy = first->idle_policy();
            budget = std::chrono::microseconds(first->spin_budget_us());
        }
        // A burst of idle passes that are polled at once instead of slept (Spin, or Adaptive within its budget after the last activity).
        std::optional<std::chrono::steady_clock::time_point> idle_since;
        std::uint64_t spun = 0;
        auto note_spin = [&](VerbsLink &l) {
            if (spun == 0 || !idle_since) return;
            l.note_spin(spun, static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - *idle_since).count()));
            spun = 0;
        };
        while (!stop->load(std::memory_order_acquire))
        {
            std::shared_ptr<VerbsLink> link = weak.lock();
            if (!link) break;
            const bool any = link->progress(clock());
            std::vector<LinkEvent> events;
            const bool have_events = on_events && link->take_events(events);
            const bool report = !reported && on_failure && link->failed();
            const LinkErr failure = report ? link->failure() : LinkErr::Ok;
            const std::string failure_message = report ? link->failure_message() : std::string();
            if (!have_events && !report)
            {
                if (any)
                {
                    note_spin(*link);
                    idle_since.reset();
                    idle = 0;
                }
                else if (policy == LinkConfig::IdlePolicy::Events && link->events_available())
                {
                    note_spin(*link);
                    if (!link->events_armed())
                    {
                        // Arm now; the next pass of this loop is the re-check before the thread sleeps. A refused arm falls back to the timed wait.
                        if (!link->events_arm()) link->idle_wait(20);
                    }
                    else
                        link->events_wait(link->event_timeout_us());
                }
                else if (policy == LinkConfig::IdlePolicy::Spin)
                {
                    if (!idle_since) idle_since = std::chrono::steady_clock::now();
                    ++spun;
                    cpu_relax();
                }
                else if (policy == LinkConfig::IdlePolicy::Adaptive && idle == 0 &&
                         (!idle_since || std::chrono::steady_clock::now() - *idle_since < budget))
                {
                    if (!idle_since) idle_since = std::chrono::steady_clock::now();
                    ++spun;
                    cpu_relax();
                }
                else
                {
                    note_spin(*link); // the budget is used up: back to the timed waits until the next activity
                    link->idle_wait(++idle < 2000 ? 20 : 200); // completions are polled: stay close while traffic is recent
                }
                continue;
            }
            link.reset();
            if (have_events) on_events(events);
            if (stop->load(std::memory_order_acquire)) break;
            if (report)
            {
                reported = true;
                on_failure(failure, failure_message);
            }
            idle = 0;
        }
    });
}

LinkRunner::~LinkRunner()
{
    stop();
}

void LinkRunner::stop()
{
    stop_->store(true, std::memory_order_release);
    if (!thread_.joinable()) return;
    if (link_) link_->wake_poller(); // a thread asleep in the Events policy would otherwise notice the stop flag at the end of its sleep
    // Called from the thread itself (a callback dropped the last reference to what owns this runner): it cannot join itself. The thread
    // returns from the callback, sees the stop flag and ends without touching anything that was destroyed.
    if (thread_.get_id() == std::this_thread::get_id())
        thread_.detach();
    else
        thread_.join();
}

} // namespace boltccl::detail::verbs
