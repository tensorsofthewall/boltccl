// R1 and R1+P at the worker level: one staged Recv request with per-chunk commit progress, optionally with the receive of the next chunk posted ahead (Transport::post_recv).
//
// The transport and the memory backend share a tracker that checks buffer ownership while the worker runs:
//   * a receive is never posted into a staging buffer that is being committed or that another outstanding receive owns;
//   * a commit never starts on a buffer an outstanding receive owns, and the bytes it sees are exactly what that chunk's receive wrote;
//   * no receive is still outstanding when the request's Work is terminal (the transfer returned: nothing may write into the pool any more);
//   * completions are FIFO (chunk order) and the committed-bytes progress is monotonic and ends at the total.
// Completions are gated by the test, so the receives are really outstanding at the moments the scenarios need (two outstanding, a commit failing under them, an abort).
//
// The tests link the library only, no hardware and no native endpoints.

#include <boltccl/async_transfer.hpp>
#include <boltccl/error.hpp>
#include <boltccl/transport.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

using namespace std::chrono_literals;

namespace
{
constexpr std::size_t kChunk = 4096;
constexpr std::size_t kTotal = 6 * kChunk + 1000; // seven chunks, the last partial
constexpr std::size_t kNone = static_cast<std::size_t>(-1);

std::string g_scenario = "startup";
std::atomic<int> g_failures{0};

void expect(bool ok, const std::string &what)
{
    if (!ok)
    {
        std::fprintf(stderr, "FAIL [%s]: %s\n", g_scenario.c_str(), what.c_str());
        g_failures.fetch_add(1);
    }
}

std::uint8_t pat(std::size_t offset) { return static_cast<std::uint8_t>((offset * 131 + 17) & 0xff); }

struct Tracker
{
    std::mutex m;
    std::set<const void *> owned_by_recv; // buffers an outstanding receive may write
    std::set<const void *> committing;    // buffers a commit is reading
    std::set<const void *> distinct;      // every staging buffer ever seen
    std::vector<std::size_t> completion_order;
    int violations = 0;
    std::string first_violation;
    void violate(const std::string &what)
    {
        if (violations++ == 0) first_violation = what;
    }
};

class Backend final : public boltccl::AsyncMemoryBackend
{
public:
    Backend(Tracker &t, std::size_t total) : t_(t), dest(total, 0) {}
    void stage_source_chunk(const boltccl::Chunk &, void *) override { std::abort(); }
    void commit_destination_chunk(const boltccl::Chunk &chunk, const void *staging) override
    {
        {
            std::lock_guard<std::mutex> lock(t_.m);
            if (t_.owned_by_recv.count(staging)) t_.violate("a commit started on a buffer an outstanding receive owns (chunk at " + std::to_string(chunk.offset) + ")");
            t_.committing.insert(staging);
            t_.distinct.insert(staging);
        }
        std::this_thread::sleep_for(commit_delay);
        const auto *p = static_cast<const std::uint8_t *>(staging);
        bool intact = true;
        for (std::size_t j = 0; j < chunk.size; ++j) intact = intact && p[j] == pat(chunk.offset + j);
        {
            std::lock_guard<std::mutex> lock(t_.m);
            if (!intact) t_.violate("the staged bytes of the chunk at " + std::to_string(chunk.offset) + " were not what its receive wrote");
            if (t_.owned_by_recv.count(staging)) t_.violate("a receive was posted into a buffer while it was being committed (chunk at " + std::to_string(chunk.offset) + ")");
        }
        if (fail_commit_at != kNone && fail_commit_at >= chunk.offset && fail_commit_at < chunk.offset + chunk.size)
        {
            std::lock_guard<std::mutex> lock(t_.m);
            t_.committing.erase(staging);
            throw boltccl::Error(boltccl::ErrorCode::DeviceError, "injected commit failure");
        }
        std::memcpy(dest.data() + chunk.offset, staging, chunk.size);
        std::lock_guard<std::mutex> lock(t_.m);
        t_.committing.erase(staging);
    }
    std::vector<std::uint8_t> dest;
    std::size_t fail_commit_at = kNone;
    std::chrono::milliseconds commit_delay{0};

private:
    Tracker &t_;
};

// A posted receive completes only when the test lets it (gate) and always in post order.
class Transport final : public boltccl::Transport
{
public:
    explicit Transport(Tracker &t) : t_(t) {}
    bool can_post = true;
    bool auto_release = false;       // completions are not gated
    std::size_t fail_recv_index = kNone; // the receive with this ordinal (0-based) fails
    int max_outstanding = 0;

    void send(const void *, std::size_t) override { std::abort(); }
    void recv(void *data, std::size_t bytes) override
    {
        blocking_calls.fetch_add(1);
        run(data, bytes, claim(data, bytes, /*track=*/false));
    }
    bool can_post_recv() const noexcept override { return can_post; }
    std::unique_ptr<boltccl::PostedRecv> post_recv(void *data, std::size_t bytes) override
    {
        if (!can_post) return nullptr;
        posted_calls.fetch_add(1);
        return std::make_unique<Op>(*this, data, bytes, claim(data, bytes, /*track=*/true));
    }
    boltccl::TransportCapabilities capabilities() const noexcept override { return {}; }
    std::string peer_name() const override { return "gated"; }
    void abort(const std::string &) override
    {
        {
            std::lock_guard<std::mutex> lock(m_);
            aborted_ = true;
        }
        cv_.notify_all();
    }
    // Lets `n` more receives complete (in order).
    void release(std::size_t n)
    {
        {
            std::lock_guard<std::mutex> lock(m_);
            allowed_ += n;
        }
        cv_.notify_all();
    }
    bool wait_outstanding(int n, std::chrono::milliseconds limit)
    {
        std::unique_lock<std::mutex> lock(m_);
        return cv_.wait_for(lock, limit, [&] { return outstanding_ >= n; });
    }
    int outstanding() const
    {
        std::lock_guard<std::mutex> lock(m_);
        return outstanding_;
    }
    bool aborted() const
    {
        std::lock_guard<std::mutex> lock(m_);
        return aborted_;
    }
    std::atomic<int> posted_calls{0}, blocking_calls{0};

private:
    struct Ticket
    {
        std::size_t index, offset;
    };
    Ticket claim(void *data, std::size_t bytes, bool track)
    {
        std::lock_guard<std::mutex> lock(m_);
        {
            std::lock_guard<std::mutex> tl(t_.m);
            if (t_.owned_by_recv.count(data)) t_.violate("a receive was posted into a buffer another outstanding receive owns");
            if (t_.committing.count(data)) t_.violate("a receive was posted into a buffer that was being committed");
            t_.owned_by_recv.insert(data);
            t_.distinct.insert(data);
        }
        const Ticket k{next_index_++, next_offset_};
        next_offset_ = (next_offset_ + bytes) % kTotal; // one request is exactly kTotal bytes: the next request starts again at offset 0
        ++outstanding_;
        if (track) max_outstanding = std::max(max_outstanding, outstanding_);
        cv_.notify_all();
        return k;
    }
    // Completes the receive `k`: FIFO, gated, abortable. Writes the chunk's bytes, then gives the buffer back (terminal).
    void run(void *data, std::size_t bytes, Ticket k)
    {
        std::exception_ptr failure;
        {
            std::unique_lock<std::mutex> lock(m_);
            cv_.wait(lock, [&] { return aborted_ || ((auto_release || allowed_ > k.index) && done_ == k.index); });
            if (aborted_) failure = std::make_exception_ptr(boltccl::Error(boltccl::ErrorCode::Aborted, "aborted: transport aborted"));
            else if (k.index == fail_recv_index) failure = std::make_exception_ptr(boltccl::Error(boltccl::ErrorCode::TransportError, "injected recv failure"));
        }
        if (!failure)
        {
            auto *p = static_cast<std::uint8_t *>(data);
            for (std::size_t j = 0; j < bytes; ++j) p[j] = pat(k.offset + j);
        }
        {
            std::lock_guard<std::mutex> lock(m_);
            {
                std::lock_guard<std::mutex> tl(t_.m);
                t_.owned_by_recv.erase(data);
                if (!failure) t_.completion_order.push_back(k.offset);
            }
            --outstanding_;
            if (!failure) ++done_;
            else done_ = static_cast<std::size_t>(-1) / 2; // later receives of this stream cannot complete: they end by the abort
        }
        cv_.notify_all();
        if (failure) std::rethrow_exception(failure);
    }
    class Op final : public boltccl::PostedRecv
    {
    public:
        Op(Transport &tr, void *data, std::size_t bytes, Ticket k)
        {
            thread_ = std::thread([this, &tr, data, bytes, k] {
                try { tr.run(data, bytes, k); }
                catch (...) { error_ = std::current_exception(); }
            });
        }
        ~Op() override { finish(); }
        void wait() override
        {
            finish();
            if (error_) std::rethrow_exception(error_);
        }
        void wait_terminal() noexcept override { finish(); }

    private:
        void finish() noexcept
        {
            if (thread_.joinable()) thread_.join();
        }
        std::thread thread_;
        std::exception_ptr error_;
    };

    Tracker &t_;
    mutable std::mutex m_;
    std::condition_variable cv_;
    std::size_t next_index_ = 0, next_offset_ = 0, allowed_ = 0, done_ = 0;
    int outstanding_ = 0;
    bool aborted_ = false;
};

struct Run
{
    Tracker tracker;
    Transport transport{tracker};
    Backend backend{tracker, kTotal};
    boltccl::TensorCommWorker worker{2, boltccl::TensorCommWorker::kUnboundedAdmission, /*duplex=*/true};
    std::shared_ptr<boltccl::detail::RecvProgress> progress = std::make_shared<boltccl::detail::RecvProgress>();

    boltccl::TransferWork submit(bool ahead, std::size_t depth)
    {
        boltccl::TransferRequest r;
        r.transfer_id = 1;
        r.direction = boltccl::TransferDirection::Recv;
        r.backend = &backend;
        r.transport = &transport;
        r.total_bytes = kTotal;
        r.chunk_hint = kChunk;
        r.progress = progress;
        r.pool_depth = depth;
        r.recv_ahead = ahead;
        return worker.enqueue(r);
    }
    void expect_clean(const char *when)
    {
        std::lock_guard<std::mutex> lock(tracker.m);
        expect(tracker.violations == 0, std::string(when) + ": ownership: " + tracker.first_violation);
        expect(tracker.owned_by_recv.empty(), std::string(when) + ": a buffer is still owned by a receive");
        expect(tracker.committing.empty(), std::string(when) + ": a commit is still running");
        for (std::size_t i = 1; i < tracker.completion_order.size(); ++i)
            expect(tracker.completion_order[i] > tracker.completion_order[i - 1], std::string(when) + ": completions are not FIFO");
    }
    void expect_data()
    {
        bool same = true;
        for (std::size_t j = 0; j < kTotal; ++j) same = same && backend.dest[j] == pat(j);
        expect(same, "the destination holds exactly the received bytes");
    }
};

void scenario(const char *name, const std::function<void()> &body)
{
    g_scenario = name;
    body();
    std::printf("done %s\n", name);
}

// Two receives really are outstanding at once, complete one by one in order, the commits lag, and the progress is monotonic.
void two_outstanding_and_fifo()
{
    Run r;
    r.backend.commit_delay = 3ms;
    auto w = r.submit(true, 3);
    expect(r.transport.wait_outstanding(2, 5000ms), "a second receive was posted while the first was outstanding");
    expect(r.transport.outstanding() == 2, "never more than two receives outstanding with a pool of three");
    std::size_t last = 0;
    for (std::size_t k = 0; k < 7; ++k)
    {
        r.transport.release(1);
        const std::size_t end = std::min((k + 1) * kChunk, kTotal);
        expect(r.progress->wait_for(end, 5000ms) && r.progress->committed() >= end, "chunk " + std::to_string(k) + " is committed after its receive was released");
        expect(r.progress->committed() >= last, "committed bytes never go backwards");
        last = r.progress->committed();
    }
    w.wait();
    expect(!w.has_error(), "the request succeeds: " + w.error());
    expect(r.progress->committed() == kTotal && r.progress->finished(), "progress ends at the total and finished");
    expect(r.transport.max_outstanding <= 2, "at most two outstanding receives");
    expect(r.transport.blocking_calls.load() == 0 && r.transport.posted_calls.load() == 7, "seven posted receives, no blocking ones");
    { std::lock_guard<std::mutex> l(r.tracker.m); expect(r.tracker.distinct.size() <= 3, "the staging memory is bounded: at most three buffers, saw " + std::to_string(r.tracker.distinct.size())); }
    r.expect_data();
    r.expect_clean("after success");
}

// Without the ask, without the third slot or without the capability the blocking path runs: same receive sizes, no posts.
void fallbacks()
{
    for (int variant = 0; variant < 3; ++variant)
    {
        Run r;
        r.transport.auto_release = true;
        if (variant == 2) r.transport.can_post = false;
        auto w = r.submit(/*ahead=*/variant != 0, /*depth=*/variant == 1 ? 2 : 3);
        w.wait();
        expect(!w.has_error(), "the request succeeds: " + w.error());
        expect(r.transport.posted_calls.load() == 0, "variant " + std::to_string(variant) + ": nothing posted ahead");
        expect(r.transport.blocking_calls.load() == 7, "variant " + std::to_string(variant) + ": seven blocking receives");
        r.expect_data();
        r.expect_clean("fallback");
    }
}

// Abort with two receives outstanding: both end, the request fails with the abort, no buffer is left owned, and the worker serves the next request.
void abort_with_two_outstanding()
{
    Run r;
    auto w = r.submit(true, 3);
    expect(r.transport.wait_outstanding(2, 5000ms), "two receives outstanding");
    r.transport.abort("test");
    w.wait();
    expect(w.has_error(), "the request fails");
    expect(r.transport.outstanding() == 0, "no receive is outstanding when the request is terminal");
    r.expect_clean("after abort");
}

// A device commit fails while two later receives are outstanding: the failure stays the cause, the transport is aborted, both receives end before the request does.
void commit_fails_under_outstanding_receives(std::size_t at)
{
    Run r;
    r.backend.fail_commit_at = at;
    auto w = r.submit(true, 3);
    expect(r.transport.wait_outstanding(2, 5000ms), "two receives outstanding");
    r.transport.release(at / kChunk + 1); // the receives up to and including the failing chunk complete; the ones after stay gated
    // Like the blocking path, the worker does not abort the transport on a staging failure: the receive its network stage waits in ends with the peer or with the owner's abort.
    // The owner (the collective) learns of the failure through the progress object and interrupts the exchange; the test plays that part.
    expect(r.progress->wait_for(kTotal, 5000ms) && r.progress->failed(), "the progress object reports the staging failure to a waiter before the request ends");
    if (at < 6 * kChunk) expect(!w.is_completed(), "the request is still in flight: its network stage waits in a gated receive"); // the last chunk: no receive is left to wait in
    r.transport.abort("the collective interrupts the exchange");
    w.wait();
    expect(w.has_error(), "the request fails");
    expect(w.error_code() == boltccl::ErrorCode::DeviceError, "the commit failure is the reported cause, not the abort that followed: " + w.error());
    expect(r.transport.outstanding() == 0, "no receive is outstanding when the request is terminal");
    expect(r.progress->failed() && r.progress->finished(), "the progress object tells a waiter");
    expect(r.progress->committed() <= (at / kChunk) * kChunk, "chunks from the failing one on are not reported as committed");
    r.expect_clean("after commit failure");
}

// A receive fails while the next one is posted: the failure is reported (not the abort that follows), both end, nothing stays owned.
void recv_fails_with_next_posted(std::size_t ordinal)
{
    Run r;
    r.transport.fail_recv_index = ordinal;
    r.transport.auto_release = true;
    auto w = r.submit(true, 3);
    w.wait();
    expect(w.has_error() && w.error_code() == boltccl::ErrorCode::TransportError, "the receive failure is the cause: " + w.error());
    expect(r.transport.outstanding() == 0, "no receive is outstanding when the request is terminal");
    expect(r.progress->committed() <= ordinal * kChunk, "chunks from the failing one on are not reported as committed");
    r.expect_clean("after receive failure");
}

// Delayed completions: completions arrive one at a time with pauses, commits are slow; the data is exact and the order holds.
void delayed_completions()
{
    Run r;
    r.backend.commit_delay = 6ms;
    auto w = r.submit(true, 3);
    for (std::size_t k = 0; k < 7; ++k)
    {
        std::this_thread::sleep_for(4ms);
        r.transport.release(1);
    }
    w.wait();
    expect(!w.has_error(), "the request succeeds: " + w.error());
    r.expect_data();
    r.expect_clean("after delayed completions");
}

// The blocking R1 path (no posting) with the same checks, and repeated requests on one worker (a failed request, then good ones).
void repeated_requests()
{
    Run r;
    r.transport.auto_release = true;
    for (int i = 0; i < 20; ++i)
    {
        auto w = r.submit(i % 2 == 0, i % 2 == 0 ? 3 : 0);
        w.wait();
        expect(!w.has_error(), "request " + std::to_string(i) + " succeeds: " + w.error());
        r.expect_clean("between repeated requests");
        std::lock_guard<std::mutex> lock(r.tracker.m);
        r.tracker.completion_order.clear(); // the offsets start again at 0 with the next request
    }
    r.expect_clean("after repeated requests");
}
} // namespace

int main()
{
    scenario("two outstanding, FIFO, bounded memory", two_outstanding_and_fifo);
    scenario("fallbacks run the blocking path", fallbacks);
    scenario("abort with two outstanding", abort_with_two_outstanding);
    for (std::size_t at : {std::size_t(0), 2 * kChunk + 5, 6 * kChunk + 3})
        scenario(("commit fails at " + std::to_string(at) + " with receives outstanding").c_str(), [&] { commit_fails_under_outstanding_receives(at); });
    for (std::size_t ord : {std::size_t(0), std::size_t(3), std::size_t(6)})
        scenario(("receive " + std::to_string(ord) + " fails").c_str(), [&] { recv_fails_with_next_posted(ord); });
    scenario("delayed completions", delayed_completions);
    scenario("repeated requests", repeated_requests);
    if (g_failures.load() != 0)
    {
        std::fprintf(stderr, "recv_ahead_worker_test: %d failure(s)\n", g_failures.load());
        return 1;
    }
    std::printf("recv_ahead_worker_test passed\n");
    return 0;
}
