// Send-ahead at the worker level: one staged Send request whose chunks are released one by one through a detail::SendGate (BOLTCCL_ALLREDUCE_SEND_AHEAD, the pipelined all_reduce root).
//
// Properties checked, with no executor to rescue a stuck worker (every scenario runs under a deadline that fails the process instead of blocking it):
//   * a chunk is staged only after the gate released it, FIFO and byte-exact on the transport, at most two chunks staged and not yet sent (pool depth 2);
//   * staging of chunk k+1 runs while chunk k is inside the transport (the overlap this request exists for);
//   * a closed gate fails the request and wakes a staging stage that waits for a chunk (no slot is held while waiting, so a cancelled pool never strands it);
//   * close() after everything was released does nothing (a complete request must not lose released chunks);
//   * a network failure, a staging failure, the worker's abort and the worker's destruction all end the request while the staging stage is waiting for the gate;
//   * a staging failure is visible through the gate while the network stage is still inside the transport.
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
#include <string>
#include <thread>
#include <vector>

using namespace std::chrono_literals;

namespace
{
constexpr std::size_t kChunk = 4096;
constexpr std::size_t kTotal = 5 * kChunk + 1000; // six chunks, the last partial
constexpr std::size_t kChunks = 6;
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

// Ends the process when a scenario is still running after `limit`: a hang is a failure, never a stuck test.
class Deadline
{
public:
    explicit Deadline(std::chrono::milliseconds limit) : thread_([this, limit] {
        std::unique_lock<std::mutex> lock(m_);
        if (!cv_.wait_for(lock, limit, [&] { return done_; }))
        {
            std::fprintf(stderr, "STALLED [%s]: not finished within %lld ms\n", g_scenario.c_str(), static_cast<long long>(limit.count()));
            std::fflush(stderr);
            std::_Exit(124);
        }
    })
    {
    }
    ~Deadline()
    {
        {
            std::lock_guard<std::mutex> lock(m_);
            done_ = true;
        }
        cv_.notify_all();
        thread_.join();
    }

private:
    std::mutex m_;
    std::condition_variable cv_;
    bool done_ = false;
    std::thread thread_;
};

// A source whose chunks may only be staged after the gate released them; counts what is staged and not yet sent.
class Source final : public boltccl::AsyncMemoryBackend
{
public:
    explicit Source(std::shared_ptr<boltccl::detail::SendGate> gate) : gate_(std::move(gate)) {}
    void stage_source_chunk(const boltccl::Chunk &chunk, void *staging) override
    {
        {
            std::lock_guard<std::mutex> lock(m);
            if (gate_->released() < chunk.offset + chunk.size) ++early;
            staged.push_back(chunk.offset);
            ++staged_total;
            max_unsent = std::max(max_unsent, staged_total - sent_total);
            cv.notify_all();
        }
        if (fail_stage_at != kNone && fail_stage_at >= chunk.offset && fail_stage_at < chunk.offset + chunk.size) throw boltccl::Error(boltccl::ErrorCode::DeviceError, "injected staging failure");
        auto *p = static_cast<std::uint8_t *>(staging);
        for (std::size_t j = 0; j < chunk.size; ++j) p[j] = pat(chunk.offset + j);
    }
    void commit_destination_chunk(const boltccl::Chunk &, const void *) override { std::abort(); }
    bool wait_staged(std::size_t n, std::chrono::milliseconds limit)
    {
        std::unique_lock<std::mutex> lock(m);
        return cv.wait_for(lock, limit, [&] { return staged.size() >= n; });
    }
    std::size_t staged_count()
    {
        std::lock_guard<std::mutex> lock(m);
        return staged.size();
    }
    std::mutex m;
    std::condition_variable cv;
    std::vector<std::size_t> staged;
    std::size_t staged_total = 0, sent_total = 0, max_unsent = 0;
    int early = 0; // chunks staged before the gate released them
    std::size_t fail_stage_at = kNone;

private:
    std::shared_ptr<boltccl::detail::SendGate> gate_;
};

// The sends are gated by the test (`allow`), recorded in order, and ended by abort(); `fail_send_index` makes that send throw.
class Transport final : public boltccl::Transport
{
public:
    explicit Transport(Source &source) : source_(source) {}
    std::size_t fail_send_index = kNone;
    bool free_running = false;

    void send(const void *data, std::size_t bytes) override
    {
        std::unique_lock<std::mutex> lock(m_);
        const std::size_t index = sizes_.size();
        entered_ = index + 1;
        cv_.notify_all();
        cv_.wait(lock, [&] { return aborted_ || free_running || allowed_ > index; });
        if (aborted_) throw boltccl::Error(boltccl::ErrorCode::Aborted, "aborted: transport aborted");
        if (index == fail_send_index) throw boltccl::Error(boltccl::ErrorCode::TransportError, "injected send failure");
        const auto *p = static_cast<const std::uint8_t *>(data);
        const std::size_t at = bytes_.size();
        for (std::size_t j = 0; j < bytes; ++j)
            if (p[j] != pat(at + j)) ++corrupt_;
        bytes_.insert(bytes_.end(), p, p + bytes);
        sizes_.push_back(bytes);
        {
            std::lock_guard<std::mutex> sl(source_.m);
            ++source_.sent_total;
        }
        cv_.notify_all();
    }
    void recv(void *, std::size_t) override { std::abort(); }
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
    void allow(std::size_t n)
    {
        {
            std::lock_guard<std::mutex> lock(m_);
            allowed_ += n;
        }
        cv_.notify_all();
    }
    bool wait_entered(std::size_t n, std::chrono::milliseconds limit)
    {
        std::unique_lock<std::mutex> lock(m_);
        return cv_.wait_for(lock, limit, [&] { return entered_ >= n; });
    }
    std::vector<std::size_t> sizes()
    {
        std::lock_guard<std::mutex> lock(m_);
        return sizes_;
    }
    std::size_t total_sent()
    {
        std::lock_guard<std::mutex> lock(m_);
        return bytes_.size();
    }
    int corrupt() const { return corrupt_; }

private:
    Source &source_;
    std::mutex m_;
    std::condition_variable cv_;
    std::vector<std::size_t> sizes_;
    std::vector<std::uint8_t> bytes_;
    std::size_t allowed_ = 0, entered_ = 0;
    int corrupt_ = 0;
    bool aborted_ = false;
};

struct Run
{
    std::shared_ptr<boltccl::detail::SendGate> gate = std::make_shared<boltccl::detail::SendGate>(kTotal);
    Source source{gate};
    Transport transport{source};
    std::unique_ptr<boltccl::TensorCommWorker> worker = std::make_unique<boltccl::TensorCommWorker>(2, boltccl::TensorCommWorker::kUnboundedAdmission, /*duplex=*/true);

    boltccl::TransferWork submit()
    {
        boltccl::TransferRequest r;
        r.transfer_id = 1;
        r.direction = boltccl::TransferDirection::Send;
        r.backend = &source;
        r.transport = &transport;
        r.total_bytes = kTotal;
        r.chunk_hint = kChunk;
        r.pool_depth = 2;
        r.gate = gate;
        return worker->enqueue(r);
    }
    void release_chunk(std::size_t k) { gate->release_to(std::min(kTotal, (k + 1) * kChunk)); }
};

bool finishes(boltccl::TransferWork &work, std::chrono::milliseconds limit) { return work.wait_for(limit); }

void scenario(const char *name, const std::function<void()> &body)
{
    g_scenario = name;
    Deadline deadline(60s);
    body();
    std::printf("done %s\n", name);
}

// Chunks are released one by one: none is staged early, the sends are FIFO and exact, at most two are staged and unsent, and the work ends successfully.
void gated_flow()
{
    Run run;
    run.transport.free_running = true;
    auto work = run.submit();
    std::this_thread::sleep_for(50ms);
    expect(run.source.staged_count() == 0, "nothing is staged before the first release");
    for (std::size_t k = 0; k < kChunks; ++k)
    {
        run.release_chunk(k);
        expect(run.source.wait_staged(k + 1, 5s), "chunk " + std::to_string(k) + " is staged after its release");
    }
    expect(finishes(work, 10s), "the request ends");
    expect(!work.has_error(), "no error: " + work.error());
    const auto sizes = run.transport.sizes();
    expect(sizes.size() == kChunks, "one send per chunk");
    for (std::size_t k = 0; k < sizes.size() && k < kChunks; ++k) expect(sizes[k] == std::min(kChunk, kTotal - k * kChunk), "send " + std::to_string(k) + " has the chunk's size");
    expect(run.transport.corrupt() == 0, "the bytes are exact and in order");
    expect(run.source.early == 0, "no chunk was staged before the gate released it");
    expect(run.source.max_unsent <= 2, "at most two chunks staged and not yet sent, got " + std::to_string(run.source.max_unsent));
}

// All chunks released at once, send 0 held in the transport: chunk 1 is staged while chunk 0 is on the wire, and chunk 2 is not (two slots).
void staging_overlaps_the_network()
{
    Run run;
    auto work = run.submit();
    run.gate->release_to(kTotal);
    expect(run.transport.wait_entered(1, 5s), "send 0 reached the transport");
    expect(run.source.wait_staged(2, 5s), "chunk 1 is staged while chunk 0 is inside the transport");
    std::this_thread::sleep_for(100ms);
    expect(run.source.staged_count() == 2, "chunk 2 waits for a slot (two slots), staged " + std::to_string(run.source.staged_count()));
    run.transport.allow(kChunks);
    expect(finishes(work, 10s), "the request ends");
    expect(!work.has_error(), "no error: " + work.error());
    expect(run.transport.sizes().size() == kChunks && run.transport.corrupt() == 0, "all chunks sent exactly");
}

// close() after the whole payload was released is a no-op: released chunks that were not staged yet are still sent.
void close_after_full_release_is_a_noop()
{
    Run run;
    auto work = run.submit();
    run.release_chunk(kChunks - 1);
    expect(run.transport.wait_entered(1, 5s), "send 0 reached the transport");
    run.gate->close();
    expect(!run.gate->closed(), "a gate that released everything cannot be closed");
    run.transport.allow(kChunks);
    expect(finishes(work, 10s), "the request ends");
    expect(!work.has_error(), "no error: " + work.error());
    expect(run.transport.sizes().size() == kChunks && run.transport.total_sent() == kTotal, "every released chunk was sent");
}

// The owner closes the gate before it released everything: the staging stage that waits for the next chunk wakes and the request fails (Aborted: a consequence, never a cause).
void close_wakes_the_waiting_stage()
{
    Run run;
    run.transport.free_running = true;
    auto work = run.submit();
    run.release_chunk(0);
    expect(run.source.wait_staged(1, 5s), "chunk 0 is staged");
    run.gate->close();
    expect(finishes(work, 10s), "a closed gate ends the request");
    expect(work.has_error() && work.error_code() == boltccl::ErrorCode::Aborted, "the request fails with Aborted: " + work.error());
    expect(run.source.staged_count() == 1, "nothing was staged after the close");
    run.worker->wait_idle();
    expect(!run.worker->busy(), "the worker is idle again");
}

// The worker's abort wakes a staging stage that waits for the owner (nobody else will).
void worker_abort_wakes_the_waiting_stage(bool release_first)
{
    Run run;
    auto work = run.submit();
    if (release_first)
    {
        run.release_chunk(0);
        expect(run.transport.wait_entered(1, 5s), "send 0 reached the transport");
    }
    else
        std::this_thread::sleep_for(50ms); // the staging stage waits for chunk 0
    run.worker->abort("test abort");
    run.transport.abort("test abort"); // the owner interrupts the transport as the communicator's abort does
    expect(finishes(work, 10s), "the worker's abort ends the request");
    expect(work.has_error() && work.error_code() == boltccl::ErrorCode::Aborted, "the request ends with Aborted: " + work.error());
}

// A send fails in the network stage while the staging stage waits for the gate: the request fails with the transport error (the cause) and the staging stage does not stay behind.
void network_failure_wakes_the_waiting_stage()
{
    Run run;
    run.transport.fail_send_index = 0;
    run.transport.free_running = true;
    auto work = run.submit();
    run.release_chunk(0);
    expect(finishes(work, 10s), "a failed send ends the request although the gate was never completed");
    expect(work.has_error() && work.error_code() == boltccl::ErrorCode::TransportError, "the transport error is the cause: " + work.error());
    expect(run.gate->closed(), "the failure closed the gate");
    expect(run.gate->failed_at() == 0, "the failure point is chunk 0, got " + std::to_string(run.gate->failed_at()));
    run.worker->wait_idle();
    expect(!run.worker->busy(), "the worker is idle again");
}

// A send fails while the staging stage waits for a free slot (two slots, chunks 0 and 1 are out, chunk 2 is waiting): the cancelled pool wakes the staging stage with an error that is a
// CONSEQUENCE of the send's failure. It must not be reported to the owner as a staging failure (the owner would abort the communicator first and the transport error, the cause, would be
// reported as Aborted).
void network_failure_is_not_reported_as_a_staging_failure()
{
    Run run;
    run.transport.fail_send_index = 0;
    auto work = run.submit();
    run.gate->release_to(kTotal);
    expect(run.transport.wait_entered(1, 5s), "send 0 reached the transport");
    expect(run.source.wait_staged(2, 5s), "chunk 1 is staged");
    std::this_thread::sleep_for(100ms); // chunk 2's staging stage is now waiting for a slot
    run.transport.allow(1);             // send 0 fails
    expect(finishes(work, 10s), "the request ends");
    expect(work.has_error() && work.error_code() == boltccl::ErrorCode::TransportError, "the transport error is the cause, not an abort: " + work.error());
    expect(!run.gate->stage_failed(), "the woken staging stage's error is a consequence and is not a staging failure");
}

// The staging stage fails on chunk 1 while chunk 0 is blocked in the transport: the gate tells the owner (the network stage never returns by itself); after the owner interrupts the
// transport the device error is the cause and the failure point is chunk 1.
void staging_failure_is_visible_while_the_network_is_blocked()
{
    Run run;
    run.source.fail_stage_at = kChunk;
    auto work = run.submit();
    run.release_chunk(0);
    expect(run.transport.wait_entered(1, 5s), "send 0 reached the transport"); // only then may chunk 1 be released and fail: the network stage must really be inside the transport
    run.gate->release_to(kTotal);
    bool seen = false;
    for (int i = 0; i < 500 && !seen; ++i)
    {
        seen = run.gate->stage_failed();
        if (!seen) std::this_thread::sleep_for(10ms);
    }
    expect(seen, "the staging failure is visible through the gate");
    expect(!work.is_completed(), "the request is still blocked in the transport");
    expect(run.gate->failed_at() == kChunk, "the failure point is chunk 1, got " + std::to_string(run.gate->failed_at()));
    run.transport.abort("the owner interrupts the exchange");
    expect(finishes(work, 10s), "the request ends once the transport was interrupted");
    expect(work.has_error() && work.error_code() == boltccl::ErrorCode::DeviceError, "the device error is the cause: " + work.error());
}

// Destroying the worker while a gated request waits for its first chunk returns (the shutdown closes the gate; the transport was never entered).
void destruction_wakes_the_waiting_stage()
{
    Run run;
    auto work = run.submit();
    std::this_thread::sleep_for(50ms);
    std::thread destroyer([&] { run.worker.reset(); });
    destroyer.join();
    expect(run.worker == nullptr, "the worker was destroyed");
    expect(run.transport.sizes().empty(), "nothing was sent");
}

// A request admitted after the worker was aborted is refused (nothing is staged, nothing is queued behind the gate).
void request_after_abort_fails()
{
    Run run;
    run.worker->abort("early abort");
    bool refused = false;
    try
    {
        auto work = run.submit();
        refused = work.wait_for(10s) && work.has_error();
    }
    catch (const boltccl::Error &e)
    {
        refused = e.code() == boltccl::ErrorCode::Aborted;
    }
    expect(refused, "a request admitted after the abort is refused with Aborted");
    expect(run.source.staged_count() == 0, "nothing was staged");
}

// The same worker serves the next request after a failed one (the cancelled pool was discarded, the gate registration cleared).
void worker_recovers()
{
    Run bad;
    bad.transport.fail_send_index = 1;
    bad.transport.free_running = true;
    auto w1 = bad.submit();
    bad.gate->release_to(kTotal);
    expect(finishes(w1, 10s) && w1.has_error(), "the first request fails");
    bad.worker->wait_idle();
    // a second request on the same worker with a fresh source, gate and transport
    auto gate = std::make_shared<boltccl::detail::SendGate>(kTotal);
    Source source(gate);
    Transport transport(source);
    transport.free_running = true;
    boltccl::TransferRequest r;
    r.transfer_id = 2;
    r.direction = boltccl::TransferDirection::Send;
    r.backend = &source;
    r.transport = &transport;
    r.total_bytes = kTotal;
    r.chunk_hint = kChunk;
    r.pool_depth = 2;
    r.gate = gate;
    auto w2 = bad.worker->enqueue(r);
    gate->release_to(kTotal);
    expect(finishes(w2, 10s), "the second request ends");
    expect(!w2.has_error(), "and succeeds: " + w2.error());
    expect(transport.sizes().size() == kChunks && transport.corrupt() == 0, "exact bytes");
}
} // namespace

int main()
{
    scenario("gated flow", gated_flow);
    scenario("staging overlaps the network", staging_overlaps_the_network);
    scenario("close after full release is a no-op", close_after_full_release_is_a_noop);
    scenario("close wakes the waiting stage", close_wakes_the_waiting_stage);
    scenario("worker abort wakes the waiting stage (nothing released)", [] { worker_abort_wakes_the_waiting_stage(false); });
    scenario("worker abort wakes the waiting stage (chunk 0 in the transport)", [] { worker_abort_wakes_the_waiting_stage(true); });
    scenario("network failure wakes the waiting stage", network_failure_wakes_the_waiting_stage);
    scenario("a network failure is not reported as a staging failure", network_failure_is_not_reported_as_a_staging_failure);
    scenario("staging failure is visible while the network is blocked", staging_failure_is_visible_while_the_network_is_blocked);
    scenario("destruction wakes the waiting stage", destruction_wakes_the_waiting_stage);
    scenario("a request after the abort fails", request_after_abort_fails);
    scenario("the worker recovers after a failed request", worker_recovers);
    if (g_failures.load() != 0)
    {
        std::fprintf(stderr, "send_ahead_worker_test: %d failure(s)\n", g_failures.load());
        return 1;
    }
    std::printf("send_ahead_worker_test passed\n");
    return 0;
}
