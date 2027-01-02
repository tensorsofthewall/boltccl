// Paced model of the send-ahead overlap mechanism (BOLTCCL_ALLREDUCE_SEND_AHEAD) on the pipelined all_reduce root. This proves that the mechanism removes the staging time from the send
// lane when the staging cost, the network pace and a communicator-wide lock are in the proportions the hardware profile reports; it says NOTHING about native speed (all delays are
// synthetic, nothing here touches a device or a link).
//
// Model (the numbers are per chunk and stand for one 2 MiB chunk; the chunks here are small, only the delays matter):
//   * the result send takes 1.2 ms in the transport (deadline based pacing, one sender);
//   * staging a result chunk out of the source takes 0.35 ms and the commit of a received chunk into the scratch takes 0.35 ms; BOTH hold ONE lock for their whole duration, like the
//     communicator-wide pinned block of CudaExternalAsyncBackend (stage_source_chunk and commit_destination_chunk), so a staging waits for a concurrent commit and vice versa;
//   * the contribution arrives at 1.0 ms per chunk (a little faster than the send lane drains, so the arrival rate is not what limits the result);
//   * the reduction of a chunk takes 0.05 ms.
// The measure is the root's send-lane time per chunk: (end of the last send - start of the first send) / chunks. Without send-ahead every result chunk is its own request, staged only
// after the previous request completed, so the lane time is the send plus the staging plus the hand-off (about 1.55 ms); with send-ahead the staging of chunk k+1 overlaps the send of
// chunk k and the lane time falls to the send (about 1.2 ms), a little more where the staging waits for the lock.
//
// Run without arguments: the program runs itself twice (`--mode off`, `--mode on`: the environment is read once per process), prints both numbers and checks them. Under a sanitizer the
// timing checks are skipped (the numbers are meaningless) and only the results are checked.

#include "communicator_debug.hpp"

#include <boltccl/async_transfer.hpp>
#include <boltccl/error.hpp>
#include <boltccl/transport.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
#define BOLTCCL_PACED_SANITIZED 1
#else
#define BOLTCCL_PACED_SANITIZED 0
#endif

namespace
{
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

constexpr std::size_t kChunk = 65536;
constexpr std::size_t kChunks = 48;
constexpr std::size_t kBytes = kChunks * kChunk;
constexpr std::size_t kElem = 4;
constexpr auto kSend = 1200us, kStage = 350us, kCommit = 350us, kArrive = 1000us, kReduce = 50us;
constexpr int kWarmup = 1, kRuns = 7;

// Deadline based pacing: sleeps until shortly before the deadline (the scheduler's timer slack is 50 to 100 us per sleep and would add up), then spins the rest.
void pace_until(Clock::time_point deadline)
{
    constexpr auto kSpin = 250us;
    if (deadline - Clock::now() > kSpin) std::this_thread::sleep_until(deadline - kSpin);
    while (Clock::now() < deadline) {}
}

std::uint8_t pat(std::size_t seed, std::size_t j) { return static_cast<std::uint8_t>(seed * 37 + j * 7 + (j >> 9) * 5 + 3); }

[[noreturn]] void die(const std::string &what)
{
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    std::fflush(stderr);
    std::_Exit(1);
}

// The shared lock: held for the whole copy by both the staging and the commit.
struct Pinned
{
    std::mutex m;
    std::atomic<std::int64_t> wait_ns{0};
    std::atomic<int> contended{0};
    void hold(Clock::duration d)
    {
        const auto t0 = Clock::now();
        std::unique_lock<std::mutex> lock(m, std::try_to_lock);
        if (!lock.owns_lock())
        {
            contended.fetch_add(1);
            lock.lock();
        }
        wait_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count());
        pace_until(Clock::now() + d);
    }
};

class Staged final : public boltccl::AsyncMemoryBackend
{
public:
    Staged(std::vector<std::uint8_t> &buffer, Pinned &pinned, Clock::duration stage, Clock::duration commit) : buffer_(buffer), pinned_(pinned), stage_(stage), commit_(commit) {}
    void stage_source_chunk(const boltccl::Chunk &chunk, void *staging) override
    {
        pinned_.hold(stage_);
        std::memcpy(staging, buffer_.data() + chunk.offset, chunk.size);
    }
    void commit_destination_chunk(const boltccl::Chunk &chunk, const void *staging) override
    {
        pinned_.hold(commit_);
        std::memcpy(buffer_.data() + chunk.offset, staging, chunk.size);
    }

private:
    std::vector<std::uint8_t> &buffer_;
    Pinned &pinned_;
    Clock::duration stage_, commit_;
};

class PacedTransport final : public boltccl::Transport
{
public:
    void send(const void *data, std::size_t bytes) override
    {
        const auto start = Clock::now();
        if (!first_send_) first_send_ = start;
        pace_until(start + kSend);
        const auto *p = static_cast<const std::uint8_t *>(data);
        sent_.insert(sent_.end(), p, p + bytes);
        last_send_end_ = Clock::now();
    }
    void recv(void *data, std::size_t bytes) override
    {
        if (!t_ref_) t_ref_ = Clock::now();
        const std::size_t at = received_;
        const auto arrival = *t_ref_ + kArrive * static_cast<long>(at / kChunk + 1);
        pace_until(arrival);
        auto *p = static_cast<std::uint8_t *>(data);
        for (std::size_t j = 0; j < bytes; ++j) p[j] = pat(7, at + j);
        received_ += bytes;
    }
    boltccl::TransportCapabilities capabilities() const noexcept override { return {}; }
    std::string peer_name() const override { return "paced"; }
    double lane_us_per_chunk() const { return std::chrono::duration<double, std::micro>(last_send_end_ - *first_send_).count() / static_cast<double>(kChunks); }
    std::vector<std::uint8_t> sent_;

private:
    std::optional<Clock::time_point> first_send_, t_ref_;
    Clock::time_point last_send_end_;
    std::size_t received_ = 0;
};

struct Outcome
{
    double lane_us = 0, total_ms = 0, lock_wait_us = 0;
    int contended = 0;
};

Outcome run_once(Clock::duration stage_delay, Clock::duration commit_delay)
{
    std::vector<std::uint8_t> scratch(kBytes, 0), primary(kBytes);
    for (std::size_t j = 0; j < kBytes; ++j) primary[j] = pat(1, j);
    Pinned pinned;
    Staged scratch_backend(scratch, pinned, stage_delay, commit_delay), primary_backend(primary, pinned, stage_delay, commit_delay);
    PacedTransport transport;
    boltccl::TensorCommWorker worker(2, boltccl::TensorCommWorker::kUnboundedAdmission, /*duplex=*/true);
    const auto t0 = Clock::now();
    boltccl::detail::run_n2_all_reduce_pipeline(
        worker, transport, true, scratch_backend, primary_backend, kBytes, kChunk, kElem,
        [&](std::size_t off, std::size_t elements) {
            pace_until(Clock::now() + kReduce);
            for (std::size_t i = 0; i < elements; ++i)
            {
                std::uint32_t a, b;
                std::memcpy(&a, primary.data() + off + i * kElem, kElem);
                std::memcpy(&b, scratch.data() + off + i * kElem, kElem);
                a += b;
                std::memcpy(primary.data() + off + i * kElem, &a, kElem);
            }
        },
        "all_reduce", [](const std::string &why) { die("unexpected abort: " + why); });
    const double total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    // The result: every element is the wrapping sum of the two contributions.
    if (transport.sent_.size() != kBytes) die("the result is incomplete");
    for (std::size_t i = 0; i < kBytes / kElem; ++i)
    {
        std::uint32_t a, b, got;
        std::uint8_t pa[kElem], pb[kElem];
        for (std::size_t k = 0; k < kElem; ++k) pa[k] = pat(1, i * kElem + k), pb[k] = pat(7, i * kElem + k);
        std::memcpy(&a, pa, kElem);
        std::memcpy(&b, pb, kElem);
        std::memcpy(&got, transport.sent_.data() + i * kElem, kElem);
        if (got != a + b) die("wrong result at element " + std::to_string(i));
    }
    return {transport.lane_us_per_chunk(), total_ms, pinned.wait_ns.load() / 1e3, pinned.contended.load()};
}

int child(const std::string &mode)
{
    ::setenv("BOLTCCL_ALLREDUCE_RECV_AHEAD", "1", 1);
    // "base": send-ahead on with no staging and commit cost at all: what the harness itself (worker hand-offs, memcpy, timer) adds to the 1.2 ms send; the staging is hidden when "on" is as
    // close to it as the hand-off allows.
    ::setenv("BOLTCCL_ALLREDUCE_SEND_AHEAD", mode == "off" ? "0" : "1", 1);
    const bool free_copies = mode == "base";
    ::setenv("BOLTCCL_ALLREDUCE_TIMING", "1", 1); // the effective mode is printed by the library; the parent reads it
    std::vector<double> lanes, totals, waits;
    int contended = 0;
    for (int i = 0; i < kWarmup + kRuns; ++i)
    {
        const Outcome o = run_once(free_copies ? Clock::duration::zero() : Clock::duration(kStage), free_copies ? Clock::duration::zero() : Clock::duration(kCommit));
        if (i < kWarmup) continue;
        lanes.push_back(o.lane_us);
        totals.push_back(o.total_ms);
        waits.push_back(o.lock_wait_us);
        contended += o.contended;
    }
    std::sort(lanes.begin(), lanes.end());
    std::sort(totals.begin(), totals.end());
    std::sort(waits.begin(), waits.end());
    std::printf("PACED mode=%s lane_us_per_chunk_median=%.1f min=%.1f max=%.1f total_ms_median=%.2f lock_wait_us_median=%.1f contended_total=%d\n", mode.c_str(), lanes[lanes.size() / 2], lanes.front(),
                lanes.back(), totals[totals.size() / 2], waits[waits.size() / 2], contended);
    return 0;
}

double read_lane(const std::string &command, const std::string &mode, std::string &line_out)
{
    std::FILE *p = ::popen(command.c_str(), "r");
    if (!p) die("popen failed");
    char buf[1024];
    double lane = -1;
    std::string timing_modes;
    while (std::fgets(buf, sizeof buf, p))
    {
        const std::string line = buf;
        if (line.rfind("PACED mode=" + mode, 0) == 0)
        {
            line_out = line;
            std::sscanf(line.c_str() + line.find("lane_us_per_chunk_median=") + 25, "%lf", &lane);
        }
        if (line.find("[boltccl_allreduce_timing]") != std::string::npos) timing_modes = line;
    }
    const int rc = ::pclose(p);
    if (rc != 0) die("the " + mode + " child failed, rc " + std::to_string(rc));
    if (lane < 0) die("the " + mode + " child printed no result");
    // The library reports the effective mode in its timing line (stderr is merged by the caller's redirect).
    const std::string want = mode == "off" ? "send_mode=0" : "send_mode=1";
    if (timing_modes.find(want) == std::string::npos) die("the timing line does not report " + want + ": " + timing_modes);
    return lane;
}
} // namespace

int main(int argc, char **argv)
{
    if (argc == 3 && std::string(argv[1]) == "--mode") return child(argv[2]);
    if (argc != 1)
    {
        std::fprintf(stderr, "usage: send_ahead_paced_test [--mode off|on]\n");
        return 2;
    }
    const std::string self = argv[0];
    std::string off_line, on_line, base_line;
    const double off = read_lane("'" + self + "' --mode off 2>&1", "off", off_line);
    const double on = read_lane("'" + self + "' --mode on 2>&1", "on", on_line);
    const double base = read_lane("'" + self + "' --mode base 2>&1", "base", base_line);
    std::printf("%s%s%s", off_line.c_str(), on_line.c_str(), base_line.c_str());
    std::printf("send-lane time per chunk: off %.1f us, on %.1f us (saved %.1f us), harness floor with free copies %.1f us; model: %.0f us send + %.0f us staging + %.0f us commit per chunk\n", off, on, off - on, base,
                std::chrono::duration<double, std::micro>(kSend).count(), std::chrono::duration<double, std::micro>(kStage).count(), std::chrono::duration<double, std::micro>(kCommit).count());
#if BOLTCCL_PACED_SANITIZED
    std::printf("sanitizer build: timing checks skipped\n");
#else
    // A virtualized CI runner appears to wake a sleeping thread only about every 10 ms (the macOS 15 hosted runner measured 10.1 and 10.3 ms per chunk; a hosted Linux runner and a real Mac measure about 1.4 ms): the workflow sets this there and the timing checks run on the Linux runner and on real hardware.
    if (std::getenv("BOLTCCL_SKIP_TIMING_CHECKS") != nullptr)
    {
        std::printf("timing checks skipped (BOLTCCL_SKIP_TIMING_CHECKS)\n");
        std::printf("send_ahead_paced_test passed\n");
        return 0;
    }
    if (!(base >= 1150.0 && base <= 1500.0)) die("the harness floor must be the send time plus a small hand-off, got " + std::to_string(base));
    if (!(off - base >= 300.0)) die("without send-ahead the staging (0.35 ms) must show in the lane time: off " + std::to_string(off) + " floor " + std::to_string(base));
    if (!(on - base <= 150.0)) die("with send-ahead the staging and the lock waits must be hidden behind the send: on " + std::to_string(on) + " floor " + std::to_string(base));
    if (!(off - on >= 300.0)) die("send-ahead must remove at least 0.3 ms per chunk, saved " + std::to_string(off - on));
#endif
    std::printf("send_ahead_paced_test passed\n");
    return 0;
}
