// Communicator probe: process-per-rank measurement of the modern N=2 Communicator on host memory (two hosts or loopback).
//
//   communicator_probe --rank R --peers <ip0:port0,ip1:port1> --ops p2p,simul,stream01,stream10,allreduce,allgather,broadcast0,broadcast1,barrier
//                      [--sizes 64,4096,...] [--iters N] [--label NAME] [--samples PATH] [--mem host|metal|cuda] [--timeout-s N]
//                      [--budget-mib N] [--expect-transport tcp|native]
// Timing boundaries, the payload that is counted and the derived figures: docs/benchmarks/end-to-end.md.
//
// Why a new probe: small_message_latency has no broadcast or barrier, verifies only p2p, and does not separate submission from completion.
// Every (op, size) point here
//   * starts with an UNTIMED correctness round that checks the real result contents (and a barrier checks that it really waits for the late rank),
//   * is timed with the caller-side split: submit_us (the API call returns a Work), wait_us (Work::wait), total_us,
//   * ends with a second untimed verification, so a corruption that only appears after many iterations is caught,
//   * reports both ranks (each rank prints its own JSON line; clocks are never compared across hosts).
// Definitions (all on the printing rank's own steady clock):
//   p2p        round trip: rank 0 send+wait then recv+wait; rank 1 recv+wait then send+wait. total = one full round trip as seen by that rank.
//   simul      both ranks post a send and a recv, then wait both (one exchange).
//   streamXY   rank X sends `window` messages of `bytes` back to back to rank Y, then waits for its sends; Y receives them all and returns a 1-byte
//              acknowledgement. Reported per batch on the sender: sender_complete (all sends terminal), acked (ack received) and acked minus half a
//              calibrated 64-byte round trip. The receiver reports its own first-post-to-last-complete time. Payload only (no framing) is counted.
//   streambi   both ranks post `window` receives and `window` sends, then wait for all: traffic is window*bytes each way at once.
//   allreduce  in-place Float32 SUM of bytes/4 elements. The buffer is not restored between timed calls (values may overflow to infinity); the
//              result is checked in the untimed verification rounds, which restore it.
//   allgather  every rank contributes `bytes`, both receive 2*bytes (traffic: bytes each way).
//   broadcastN root N sends `bytes` to the other rank. In a free-running loop this is a LOCAL completion (the root's sends finish when the bytes are in the kernel,
//              the receiver's receives can find data already arrived), i.e. a pipelined throughput figure, not a latency.
//   bcastpp    broadcast with root 0 then broadcast with root 1 per iteration: a round trip, the latency form of broadcast.
//   barrier    Communicator::barrier().
// Output: one JSON object per line on each rank's stdout: "meta" (build identity and units), "init", "calibration", then one line per (op, size). All durations are microseconds.
// --timeout-s (default 1800) bounds the whole run: the process exits with status 5 if it has not finished, so a dead peer cannot hang a run forever.
// The operation list never combines an unsupported operation and size. Internal trace sites are enabled by the library with BOLTCCL_LATENCY_TRACE.

#include <boltccl/communicator.hpp>
#include <boltccl/error.hpp>
#include "../src/core/communicator_debug.hpp"
#include "probe_verify.hpp"
#ifdef PROBE_LINK_STATS
#include "../src/transport/verbs/link.hpp"
#endif
#ifdef PROBE_METAL
#include "probe_metal_buffer.hpp"
#endif
#ifdef PROBE_CUDA
#include <boltccl/cuda_support.hpp>
#include <cuda_runtime.h>
#endif

#include <sys/resource.h>
#ifdef __linux__
#include <dirent.h>
#include <sys/prctl.h>
#include <unistd.h>
#endif

#ifndef PROBE_VERSION
#define PROBE_VERSION "unknown"
#endif
#ifndef PROBE_BUILD_TYPE
#define PROBE_BUILD_TYPE "unknown"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;
using boltccl::BufferView;
using boltccl::DataType;
using boltccl::MemoryKind;

namespace
{

std::vector<std::string> split(const std::string &s, char sep)
{
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, sep))
        if (!item.empty()) out.push_back(item);
    return out;
}

double us_between(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::micro>(b - a).count(); }

struct Usage
{
    double cpu_user = 0, cpu_sys = 0;
    long nvcsw = 0, nivcsw = 0;
    long maxrss_kb = 0;
};

Usage usage()
{
    rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    Usage u;
    u.cpu_user = ru.ru_utime.tv_sec + ru.ru_utime.tv_usec * 1e-6;
    u.cpu_sys = ru.ru_stime.tv_sec + ru.ru_stime.tv_usec * 1e-6;
    u.nvcsw = ru.ru_nvcsw;
    u.nivcsw = ru.ru_nivcsw;
    u.maxrss_kb = ru.ru_maxrss;
    return u;
}

// This rank's memory kind (--mem). host: ordinary memory. metal: MemoryKind::MetalShared over ordinary CPU-visible memory (the library's MetalShared provider is the host
// provider; real MTLBuffer contents are plain CPU pointers). cuda: MemoryKind::Cuda device buffers (one device twin per host vector, uploaded/downloaded only OUTSIDE the
// timed regions); needs the PROBE_CUDA build, which links the optional CUDA component and registers its provider.
enum class Mem { Host, Metal, Cuda };
Mem g_mem = Mem::Host;
std::map<const void *, std::pair<void *, std::size_t>> g_dev; // host pointer -> (device twin, its size); host vectors are freed between points and their addresses reused
std::size_t g_budget = 0;                                     // --budget-mib in bytes; 0 = the fixed iteration table

BufferView host(void *p, std::size_t bytes)
{
    if (g_mem == Mem::Metal)
    {
#ifdef PROBE_METAL
        auto &slot = g_dev[p];
        if (slot.first && slot.second < bytes)
        {
            probe::metal_shared_free(slot.first);
            slot = {nullptr, 0};
        }
        if (!slot.first)
        {
            slot = {probe::metal_shared_alloc(std::max<std::size_t>(bytes, 1)), std::max<std::size_t>(bytes, 1)};
            if (!slot.first) { std::fprintf(stderr, "MTLBuffer allocation failed\n"); std::_Exit(4); }
        }
        return {MemoryKind::MetalShared, slot.first, bytes, -1};
#else
        return {MemoryKind::MetalShared, p, bytes, -1}; // no Metal build: ordinary CPU memory under the MetalShared kind
#endif
    }
#ifdef PROBE_CUDA
    if (g_mem == Mem::Cuda)
    {
        auto &slot = g_dev[p];
        if (slot.first && slot.second < bytes)
        {
            cudaFree(slot.first);
            slot = {nullptr, 0};
        }
        if (!slot.first)
        {
            if (cudaMalloc(&slot.first, std::max<std::size_t>(bytes, 1)) != cudaSuccess) { std::fprintf(stderr, "cudaMalloc failed\n"); std::_Exit(4); }
            slot.second = std::max<std::size_t>(bytes, 1);
        }
        return {MemoryKind::Cuda, slot.first, bytes, 0};
    }
#endif
    return {MemoryKind::Host, p, bytes, -1};
}

void up(const void *p, std::size_t bytes)
{
#ifdef PROBE_CUDA
    if (g_mem == Mem::Cuda)
    {
        host(const_cast<void *>(p), bytes);
        cudaMemcpy(g_dev[p].first, p, bytes, cudaMemcpyHostToDevice);
        cudaDeviceSynchronize();
    }
#endif
#ifdef PROBE_METAL
    if (g_mem == Mem::Metal)
    {
        host(const_cast<void *>(p), bytes);
        std::memcpy(g_dev[p].first, p, bytes);
    }
#endif
    (void)p; (void)bytes;
}

void down(void *p, std::size_t bytes)
{
#ifdef PROBE_CUDA
    if (g_mem == Mem::Cuda)
    {
        host(p, bytes);
        cudaMemcpy(p, g_dev[p].first, bytes, cudaMemcpyDeviceToHost);
        cudaDeviceSynchronize();
    }
#endif
#ifdef PROBE_METAL
    if (g_mem == Mem::Metal)
    {
        host(p, bytes);
        std::memcpy(p, g_dev[p].first, bytes);
    }
#endif
    (void)p; (void)bytes;
}

struct Series
{
    std::vector<double> total, submit, wait, extra1, extra2; // extra1/2: stream-only columns
    void reserve(std::size_t n) { total.reserve(n); submit.reserve(n); wait.reserve(n); }
};

double pct(std::vector<double> v, double q)
{
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, static_cast<std::size_t>(q * v.size()))];
}

std::string stats_json(const char *name, const std::vector<double> &v)
{
    if (v.empty()) return std::string();
    double sum = 0;
    for (double x : v) sum += x;
    char buf[400];
    std::snprintf(buf, sizeof buf, "\"%s\":{\"median\":%.2f,\"p25\":%.2f,\"p75\":%.2f,\"p95\":%.2f,\"p99\":%.2f,\"min\":%.2f,\"max\":%.2f,\"mean\":%.2f}", name, pct(v, 0.5),
                  pct(v, 0.25), pct(v, 0.75), pct(v, 0.95), pct(v, 0.99), pct(v, 0.0), pct(v, 0.9999), sum / v.size());
    return buf;
}

[[noreturn]] void fail(const std::string &what)
{
    std::fprintf(stderr, "VERIFY FAILED %s\n", what.c_str());
    std::fflush(stderr);
    std::_Exit(3);
}

// Deterministic content, distinct per rank, per message and per byte, so a swapped, truncated or stale buffer is detected.
std::uint8_t pat(std::size_t rank, std::size_t msg, std::size_t j) { return static_cast<std::uint8_t>(rank * 37 + msg * 31 + j * 7 + (j >> 8) * 13 + 1); }

void fill_pat(std::vector<std::uint8_t> &v, std::size_t rank, std::size_t msg)
{
    for (std::size_t j = 0; j < v.size(); ++j) v[j] = pat(rank, msg, j);
    up(v.data(), v.size());
}

void zero(std::vector<std::uint8_t> &v)
{
    std::fill(v.begin(), v.end(), 0);
    up(v.data(), v.size());
}

void check_pat(std::vector<std::uint8_t> &v, std::size_t rank, std::size_t msg, const std::string &what)
{
    down(v.data(), v.size());
    for (std::size_t j = 0; j < v.size(); ++j)
        if (v[j] != pat(rank, msg, j)) fail(what + " first mismatch at byte " + std::to_string(j));
}

struct Context
{
    boltccl::Communicator &comm;
    std::size_t rank;
    std::size_t peer;
    bool leader;
    std::string label;
    std::FILE *samples = nullptr;
    double half_rtt_us = 0; // calibrated from a 64-byte p2p, used only to correct the stream ack leg
    struct Link
    {
        bool native = false;
        unsigned long long credit_stalls = 0, data_sent = 0, msgs_sent = 0;
        unsigned long long msgs_received = 0, data_segments = 0, window_msgs = 0, credit_msgs = 0;
        unsigned max_sends = 0, max_recvs = 0, max_in_flight = 0;
        unsigned long long wire_bytes = 0; // set by name: the members above are filled by position
        std::vector<unsigned long long> stamps; // BCCL-6B-3: LinkStats stage stamps and spin/idle counters in kStampNames order; empty unless the link counts (poll_counters)
    } link0, link1;         // around the timed loop of the current point
    // BOLTCCL_BENCH_VERIFY_ALL=1 (opt-in; default off leaves every record and the timed path unchanged): full payload verification of the stream points.
    bool vall = false;
    bool vpoint = false; // the current point verifies fully: its record carries the verify fields
    probe::VerifyCounters vc;
};

int iterations_for(std::size_t bytes, int base)
{
    int n = base;
    if (bytes > 64 * 1024) n = base / 3;
    if (bytes >= 4 * 1024 * 1024) n = base / 12;
    if (bytes >= 16 * 1024 * 1024) n = base / 30;
    return std::max(n, 12);
}

// Iterations of a point that moves `per_iteration` payload bytes each way: the fixed table, cut to the byte budget when one is given.
int point_iterations(std::size_t per_iteration, std::size_t bytes, int base)
{
    const int table = iterations_for(bytes, base);
    if (g_budget == 0) return table;
    if (bytes <= 4096) return base; // latency points keep their sample count
    return static_cast<int>(std::clamp<std::size_t>(g_budget / std::max<std::size_t>(per_iteration, 1), 10, static_cast<std::size_t>(std::max(table, 10))));
}

using LinkSnapshot = Context::Link;

// The stage stamps and the idle/spin counters of the link (LinkStats), in this order, for per-point deltas. Only a link built with poll_counters fills them.
const char *const kStampNames[] = {"polls", "empty_polls", "idle_waits", "idle_wait_ns", "spin_episodes", "spin_passes", "spin_ns", "framed_recvs_posted", "post_calls", "post_lock_wait_ns",
                                   "send_ops", "send_handoff_ns", "send_wire_ns", "recv_ops", "recv_wait_ns", "recv_deliver_ns", "tx_copies", "tx_copy_ns", "rx_copies", "rx_copy_ns",
                                   "head_checks", "head_check_ns", "wakes", "wake_tail_ns", "wake_ns", "ready_waits", "busy_passes", "busy_pass_ns", "empty_pass_ns", "progress_lock_wait_ns",
                                   "send_pickup_ns", "send_gate_peer_ns", "send_gate_local_ns", "send_gated_ops", "window_grants", "window_grant_ns",
                                   "detect_passes", "detect_gap_ns", "detect_timer_passes", "detect_timer_gap_ns",
                                   "detect_send_passes", "detect_send_gap_ns", "detect_recv_passes", "detect_recv_gap_ns", "window_send_dones", "window_send_done_ns", "data_send_dones", "data_send_done_ns",
                                   "ctl_send_dones", "ctl_send_done_ns",
                                   "event_arms", "event_waits", "event_wakeups_cq", "event_wakeups_kick", "event_timeouts", "event_timeouts_with_work", "event_spurious", "events_taken", "event_errors", "event_wait_ns",
                                   "event_cq_send_work", "event_cq_recv_work", "event_timeout_send_work", "event_timeout_recv_work"};

LinkSnapshot link_snapshot(Context &c)
{
    LinkSnapshot s;
#ifdef PROBE_LINK_STATS
    if (const auto link = boltccl::detail::debug_native_link(c.comm, c.peer))
    {
        const auto v = link->stats();
        s = {true, v.credit_stalls, v.data_bytes_sent, v.msgs_sent, v.msgs_received, v.data_segments_sent, v.window_msgs_sent, v.credit_msgs_sent,
             v.max_posted_sends, v.max_posted_recvs, v.max_data_in_flight};
        s.wire_bytes = v.wire_bytes_sent;
        if (link->poll_counters())
            s.stamps = {v.polls, v.empty_polls, v.idle_waits, v.idle_wait_ns, v.spin_episodes, v.spin_passes, v.spin_ns, v.framed_recvs_posted, v.post_calls, v.post_lock_wait_ns,
                        v.send_ops, v.send_handoff_ns, v.send_wire_ns, v.recv_ops, v.recv_wait_ns, v.recv_deliver_ns, v.tx_copies, v.tx_copy_ns, v.rx_copies, v.rx_copy_ns,
                        v.head_checks, v.head_check_ns, v.wakes, v.wake_tail_ns, v.wake_ns, v.ready_waits, v.busy_passes, v.busy_pass_ns, v.empty_pass_ns, v.progress_lock_wait_ns,
                        v.send_pickup_ns, v.send_gate_peer_ns, v.send_gate_local_ns, v.send_gated_ops, v.window_grants, v.window_grant_ns,
                        v.detect_passes, v.detect_gap_ns, v.detect_timer_passes, v.detect_timer_gap_ns,
                        v.detect_send_passes, v.detect_send_gap_ns, v.detect_recv_passes, v.detect_recv_gap_ns, v.window_send_dones, v.window_send_done_ns, v.data_send_dones, v.data_send_done_ns,
                        v.ctl_send_dones, v.ctl_send_done_ns,
                        v.event_arms, v.event_waits, v.event_wakeups_cq, v.event_wakeups_kick, v.event_timeouts, v.event_timeouts_with_work, v.event_spurious, v.events_taken, v.event_errors, v.event_wait_ns,
                        v.event_cq_send_work, v.event_cq_recv_work, v.event_timeout_send_work, v.event_timeout_recv_work};
    }
#else
    (void)c;
#endif
    return s;
}

long long ns_now() { return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count(); }

void emit(Context &c, const char *op, std::size_t bytes, double traffic_bytes, const Series &s, const Usage &u0, const Usage &u1, double wall_s, long long t_begin_ns, long long t_end_ns, const std::string &note = std::string())
{
    const double cores = (u1.cpu_user + u1.cpu_sys - u0.cpu_user - u0.cpu_sys) / std::max(wall_s, 1e-9);
    const double med = pct(s.total, 0.5);
    std::string j = "{\"label\":\"" + c.label + "\",\"rank\":" + std::to_string(c.rank) + ",\"op\":\"" + op + "\",\"bytes\":" + std::to_string(bytes) + ",\"n\":" + std::to_string(s.total.size());
    j += "," + stats_json("total_us", s.total);
    if (!s.submit.empty()) j += "," + stats_json("submit_us", s.submit);
    if (!s.wait.empty()) j += "," + stats_json("wait_us", s.wait);
    if (!s.extra1.empty()) j += "," + stats_json("extra1_us", s.extra1);
    if (!s.extra2.empty()) j += "," + stats_json("extra2_us", s.extra2);
    char buf[640];
    std::snprintf(buf, sizeof buf,
                  ",\"traffic_bytes_per_op\":%.0f,\"gbit_s_at_median\":%.3f,\"cpu_cores\":%.3f,\"cpu_user_s\":%.4f,\"cpu_sys_s\":%.4f,\"nvcsw\":%ld,\"nivcsw\":%ld,\"wall_s\":%.3f,\"maxrss_kb\":%ld,\"timed_begin_ns\":%lld,\"timed_end_ns\":%lld",
                  traffic_bytes, med > 0 ? traffic_bytes * 8.0 / (med * 1e3) : 0.0, cores, u1.cpu_user - u0.cpu_user, u1.cpu_sys - u0.cpu_sys, u1.nvcsw - u0.nvcsw, u1.nivcsw - u0.nivcsw,
                  wall_s, u1.maxrss_kb, t_begin_ns, t_end_ns);
    j += buf;
    {
        // Over the whole timed loop, both directions; payload is what the ranks' operations completed.
        const double gib = traffic_bytes * static_cast<double>(s.total.size()) / (1024.0 * 1024.0 * 1024.0);
        const double cpu = u1.cpu_user + u1.cpu_sys - u0.cpu_user - u0.cpu_sys;
        std::snprintf(buf, sizeof buf, ",\"cpu_s_per_gib\":%.4f", gib > 0 ? cpu / gib : 0.0);
        j += buf;
        j += probe::verify_json(c.vpoint, c.vc);
        const LinkSnapshot &a = c.link0, &b = c.link1;
        if (b.native)
        {
            std::snprintf(buf, sizeof buf,
                          ",\"link\":{\"credit_stalls\":%llu,\"msgs_sent\":%llu,\"msgs_received\":%llu,\"data_segments_sent\":%llu,\"window_msgs_sent\":%llu,"
                          "\"credit_msgs_sent\":%llu,\"data_bytes_sent\":%llu,\"wire_bytes_sent\":%llu,\"max_posted_sends\":%u,\"max_posted_recvs\":%u,\"max_data_in_flight\":%u}",
                          b.credit_stalls - a.credit_stalls, b.msgs_sent - a.msgs_sent, b.msgs_received - a.msgs_received, b.data_segments - a.data_segments,
                          b.window_msgs - a.window_msgs, b.credit_msgs - a.credit_msgs, b.data_sent - a.data_sent, b.wire_bytes - a.wire_bytes, b.max_sends, b.max_recvs, b.max_in_flight);
            j += buf;
            if (a.stamps.size() == b.stamps.size() && !b.stamps.empty())
            {
                // Per timed loop, this rank's own clock: the stage stamps and spin/idle counters (nanoseconds and counts), see LinkStats.
                j += ",\"stamps\":{";
                for (std::size_t i = 0; i < b.stamps.size(); ++i) j += std::string(i ? "," : "") + "\"" + kStampNames[i] + "\":" + std::to_string(b.stamps[i] - a.stamps[i]);
                j += "}";
            }
        }
#ifdef PROBE_CUDA
        boltccl::CudaStagingStats st;
        if (g_mem == Mem::Cuda && boltccl::cuda_staging_stats(c.comm, st))
        {
            std::snprintf(buf, sizeof buf, ",\"pinned_peak\":%llu,\"device_scratch\":%llu", static_cast<unsigned long long>(st.pinned_peak_capacity),
                          static_cast<unsigned long long>(st.device_scratch_capacity));
            j += buf;
        }
#endif
    }
    if (!note.empty()) j += ",\"note\":\"" + note + "\"";
    j += "}";
    std::printf("%s\n", j.c_str());
    std::fflush(stdout);
    if (c.samples)
    {
        for (std::size_t i = 0; i < s.total.size(); ++i)
            std::fprintf(c.samples, "%s,%zu,%zu,%.3f,%.3f,%.3f\n", op, bytes, c.rank, s.total[i], i < s.submit.size() ? s.submit[i] : 0.0, i < s.wait.size() ? s.wait[i] : 0.0);
        std::fflush(c.samples);
    }
}

// Runs warmup + timed iterations of `one`, which fills a Series row (total, submit, wait).
using One = std::function<void(Series &, bool timed)>;

void run_point(Context &c, const char *op, std::size_t bytes, double traffic_bytes, int iters, const One &one, const std::function<void()> &verify, const std::string &note = std::string())
{
    const long long point_begin = ns_now(); // steady_clock ns of this process, the same clock as BOLTCCL_LATENCY_TRACE; delimits this point (verification, warmup and timed loop) in a trace
    verify();
    c.comm.barrier().wait();
    Series s;
    s.reserve(iters);
    const int warm = g_budget != 0 ? std::max(iters / 10, 2) : std::max(iters / 10, 5);
    Series discard;
    for (int i = 0; i < warm; ++i) one(discard, false);
    c.comm.barrier().wait();
    c.link0 = link_snapshot(c);
    const Usage u0 = usage();
    const auto w0 = Clock::now();
    for (int i = 0; i < iters; ++i) one(s, true);
    const double wall = us_between(w0, Clock::now()) * 1e-6;
    const Usage u1 = usage();
    c.link1 = link_snapshot(c);
    c.comm.barrier().wait();
    verify();
    emit(c, op, bytes, traffic_bytes, s, u0, u1, wall, point_begin, ns_now(), note);
    if (c.vpoint)
    {
        c.vpoint = false;
        // The point ran to its end first, so the driver counters of the same lifetime are in the record.
        if (c.vc.mismatches != 0) fail("(full) " + std::string(op) + ": " + std::to_string(c.vc.mismatches) + " of " + std::to_string(c.vc.msgs) + " messages differ; first: " + c.vc.first);
    }
}

void point_p2p(Context &c, std::size_t bytes, int base)
{
    std::vector<std::uint8_t> out(bytes), in(bytes);
    fill_pat(out, c.rank, 0);
    const auto one = [&](Series &s, bool timed) {
        const auto t0 = Clock::now();
        double submit = 0, wait = 0;
        const auto step = [&](bool send, std::vector<std::uint8_t> &buf) {
            const auto a = Clock::now();
            auto w = send ? c.comm.send(host(buf.data(), bytes), bytes, DataType::UInt8, c.peer) : c.comm.recv(host(buf.data(), bytes), bytes, DataType::UInt8, c.peer);
            const auto b = Clock::now();
            w.wait();
            const auto d = Clock::now();
            submit += us_between(a, b);
            wait += us_between(b, d);
        };
        if (c.leader)
        {
            step(true, out);
            step(false, in);
        }
        else
        {
            step(false, in);
            step(true, in); // echo what was received
        }
        if (timed)
        {
            s.total.push_back(us_between(t0, Clock::now()));
            s.submit.push_back(submit);
            s.wait.push_back(wait);
        }
    };
    const auto verify = [&] {
        zero(in);
        if (c.leader)
        {
            c.comm.send(host(out.data(), bytes), bytes, DataType::UInt8, c.peer).wait();
            c.comm.recv(host(in.data(), bytes), bytes, DataType::UInt8, c.peer).wait();
            check_pat(in, c.rank, 0, "p2p echo " + std::to_string(bytes));
        }
        else
        {
            c.comm.recv(host(in.data(), bytes), bytes, DataType::UInt8, c.peer).wait();
            check_pat(in, c.peer, 0, "p2p received " + std::to_string(bytes));
            c.comm.send(host(in.data(), bytes), bytes, DataType::UInt8, c.peer).wait();
        }
    };
    run_point(c, "p2p", bytes, 2.0 * bytes, point_iterations(bytes, bytes, base), one, verify, "round trip; traffic is bytes each way");
}

void point_simul(Context &c, std::size_t bytes, int base)
{
    std::vector<std::uint8_t> out(bytes), in(bytes);
    fill_pat(out, c.rank, 1);
    const auto one = [&](Series &s, bool timed) {
        const auto t0 = Clock::now();
        auto sw = c.comm.send(host(out.data(), bytes), bytes, DataType::UInt8, c.peer);
        auto rw = c.comm.recv(host(in.data(), bytes), bytes, DataType::UInt8, c.peer);
        const auto t1 = Clock::now();
        sw.wait();
        rw.wait();
        const auto t2 = Clock::now();
        if (timed)
        {
            s.total.push_back(us_between(t0, t2));
            s.submit.push_back(us_between(t0, t1));
            s.wait.push_back(us_between(t1, t2));
        }
    };
    const auto verify = [&] {
        zero(in);
        auto sw = c.comm.send(host(out.data(), bytes), bytes, DataType::UInt8, c.peer);
        auto rw = c.comm.recv(host(in.data(), bytes), bytes, DataType::UInt8, c.peer);
        sw.wait();
        rw.wait();
        check_pat(in, c.peer, 1, "simul received " + std::to_string(bytes));
    };
    run_point(c, "simul", bytes, 2.0 * bytes, point_iterations(bytes, bytes, base), one, verify, "bidirectional exchange; traffic is bytes each way concurrently");
}

std::size_t stream_window(std::size_t bytes)
{
    if (g_budget == 0) return std::clamp<std::size_t>((64u << 20) / std::max<std::size_t>(bytes, 1), 4, 64);
    return std::clamp<std::size_t>((256u << 20) / std::max<std::size_t>(bytes, 1), 2, 64);
}

int stream_batches(std::size_t window, std::size_t bytes, int base)
{
    if (g_budget == 0) return std::max(iterations_for(bytes, base) / static_cast<int>(std::max<std::size_t>(window / 4, 1)), 8);
    return static_cast<int>(std::clamp<std::size_t>(g_budget / std::max<std::size_t>(window * bytes, 1), 5, 400));
}

void point_streambi(Context &c, std::size_t bytes, int base)
{
    const std::size_t window = stream_window(bytes);
    std::vector<std::vector<std::uint8_t>> out(window, std::vector<std::uint8_t>(bytes)), in(window, std::vector<std::uint8_t>(bytes));
    std::unique_ptr<probe::FullVerify> fv;
    if (c.vall)
    {
        fv = std::make_unique<probe::FullVerify>(bytes);
        c.vpoint = true;
        c.vc = probe::VerifyCounters();
    }
    std::uint64_t bn = 0; // batch number: the sequence numbers of full verification
    for (std::size_t k = 0; k < window; ++k)
    {
        if (fv) fv->fill(out[k].data(), probe::FullVerify::seq_of(0, k, window));
        else fill_pat(out[k], c.rank, 10 + k);
    }
    const auto batch = [&](std::size_t count, Series *s) {
        if (fv)
            for (std::size_t k = 0; k < count; ++k) fv->stamp(out[k].data(), probe::FullVerify::seq_of(bn, k, window));
        const auto t0 = Clock::now();
        std::vector<boltccl::Work> works;
        works.reserve(2 * count);
        if (fv)
            for (std::size_t k = 0; k < count; ++k) fv->poison(in[k].data());
        for (std::size_t k = 0; k < count; ++k) works.push_back(c.comm.recv(host(in[k].data(), bytes), bytes, DataType::UInt8, c.peer));
        for (std::size_t k = 0; k < count; ++k) works.push_back(c.comm.send(host(out[k].data(), bytes), bytes, DataType::UInt8, c.peer));
        const auto t1 = Clock::now();
        for (auto &w : works) w.wait();
        const auto t2 = Clock::now();
        for (auto &w : works)
            if (w.has_error()) fail("streambi: " + w.error());
        if (fv)
        {
            for (std::size_t k = 0; k < count; ++k) fv->check(in[k].data(), probe::FullVerify::seq_of(bn, k, window), c.vc, ("streambi message " + std::to_string(k)).c_str());
            ++bn;
        }
        if (s)
        {
            s->total.push_back(us_between(t0, t2));
            s->submit.push_back(us_between(t0, t1));
            s->wait.push_back(us_between(t1, t2));
        }
    };
    const auto one = [&](Series &s, bool timed) { batch(window, timed ? &s : nullptr); };
    const auto verify = [&] {
        const std::size_t count = std::min<std::size_t>(window, 4);
        for (std::size_t k = 0; k < count; ++k) zero(in[k]);
        batch(count, nullptr);
        if (!fv)
            for (std::size_t k = 0; k < count; ++k) check_pat(in[k], c.peer, 10 + k, "streambi message " + std::to_string(k) + " of " + std::to_string(bytes));
    };
    char note[160];
    std::snprintf(note, sizeof note, "duplex stream window=%zu; total=all sends and receives of the batch terminal; traffic is bytes each way concurrently", window);
    run_point(c, "streambi", bytes, 2.0 * static_cast<double>(window) * bytes, stream_batches(window, bytes, base), one, verify, note);
}

void point_stream(Context &c, std::size_t sender, std::size_t bytes, int base)
{
    const bool is_sender = c.rank == sender;
    const std::size_t window = stream_window(bytes);
    std::vector<std::vector<std::uint8_t>> bufs(window, std::vector<std::uint8_t>(bytes));
    std::uint8_t ack_out = 0xA5, ack_in = 0;
    std::unique_ptr<probe::FullVerify> fv;
    if (c.vall)
    {
        fv = std::make_unique<probe::FullVerify>(bytes);
        c.vpoint = true;
        c.vc = probe::VerifyCounters();
    }
    std::uint64_t bn = 0; // batch number: the sequence numbers of full verification
    if (is_sender)
        for (std::size_t k = 0; k < window; ++k)
        {
            if (fv) fv->fill(bufs[k].data(), probe::FullVerify::seq_of(0, k, window));
            else fill_pat(bufs[k], sender, k);
        }
    // a batch: sender posts `window` sends, waits, then waits for the ack; receiver posts `window` recvs and (after all complete) sends the ack.
    const auto batch = [&](Series *s, std::size_t count, bool verify_content) {
        if (is_sender)
        {
            const auto t0 = Clock::now();
            std::vector<boltccl::Work> works;
            works.reserve(count + 1);
            if (fv)
                for (std::size_t k = 0; k < count; ++k) fv->stamp(bufs[k].data(), probe::FullVerify::seq_of(bn, k, window));
            auto ack = c.comm.recv(host(&ack_in, 1), 1, DataType::UInt8, c.peer);
            for (std::size_t k = 0; k < count; ++k) works.push_back(c.comm.send(host(bufs[k].data(), bytes), bytes, DataType::UInt8, c.peer));
            const auto t1 = Clock::now();
            for (auto &w : works) w.wait();
            const auto t2 = Clock::now();
            ack.wait();
            const auto t3 = Clock::now();
            ++bn;
            if (s)
            {
                s->submit.push_back(us_between(t0, t1));
                s->wait.push_back(us_between(t1, t2));
                s->total.push_back(us_between(t0, t3)); // acked
                s->extra1.push_back(us_between(t0, t2)); // sender complete
                s->extra2.push_back(us_between(t0, t3) - c.half_rtt_us); // acked, corrected by half a calibrated small round trip
            }
        }
        else
        {
            const auto t0 = Clock::now();
            std::vector<boltccl::Work> works;
            works.reserve(count);
            if (fv)
                for (std::size_t k = 0; k < count; ++k) fv->poison(bufs[k].data());
            for (std::size_t k = 0; k < count; ++k) works.push_back(c.comm.recv(host(bufs[k].data(), bytes), bytes, DataType::UInt8, c.peer));
            const auto t1 = Clock::now();
            for (auto &w : works) w.wait();
            const auto t2 = Clock::now();
            c.comm.send(host(&ack_out, 1), 1, DataType::UInt8, c.peer).wait();
            if (fv)
            {
                for (std::size_t k = 0; k < count; ++k) fv->check(bufs[k].data(), probe::FullVerify::seq_of(bn, k, window), c.vc, ("stream message " + std::to_string(k)).c_str());
                ++bn;
            }
            else if (verify_content)
                for (std::size_t k = 0; k < count; ++k) check_pat(bufs[k], sender, k, "stream message " + std::to_string(k) + " of " + std::to_string(bytes));
            if (s)
            {
                s->submit.push_back(us_between(t0, t1));
                s->wait.push_back(us_between(t1, t2));
                s->total.push_back(us_between(t0, t2)); // receiver: first post to last complete (own clock)
            }
        }
    };
    const int batches = stream_batches(window, bytes, base);
    const auto one = [&](Series &s, bool timed) { batch(timed ? &s : nullptr, window, false); };
    const auto verify = [&] {
        if (!is_sender) for (auto &b : bufs) zero(b);
        batch(nullptr, std::min<std::size_t>(window, 4), true);
    };
    char note[200];
    std::snprintf(note, sizeof note, "one-way stream %zu->%zu window=%zu; sender total=acked, extra1=sender complete, extra2=acked minus calibrated half 64B RTT; receiver total=first post to last complete", sender,
                  1 - sender, window);
    const char *name = sender == 0 ? "stream01" : "stream10";
    run_point(c, name, bytes, static_cast<double>(window) * bytes, batches, one, verify, note);
}

void point_allreduce(Context &c, std::size_t bytes, int base)
{
    const std::size_t elems = bytes / 4;
    std::vector<float> pristine(elems), f(elems);
    for (std::size_t i = 0; i < elems; ++i) pristine[i] = static_cast<float>((c.rank + 1) * ((i % 251) + 1));
    const auto one = [&](Series &s, bool timed) {
        const auto t0 = Clock::now();
        auto w = c.comm.all_reduce(host(f.data(), bytes), host(f.data(), bytes), elems, DataType::Float32, boltccl::ReduceOp::Sum);
        const auto t1 = Clock::now();
        w.wait();
        const auto t2 = Clock::now();
        if (timed)
        {
            s.total.push_back(us_between(t0, t2));
            s.submit.push_back(us_between(t0, t1));
            s.wait.push_back(us_between(t1, t2));
        }
    };
    const auto verify = [&] {
        std::memcpy(f.data(), pristine.data(), bytes);
        up(f.data(), bytes);
        c.comm.all_reduce(host(f.data(), bytes), host(f.data(), bytes), elems, DataType::Float32, boltccl::ReduceOp::Sum).wait();
        down(f.data(), bytes);
        for (std::size_t i = 0; i < elems; ++i)
            if (f[i] != static_cast<float>(3 * ((i % 251) + 1))) fail("allreduce element " + std::to_string(i) + " of " + std::to_string(elems));
    };
    run_point(c, "allreduce", bytes, 2.0 * bytes, point_iterations(bytes, bytes, base), one, verify, "in-place float32 SUM; reduce-to-root then broadcast back: bytes each way, sequential");
}

void point_allgather(Context &c, std::size_t bytes, int base)
{
    std::vector<std::uint8_t> in(bytes), g0(bytes), g1(bytes);
    fill_pat(in, c.rank, 2);
    const auto one = [&](Series &s, bool timed) {
        const auto t0 = Clock::now();
        auto w = c.comm.all_gather(host(in.data(), bytes), {host(g0.data(), bytes), host(g1.data(), bytes)});
        const auto t1 = Clock::now();
        w.wait();
        const auto t2 = Clock::now();
        if (timed)
        {
            s.total.push_back(us_between(t0, t2));
            s.submit.push_back(us_between(t0, t1));
            s.wait.push_back(us_between(t1, t2));
        }
    };
    const auto verify = [&] {
        zero(g0);
        zero(g1);
        c.comm.all_gather(host(in.data(), bytes), {host(g0.data(), bytes), host(g1.data(), bytes)}).wait();
        check_pat(g0, 0, 2, "allgather slot 0 " + std::to_string(bytes));
        check_pat(g1, 1, 2, "allgather slot 1 " + std::to_string(bytes));
    };
    run_point(c, "allgather", bytes, 2.0 * bytes, point_iterations(bytes, bytes, base), one, verify, "bytes per rank; bytes each way, concurrent duplex exchange (send and receive posted together)");
}

void point_broadcast(Context &c, std::size_t root, std::size_t bytes, int base)
{
    std::vector<std::uint8_t> buf(bytes);
    const bool is_root = c.rank == root;
    if (is_root) fill_pat(buf, root, 3);
    const auto one = [&](Series &s, bool timed) {
        const auto t0 = Clock::now();
        auto w = c.comm.broadcast(host(buf.data(), bytes), root);
        const auto t1 = Clock::now();
        w.wait();
        const auto t2 = Clock::now();
        if (timed)
        {
            s.total.push_back(us_between(t0, t2));
            s.submit.push_back(us_between(t0, t1));
            s.wait.push_back(us_between(t1, t2));
        }
    };
    const auto verify = [&] {
        if (!is_root) zero(buf);
        c.comm.broadcast(host(buf.data(), bytes), root).wait();
        check_pat(buf, root, 3, "broadcast from " + std::to_string(root) + " " + std::to_string(bytes));
    };
    run_point(c, root == 0 ? "broadcast0" : "broadcast1", bytes, static_cast<double>(bytes), point_iterations(bytes, bytes, base), one, verify, "one-way payload from the root; local completion, not a latency");
}

void point_bcastpp(Context &c, std::size_t bytes, int base)
{
    std::vector<std::uint8_t> a(bytes), b(bytes); // a travels 0 -> 1, b travels 1 -> 0
    if (c.rank == 0) fill_pat(a, 0, 4); else fill_pat(b, 1, 4);
    const auto one = [&](Series &s, bool timed) {
        const auto t0 = Clock::now();
        auto w0 = c.comm.broadcast(host(a.data(), bytes), 0);
        const auto t1 = Clock::now();
        w0.wait();
        const auto t2 = Clock::now();
        auto w1 = c.comm.broadcast(host(b.data(), bytes), 1);
        const auto t3 = Clock::now();
        w1.wait();
        const auto t4 = Clock::now();
        if (timed)
        {
            s.total.push_back(us_between(t0, t4));
            s.submit.push_back(us_between(t0, t1) + us_between(t2, t3));
            s.wait.push_back(us_between(t1, t2) + us_between(t3, t4));
        }
    };
    const auto verify = [&] {
        if (c.rank == 1) zero(a); else zero(b);
        c.comm.broadcast(host(a.data(), bytes), 0).wait();
        c.comm.broadcast(host(b.data(), bytes), 1).wait();
        check_pat(a, 0, 4, "bcastpp a " + std::to_string(bytes));
        check_pat(b, 1, 4, "bcastpp b " + std::to_string(bytes));
    };
    run_point(c, "bcastpp", bytes, 2.0 * bytes, point_iterations(bytes, bytes, base), one, verify, "broadcast root 0 then root 1 per iteration (round trip); traffic is bytes each way");
}

void point_barrier(Context &c, int base)
{
    const auto one = [&](Series &s, bool timed) {
        const auto t0 = Clock::now();
        auto w = c.comm.barrier();
        const auto t1 = Clock::now();
        w.wait();
        const auto t2 = Clock::now();
        if (timed)
        {
            s.total.push_back(us_between(t0, t2));
            s.submit.push_back(us_between(t0, t1));
            s.wait.push_back(us_between(t1, t2));
        }
    };
    const auto verify = [&] {
        // the late rank enters 30 ms late; the early rank's barrier must not return before that (checked on the early rank's own clock)
        for (std::size_t late = 0; late < 2; ++late)
        {
            c.comm.barrier().wait(); // align the ranks first: the previous point's output work (samples file) leaves them skewed by milliseconds
            if (c.rank == late) std::this_thread::sleep_for(std::chrono::milliseconds(30));
            const auto t0 = Clock::now();
            c.comm.barrier().wait();
            const double waited = us_between(t0, Clock::now());
            if (c.rank != late && waited < 25000.0) fail("barrier returned after " + std::to_string(waited) + " us although rank " + std::to_string(late) + " entered 30 ms late");
        }
    };
    run_point(c, "barrier", 0, 0.0, base, one, verify, "no payload");
}

} // namespace

// ---- BCCL-6B-4: duty-cycled and burst workloads ------------------------------------------------------------------------------------------------------------------------------
// duty: for every cell "gap_us:burst:kind" of --duty (kind rt = `burst` round trips back to back, st = `burst` one-way messages then a 1-byte acknowledgement), the leader idles `gap_us`
// microseconds, runs one burst, and repeats; the follower only answers. The number of cycles depends on the cell alone (about 2.5 s of wall time), so every idle policy runs the same
// schedule. The leader reports the latency of the FIRST message of a burst (first_us: the first round trip, or for st the whole burst until the acknowledgement) and of the others
// (rest_us, rt bursts only); both ranks report the process CPU seconds of the cell, the polling thread's CPU seconds (Linux: /proc, 10 ms resolution, -1 elsewhere), and, if the
// link counts (BOLTCCL_VERBS_POLL_COUNTERS=1), the spin and idle counter deltas. Clocks of the two ranks are never compared.
struct DutyCell
{
    long gap_us = 0;
    int burst = 1;
    bool stream = false;
};

std::vector<DutyCell> g_duty;

double link_thread_cpu_s()
{
#ifdef __linux__
    double total = -1;
    const double tick = 1.0 / static_cast<double>(sysconf(_SC_CLK_TCK));
    if (DIR *d = opendir("/proc/self/task"))
    {
        while (const dirent *e = readdir(d))
        {
            if (e->d_name[0] == '.') continue;
            char path[96], name[64] = {0};
            std::snprintf(path, sizeof path, "/proc/self/task/%s/comm", e->d_name);
            if (std::FILE *f = std::fopen(path, "r"))
            {
                if (!std::fgets(name, sizeof name, f)) name[0] = 0;
                std::fclose(f);
            }
            if (std::strncmp(name, "boltccl-link", 10) != 0) continue;
            std::snprintf(path, sizeof path, "/proc/self/task/%s/stat", e->d_name);
            if (std::FILE *f = std::fopen(path, "r"))
            {
                char line[1024];
                if (std::fgets(line, sizeof line, f))
                {
                    const char *q = std::strrchr(line, ')'); // the command name may hold spaces: the fields start after its closing bracket
                    unsigned long ut = 0, st = 0;
                    if (q && std::sscanf(q + 2, "%*c %*d %*d %*d %*d %*d %*u %*u %*u %*u %*u %lu %lu", &ut, &st) == 2) total = (total < 0 ? 0 : total) + (ut + st) * tick;
                }
                std::fclose(f);
            }
        }
        closedir(d);
    }
    return total;
#else
    return -1;
#endif
}

void point_duty(Context &c, std::size_t bytes, const DutyCell &cell)
{
    const std::size_t n_msg = static_cast<std::size_t>(cell.burst);
    std::vector<std::vector<std::uint8_t>> out(cell.stream ? n_msg : 1, std::vector<std::uint8_t>(bytes)), in(cell.stream ? n_msg : 1, std::vector<std::uint8_t>(bytes));
    std::vector<std::uint8_t> ack_out(1, 0x5a), ack_in(1, 0);
    for (std::size_t i = 0; i < out.size(); ++i) fill_pat(out[i], c.rank, i);
    const int cycles = static_cast<int>(std::clamp<long>(2500000L / (cell.gap_us + 300L * (cell.stream ? 1 : cell.burst)), 40L, 20000L));
    const int warm = std::max(cycles / 10, 5);
#ifdef __linux__
    (void)::prctl(PR_SET_TIMERSLACK, 1UL, 0, 0, 0); // this thread's sleeps end on time: a gap is a gap, not a gap plus the default 50 us
#endif
    const auto leader_cycle = [&](std::vector<double> *first, std::vector<double> *rest, bool check) {
        if (cell.gap_us > 0) std::this_thread::sleep_for(std::chrono::microseconds(cell.gap_us));
        if (!cell.stream)
        {
            for (int b = 0; b < cell.burst; ++b)
            {
                const auto t0 = Clock::now();
                c.comm.send(host(out[0].data(), bytes), bytes, DataType::UInt8, c.peer).wait();
                c.comm.recv(host(in[0].data(), bytes), bytes, DataType::UInt8, c.peer).wait();
                const double us = us_between(t0, Clock::now());
                if (first && b == 0) first->push_back(us);
                else if (rest) rest->push_back(us);
            }
            if (check) check_pat(in[0], c.rank, 0, "duty echo");
        }
        else
        {
            const auto t0 = Clock::now();
            std::vector<boltccl::Work> w;
            for (std::size_t i = 0; i < n_msg; ++i) w.push_back(c.comm.send(host(out[i].data(), bytes), bytes, DataType::UInt8, c.peer));
            for (auto &x : w) x.wait();
            c.comm.recv(host(ack_in.data(), 1), 1, DataType::UInt8, c.peer).wait();
            if (first) first->push_back(us_between(t0, Clock::now()));
        }
    };
    const auto follower_cycle = [&](bool check) {
        if (!cell.stream)
        {
            for (int b = 0; b < cell.burst; ++b)
            {
                c.comm.recv(host(in[0].data(), bytes), bytes, DataType::UInt8, c.peer).wait();
                if (check && b == 0) check_pat(in[0], c.peer, 0, "duty received");
                c.comm.send(host(in[0].data(), bytes), bytes, DataType::UInt8, c.peer).wait();
            }
        }
        else
        {
            std::vector<boltccl::Work> w;
            for (std::size_t i = 0; i < n_msg; ++i) w.push_back(c.comm.recv(host(in[i].data(), bytes), bytes, DataType::UInt8, c.peer));
            for (auto &x : w) x.wait();
            if (check)
                for (std::size_t i = 0; i < n_msg; ++i) check_pat(in[i], c.peer, i, "duty burst");
            c.comm.send(host(ack_out.data(), 1), 1, DataType::UInt8, c.peer).wait();
        }
    };
    const long long point_begin = ns_now();
    for (int i = 0; i < warm; ++i) c.leader ? leader_cycle(nullptr, nullptr, i == 0) : follower_cycle(i == 0);
    c.comm.barrier().wait();
    c.link0 = link_snapshot(c);
    const Usage u0 = usage();
    const double l0 = link_thread_cpu_s();
    std::vector<double> first, rest;
    const auto w0 = Clock::now();
    for (int i = 0; i < cycles; ++i) c.leader ? leader_cycle(&first, &rest, i == cycles - 1) : follower_cycle(i == cycles - 1);
    const double wall = us_between(w0, Clock::now()) * 1e-6;
    const Usage u1 = usage();
    const double l1 = link_thread_cpu_s();
    c.link1 = link_snapshot(c);
    c.comm.barrier().wait();
    std::string j = "{\"label\":\"" + c.label + "\",\"rank\":" + std::to_string(c.rank) + ",\"op\":\"duty\",\"bytes\":" + std::to_string(bytes) + ",\"gap_us\":" + std::to_string(cell.gap_us) +
                    ",\"burst\":" + std::to_string(cell.burst) + ",\"kind\":\"" + (cell.stream ? "st" : "rt") + "\",\"cycles\":" + std::to_string(cycles);
    if (!first.empty()) j += "," + stats_json("first_us", first);
    if (!rest.empty()) j += "," + stats_json("rest_us", rest);
    char buf[320];
    std::snprintf(buf, sizeof buf, ",\"wall_s\":%.3f,\"cpu_s\":%.4f,\"link_thread_cpu_s\":%.4f,\"timed_begin_ns\":%lld,\"timed_end_ns\":%lld", wall,
                  (u1.cpu_user + u1.cpu_sys) - (u0.cpu_user + u0.cpu_sys), l0 < 0 || l1 < 0 ? -1.0 : l1 - l0, point_begin, ns_now());
    j += buf;
    if (c.link0.stamps.size() == c.link1.stamps.size() && !c.link1.stamps.empty())
    {
        j += ",\"stamps\":{";
        for (std::size_t i = 0; i < c.link1.stamps.size(); ++i) j += std::string(i ? "," : "") + "\"" + kStampNames[i] + "\":" + std::to_string(c.link1.stamps[i] - c.link0.stamps[i]);
        j += "}";
    }
    j += "}";
    std::printf("%s\n", j.c_str());
    std::fflush(stdout);
}

void parse_duty(const std::string &arg)
{
    for (const auto &t : split(arg, ','))
    {
        const auto f = split(t, ':');
        if (f.size() < 2 || f.size() > 3 || (f.size() == 3 && f[2] != "rt" && f[2] != "st")) { std::fprintf(stderr, "bad --duty cell '%s' (gap_us:burst[:rt|st])\n", t.c_str()); std::exit(2); }
        DutyCell d;
        d.gap_us = std::atol(f[0].c_str());
        d.burst = std::atoi(f[1].c_str());
        d.stream = f.size() == 3 && f[2] == "st";
        if (d.gap_us < 0 || d.gap_us > 1000000 || d.burst < 1 || d.burst > 256) { std::fprintf(stderr, "bad --duty cell '%s' (gap 0..1000000 us, burst 1..256)\n", t.c_str()); std::exit(2); }
        g_duty.push_back(d);
    }
}

int main(int argc, char **argv)
{
    std::size_t rank = 0;
    std::string peers_arg, ops_arg = "p2p", sizes_arg = "64,4096,65536,262144,1048576,4194304,16777216", label = "run", samples_path;
    int iters = 1500;
    int timeout_s = 1800;
    std::string expect_transport;
    for (int i = 1; i < argc; ++i)
    {
        const std::string a = argv[i];
        const auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--rank") rank = std::strtoull(next().c_str(), nullptr, 10);
        else if (a == "--peers") peers_arg = next();
        else if (a == "--ops") ops_arg = next();
        else if (a == "--sizes") sizes_arg = next();
        else if (a == "--iters") iters = std::atoi(next().c_str());
        else if (a == "--label") label = next();
        else if (a == "--samples") samples_path = next();
        else if (a == "--timeout-s") timeout_s = std::atoi(next().c_str());
        else if (a == "--duty") parse_duty(next());
        else if (a == "--budget-mib") g_budget = std::strtoull(next().c_str(), nullptr, 10) << 20;
        else if (a == "--expect-transport") expect_transport = next();
        else if (a == "--mem")
        {
            const std::string m = next();
            g_mem = m == "cuda" ? Mem::Cuda : m == "metal" ? Mem::Metal : Mem::Host;
        }
    }
#ifdef PROBE_CUDA
    if (g_mem == Mem::Cuda) boltccl::register_cuda_support();
#else
    if (g_mem == Mem::Cuda)
    {
        std::fprintf(stderr, "--mem cuda needs the PROBE_CUDA build\n");
        return 2;
    }
#endif
    static std::atomic<boltccl::Communicator *> watched{nullptr};
    if (timeout_s > 0)
        std::thread([timeout_s] {
            std::this_thread::sleep_for(std::chrono::seconds(timeout_s));
            std::fprintf(stderr, "communicator_probe: --timeout-s %d exceeded\n", timeout_s);
            if (auto *stuck = watched.load())
            {
                // Abort first: it flushes a native queue pair. The blocked operation then fails and ends the process.
                stuck->abort("communicator_probe timeout");
                std::this_thread::sleep_for(std::chrono::seconds(30));
            }
            std::fflush(stderr);
            std::_Exit(5);
        }).detach();
    {
        const char *chunk = std::getenv("BOLTCCL_STAGED_CHUNK_BYTES");
        std::printf("{\"label\":\"%s\",\"rank\":%zu,\"op\":\"meta\",\"boltccl_version\":\"%s\",\"build_type\":\"%s\",\"cuda_build\":%s,\"units\":\"microseconds\",\"clock\":\"steady_clock\",\"env_BOLTCCL_STAGED_CHUNK_BYTES\":\"%s\"}\n",
                    label.c_str(), rank, PROBE_VERSION, PROBE_BUILD_TYPE,
#ifdef PROBE_CUDA
                    "true",
#else
                    "false",
#endif
                    chunk ? chunk : "");
        std::fflush(stdout);
    }
    boltccl::CommunicatorOptions o;
    o.rank = rank;
    for (const auto &p : split(peers_arg, ','))
    {
        const auto colon = p.rfind(':');
        o.peers.push_back({p.substr(0, colon), static_cast<std::uint16_t>(std::atoi(p.c_str() + colon + 1))});
    }
    if (o.peers.size() != 2)
    {
        std::fprintf(stderr, "need --peers ip0:port0,ip1:port1\n");
        return 2;
    }
    o.bootstrap_timeout = std::chrono::milliseconds(60000);
    const Usage init0 = usage();
    const auto t_init = Clock::now();
    auto comm = boltccl::Communicator::create(o);
    const double init_us = us_between(t_init, Clock::now());
    watched = comm.get();
    const Usage init1 = usage();
    try
    {
    Context c{*comm, rank, 1 - rank, rank == 0, label};
    if (const char *v = std::getenv("BOLTCCL_BENCH_VERIFY_ALL")) c.vall = std::strcmp(v, "1") == 0;
    if (c.vall && g_mem != Mem::Host)
    {
        std::fprintf(stderr, "BOLTCCL_BENCH_VERIFY_ALL=1 supports host memory only\n");
        return 2;
    }
    if (!samples_path.empty()) c.samples = std::fopen((samples_path + ".r" + std::to_string(rank) + ".csv").c_str(), "w");
    std::printf("{\"label\":\"%s\",\"rank\":%zu,\"mem\":\"%s\",\"op\":\"init\",\"init_us\":%.0f,\"cpu_s\":%.4f,\"note\":\"Communicator::create including the bootstrap handshake and waiting for the peer\"}\n", label.c_str(), rank, g_mem == Mem::Cuda ? "cuda" : g_mem == Mem::Metal ? "metal" : "host", init_us,
                init1.cpu_user + init1.cpu_sys - init0.cpu_user - init0.cpu_sys);
    std::fflush(stdout);
    const bool native = link_snapshot(c).native;
    std::printf("{\"label\":\"%s\",\"rank\":%zu,\"op\":\"transport\",\"selected\":\"%s\"}\n", label.c_str(), rank, native ? "native" : "tcp");
    std::fflush(stdout);
    if (!expect_transport.empty() && expect_transport != (native ? "native" : "tcp")) fail("selected transport is not " + expect_transport);
    comm->barrier().wait();

    // calibrate a small round trip (used only to correct the stream acknowledgement leg); untimed for reporting
    {
        std::vector<std::uint8_t> a(64, 1), b(64);
        std::vector<double> rtt;
        for (int i = 0; i < 400; ++i)
        {
            const auto t0 = Clock::now();
            if (c.leader)
            {
                comm->send(host(a.data(), 64), 64, DataType::UInt8, c.peer).wait();
                comm->recv(host(b.data(), 64), 64, DataType::UInt8, c.peer).wait();
            }
            else
            {
                comm->recv(host(b.data(), 64), 64, DataType::UInt8, c.peer).wait();
                comm->send(host(b.data(), 64), 64, DataType::UInt8, c.peer).wait();
            }
            if (i >= 100) rtt.push_back(us_between(t0, Clock::now()));
        }
        c.half_rtt_us = pct(rtt, 0.5) / 2.0;
        std::printf("{\"label\":\"%s\",\"rank\":%zu,\"op\":\"calibration\",\"rtt64_median_us\":%.2f}\n", label.c_str(), rank, pct(rtt, 0.5));
        std::fflush(stdout);
    }

    std::vector<std::size_t> sizes;
    for (const auto &t : split(sizes_arg, ',')) sizes.push_back(std::strtoull(t.c_str(), nullptr, 10));
    for (const auto &op : split(ops_arg, ','))
    {
        if (op == "barrier")
        {
            point_barrier(c, iters);
            continue;
        }
        for (std::size_t bytes : sizes)
        {
            if (op == "duty") { for (const auto &cell : g_duty) point_duty(c, bytes, cell); }
            else if (op == "p2p") point_p2p(c, bytes, iters);
            else if (op == "simul") point_simul(c, bytes, iters);
            else if (op == "stream01") point_stream(c, 0, bytes, iters);
            else if (op == "stream10") point_stream(c, 1, bytes, iters);
            else if (op == "streambi") point_streambi(c, bytes, iters);
            else if (op == "allreduce")
            {
                if (bytes >= 4 && bytes % 4 == 0) point_allreduce(c, bytes, iters);
            }
            else if (op == "allgather") point_allgather(c, bytes, iters);
            else if (op == "broadcast0") point_broadcast(c, 0, bytes, iters);
            else if (op == "broadcast1") point_broadcast(c, 1, bytes, iters);
            else if (op == "bcastpp") point_bcastpp(c, bytes, iters);
            else
            {
                std::fprintf(stderr, "unknown op %s\n", op.c_str());
                return 2;
            }
        }
    }
    comm->barrier().wait();
#ifdef PROBE_LINK_STATS
    // BCCL-6B: one line of whole-run link counters. The poll and size counters are zero unless BOLTCCL_VERBS_POLL_COUNTERS=1 (read at link creation on this rank).
    if (const auto link = boltccl::detail::debug_native_link(c.comm, c.peer))
    {
        const auto v = link->stats();
        std::string h_send, h_recv, idle_req;
        for (std::size_t i = 0; i < boltccl::detail::verbs::LinkStats::kIdleBuckets; ++i) // per requested duration (<=20 us, <=200 us, longer): [waits, ended early on work, total ns, overruns]
            idle_req += (i ? ",[" : "[") + std::to_string(v.idle_req_waits[i]) + "," + std::to_string(v.idle_req_early[i]) + "," + std::to_string(v.idle_req_ns[i]) + "," + std::to_string(v.idle_req_overruns[i]) + "]";
        for (std::size_t i = 0; i < boltccl::detail::verbs::LinkStats::kSizeBuckets; ++i)
        {
            h_send += (i ? "," : "") + std::to_string(v.send_size_hist[i]);
            h_recv += (i ? "," : "") + std::to_string(v.recv_size_hist[i]);
        }
        std::printf("{\"label\":\"%s\",\"rank\":%zu,\"op\":\"link_counters\",\"poll_counters\":%d,\"polls\":%llu,\"empty_polls\":%llu,\"idle_waits\":%llu,\"idle_wakeups_by_work\":%llu,\"idle_wait_ns\":%llu,\"idle_req\":[%s],\"spin\":[%llu,%llu,%llu],\"head_rejections\":%llu,"
                    "\"msgs_sent\":%llu,\"msgs_received\":%llu,\"data_segments_sent\":%llu,\"window_msgs_sent\":%llu,\"credit_msgs_sent\":%llu,\"heartbeats_sent\":%llu,\"credit_stalls\":%llu,"
                    "\"leased\":%d,\"lease_ctl_sent\":%llu,\"lease_ctl_received\":%llu,\"max_data_in_flight\":%u,\"max_posted_sends\":%u,\"max_posted_recvs\":%u,\"send_size_hist_pow2\":[%s],\"recv_size_hist_pow2\":[%s],"
                    "\"events\":{\"arms\":%llu,\"waits\":%llu,\"wakeups_cq\":%llu,\"wakeups_kick\":%llu,\"timeouts\":%llu,\"timeouts_with_work\":%llu,\"spurious\":%llu,\"taken\":%llu,\"errors\":%llu,\"cq_send_work\":%llu,\"cq_recv_work\":%llu,\"timeout_send_work\":%llu,\"timeout_recv_work\":%llu}}\n",
                    c.label.c_str(), c.rank, link->poll_counters() ? 1 : 0, static_cast<unsigned long long>(v.polls), static_cast<unsigned long long>(v.empty_polls), static_cast<unsigned long long>(v.idle_waits),
                    static_cast<unsigned long long>(v.idle_wakeups_by_work), static_cast<unsigned long long>(v.idle_wait_ns), idle_req.c_str(), static_cast<unsigned long long>(v.spin_episodes), static_cast<unsigned long long>(v.spin_passes), static_cast<unsigned long long>(v.spin_ns), static_cast<unsigned long long>(v.head_rejections_leased), static_cast<unsigned long long>(v.msgs_sent), static_cast<unsigned long long>(v.msgs_received),
                    static_cast<unsigned long long>(v.data_segments_sent), static_cast<unsigned long long>(v.window_msgs_sent), static_cast<unsigned long long>(v.credit_msgs_sent), static_cast<unsigned long long>(v.heartbeats_sent),
                    static_cast<unsigned long long>(v.credit_stalls), v.segments_per_channel.empty() ? 0 : 1, static_cast<unsigned long long>(v.lease_ctl_sent), static_cast<unsigned long long>(v.lease_ctl_received), v.max_data_in_flight, v.max_posted_sends, v.max_posted_recvs,
                    h_send.c_str(), h_recv.c_str(), static_cast<unsigned long long>(v.event_arms), static_cast<unsigned long long>(v.event_waits), static_cast<unsigned long long>(v.event_wakeups_cq),
                    static_cast<unsigned long long>(v.event_wakeups_kick), static_cast<unsigned long long>(v.event_timeouts), static_cast<unsigned long long>(v.event_timeouts_with_work),
                    static_cast<unsigned long long>(v.event_spurious), static_cast<unsigned long long>(v.events_taken), static_cast<unsigned long long>(v.event_errors),
                    static_cast<unsigned long long>(v.event_cq_send_work), static_cast<unsigned long long>(v.event_cq_recv_work), static_cast<unsigned long long>(v.event_timeout_send_work),
                    static_cast<unsigned long long>(v.event_timeout_recv_work));
        std::fflush(stdout);
    }
#endif
    watched = nullptr;
    if (c.samples) std::fclose(c.samples);
    return 0;
    }
    catch (const boltccl::Error &e)
    {
        // A failed or aborted communicator: end through its destructor, never through std::terminate with a queue pair open.
        std::fprintf(stderr, "communicator_probe: FAILED %s\n", e.what());
        watched = nullptr;
        comm.reset();
        return 5;
    }
}
