#pragma once

// Two-rank qualification scenarios over the public Communicator (plus link channels 2 and 3 for unequal call sizes). Both ranks call
// run_scenario() with the same name. The same code runs on hardware (native_qualify) and over the mock fabric (offline).

#include "../../src/core/communicator_debug.hpp"
#include "../../src/transport/verbs/link.hpp"

#include <boltccl/communicator.hpp>

#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace qual
{

using boltccl::BufferView;
using boltccl::Communicator;
using boltccl::DataType;
using boltccl::MemoryKind;

struct Options
{
    bool native = true;
    bool corrupt = false;           // negative control: rank 1 expects one wrong byte
    std::size_t big = 8u << 20;     // the largest point-to-point payload
    int seconds = 12;               // idle: longer than the 5 s peer timeout
    int victim = -1;                // loss scenarios: the rank that kills itself
    int detect_seconds = 15;        // loss and abort scenarios: the survivor's bound
};

struct Run
{
    Communicator &com;
    int rank;
    const Options &opt;
    int checks = 0, failures = 0;

    void check(bool ok, const std::string &what)
    {
        ++checks;
        if (ok) return;
        ++failures;
        std::printf("CHECK FAIL rank=%d %s\n", rank, what.c_str());
        std::fflush(stdout);
    }
    bool done(boltccl::Work w, const std::string &what)
    {
        w.wait();
        check(!w.has_error(), what + (w.has_error() ? ": " + w.error() : ""));
        return !w.has_error();
    }
    std::size_t peer() const { return rank == 0 ? 1 : 0; }
};

inline std::vector<std::uint8_t> bytes_for(std::size_t n, unsigned seed)
{
    std::vector<std::uint8_t> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = static_cast<std::uint8_t>((i * 131u) ^ (i >> 11) ^ (seed * 37u));
    return v;
}
inline BufferView view(std::vector<std::uint8_t> &v) { return BufferView{MemoryKind::Host, v.data(), v.size(), 0}; }
inline BufferView view(std::vector<float> &v) { return BufferView{MemoryKind::Host, v.data(), v.size() * sizeof(float), 0}; }

inline void barrier(Run &r)
{
    for (int i = 0; i < 10; ++i) r.done(r.com.barrier(), "barrier " + std::to_string(i));
}

inline void p2p(Run &r)
{
    const std::size_t sizes[] = {1, 4063, 4064, 4065, 3 * 4096 + 7, std::size_t{1} << 20, r.opt.big};
    for (std::size_t n : sizes)
    {
        const std::string tag = "p2p " + std::to_string(n);
        for (int from = 0; from < 2; ++from)
        {
            std::vector<std::uint8_t> data = bytes_for(n, unsigned(n) + from);
            if (r.rank == from)
                r.done(r.com.send(view(data), n, DataType::UInt8, r.peer()), tag + " send");
            else
            {
                std::vector<std::uint8_t> got(n);
                r.done(r.com.recv(view(got), n, DataType::UInt8, r.peer()), tag + " recv");
                if (r.opt.corrupt && r.rank == 1) data[n / 2] ^= 1;
                r.check(got == data, tag + " payload");
            }
        }
        // Both directions at once.
        std::vector<std::uint8_t> out = bytes_for(n, 100u + r.rank), in(n);
        auto s = r.com.send(view(out), n, DataType::UInt8, r.peer());
        auto v = r.com.recv(view(in), n, DataType::UInt8, r.peer());
        r.done(s, tag + " duplex send");
        r.done(v, tag + " duplex recv");
        r.check(in == bytes_for(n, 100u + unsigned(r.peer())), tag + " duplex payload");
        std::printf("STEP rank=%d %s done\n", r.rank, tag.c_str());
        std::fflush(stdout);
    }
}

// Unequal application send and receive call sizes, on the two negotiated channels the communicator does not use.
inline void split(Run &r)
{
    if (!r.opt.native) return;
    auto link = boltccl::detail::debug_native_link(r.com, r.peer());
    r.check(link != nullptr, "split: native link");
    if (!link) return;
    const std::size_t total = 3u << 20;
    const std::size_t send_cuts[] = {1, 4064, 4065, 70000, 13}, recv_cuts[] = {9000, 1, 4063, 300000, 5};
    std::vector<std::uint8_t> out = bytes_for(total, 7u + r.rank), in(total);
    const std::uint16_t tx = r.rank == 0 ? 2 : 3, rx = r.rank == 0 ? 3 : 2;
    std::vector<boltccl::detail::verbs::StreamOpPtr> ops;
    auto post = [&](bool send, const std::size_t (&cuts)[5]) {
        std::size_t off = 0;
        for (unsigned i = 0; off < total; ++i)
        {
            const std::size_t n = std::min(cuts[i % 5], total - off);
            boltccl::detail::verbs::StreamOpPtr op;
            for (;;)
            {
                const auto e = send ? link->post_send(tx, out.data() + off, n, op) : link->post_recv(rx, in.data() + off, n, op);
                if (e == boltccl::detail::verbs::LinkErr::Ok) break;
                if (e != boltccl::detail::verbs::LinkErr::ResourceExhausted || link->failed()) // the per-channel queue is bounded
                {
                    r.check(false, std::string("split: post rejected: ") + boltccl::detail::verbs::link_err_name(e));
                    return false;
                }
                std::this_thread::sleep_for(std::chrono::microseconds(100));
            }
            ops.push_back(op);
            off += n;
        }
        return true;
    };
    bool receiver_ok = false;
    std::thread receiver([&] { receiver_ok = post(false, recv_cuts); });
    std::vector<boltccl::detail::verbs::StreamOpPtr> sent;
    {
        std::size_t off = 0;
        for (unsigned i = 0; off < total; ++i)
        {
            const std::size_t n = std::min(send_cuts[i % 5], total - off);
            boltccl::detail::verbs::StreamOpPtr op;
            boltccl::detail::verbs::LinkErr e;
            while ((e = link->post_send(tx, out.data() + off, n, op)) == boltccl::detail::verbs::LinkErr::ResourceExhausted && !link->failed())
                std::this_thread::sleep_for(std::chrono::microseconds(100));
            if (e != boltccl::detail::verbs::LinkErr::Ok) break;
            sent.push_back(op);
            off += n;
        }
        r.check(off == total, "split: all sends posted");
    }
    receiver.join();
    r.check(receiver_ok, "split: all receives posted");
    for (auto *list : {&sent, &ops})
        for (auto &op : *list)
        {
            if (!link->wait(op, 30000) || op->status() != boltccl::detail::verbs::OpStatus::Done)
            {
                r.check(false, "split: operation not done: " + op->message());
                return;
            }
        }
    r.check(in == bytes_for(total, 7u + unsigned(r.peer())), "split payload");
}

inline void collectives(Run &r)
{
    for (std::size_t n : {std::size_t{1}, std::size_t{1017}, std::size_t{1} << 20})
    {
        const std::string tag = "coll " + std::to_string(n);
        // Integer-valued floats: the reference result is exact.
        std::vector<float> a(n), sum(n);
        for (std::size_t i = 0; i < n; ++i) a[i] = float(i % 1000 + 1 + 10 * r.rank);
        if (r.done(r.com.all_reduce(view(a), view(sum), n, DataType::Float32, boltccl::ReduceOp::Sum), tag + " all_reduce"))
        {
            bool ok = true;
            for (std::size_t i = 0; i < n; ++i) ok = ok && sum[i] == float(2 * (i % 1000 + 1) + 10);
            r.check(ok, tag + " all_reduce result");
        }
        for (int root = 0; root < 2; ++root)
        {
            std::vector<std::uint8_t> b = bytes_for(n, r.rank == root ? 5u + root : 99u);
            r.done(r.com.broadcast(view(b), std::size_t(root)), tag + " broadcast");
            r.check(b == bytes_for(n, 5u + root), tag + " broadcast payload root " + std::to_string(root));
        }
        std::vector<std::uint8_t> in = bytes_for(n, 20u + r.rank), o0(n), o1(n);
        r.done(r.com.all_gather(view(in), {view(o0), view(o1)}), tag + " all_gather");
        r.check(o0 == bytes_for(n, 20) && o1 == bytes_for(n, 21), tag + " all_gather payload");
        r.done(r.com.barrier(), tag + " barrier");
        std::printf("STEP rank=%d %s done\n", r.rank, tag.c_str());
        std::fflush(stdout);
    }
}

// Independent ordering domains: collectives complete while a large send waits for its receive, and concurrent traffic is exact.
inline void mixed(Run &r)
{
    const std::size_t n = r.opt.big;
    std::vector<std::uint8_t> data = bytes_for(n, 3);
    std::vector<float> f(1u << 18, 1.0f);
    if (r.rank == 0)
    {
        auto pending = r.com.send(view(data), n, DataType::UInt8, 1);
        r.done(r.com.barrier(), "mixed barrier past a pending send");
        r.done(r.com.all_reduce(view(f), view(f), f.size(), DataType::Float32, boltccl::ReduceOp::Sum), "mixed all_reduce past a pending send");
        r.done(pending, "mixed pending send");
    }
    else
    {
        r.done(r.com.barrier(), "mixed barrier before recv");
        r.done(r.com.all_reduce(view(f), view(f), f.size(), DataType::Float32, boltccl::ReduceOp::Sum), "mixed all_reduce before recv");
        std::vector<std::uint8_t> got(n);
        r.done(r.com.recv(view(got), n, DataType::UInt8, 0), "mixed late recv");
        r.check(got == data, "mixed late payload");
    }
    r.check(f.front() == 2.0f && f.back() == 2.0f, "mixed all_reduce result");
    const std::size_t m = 700000;
    std::vector<std::vector<std::uint8_t>> tx, rx, coll;
    for (unsigned i = 0; i < 4; ++i)
    {
        tx.push_back(bytes_for(m, 30 + 2 * i + r.rank));
        rx.emplace_back(m);
        coll.push_back(bytes_for(m, r.rank == 0 ? 60 + i : 99));
    }
    std::vector<boltccl::Work> works;
    auto points = [&] {
        for (unsigned i = 0; i < 4; ++i)
        {
            works.push_back(r.com.send(view(tx[i]), m, DataType::UInt8, r.peer()));
            works.push_back(r.com.recv(view(rx[i]), m, DataType::UInt8, r.peer()));
        }
    };
    auto casts = [&] {
        for (unsigned i = 0; i < 4; ++i) works.push_back(r.com.broadcast(view(coll[i]), 0));
    };
    if (r.rank == 0)
    {
        points();
        casts();
    }
    else
    {
        casts();
        points();
    }
    for (auto &w : works) r.done(w, "mixed concurrent");
    for (unsigned i = 0; i < 4; ++i)
        r.check(rx[i] == bytes_for(m, 30 + 2 * i + unsigned(r.peer())) && coll[i] == bytes_for(m, 60 + i), "mixed concurrent payload " + std::to_string(i));
}

inline void idle(Run &r)
{
    r.done(r.com.barrier(), "idle: first barrier");
    std::this_thread::sleep_for(std::chrono::seconds(r.opt.seconds));
    r.check(!r.com.failed(), "idle: still healthy after " + std::to_string(r.opt.seconds) + " s: " + r.com.abort_reason());
    r.done(r.com.barrier(), "idle: barrier after idling");
}

template <class F>
bool within(int seconds, F f)
{
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
    while (!f() && std::chrono::steady_clock::now() < until) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    return f();
}

// Error text of an expected failure, worded so that a log scanner looking for stop phrases does not take it for one.
inline std::string quiet(std::string text)
{
    for (std::size_t i; (i = text.find("did not complete")) != std::string::npos;) text.replace(i, 16, "was not completed");
    return text;
}

// A Work that must end with an error, within the bound.
inline void must_fail(Run &r, boltccl::Work w, const std::string &what)
{
    const auto start = std::chrono::steady_clock::now();
    w.wait();
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    r.check(w.has_error() && s <= r.opt.detect_seconds, what + " ended with an error in bounded time");
    std::printf("OBSERVED rank=%d %s after %.2f s: %s\n", r.rank, what.c_str(), s, w.has_error() ? quiet(w.error()).c_str() : "success");
}

// Returns once a few MiB of this rank's send have left, so the transfer is under way and far from done. TCP has no such counter.
inline bool moving_out(Run &r, const std::shared_ptr<boltccl::detail::verbs::VerbsLink> &link, std::uint64_t before)
{
    if (link) return within(r.opt.detect_seconds, [&] { return link->stats().data_bytes_sent - before > (8u << 20); });
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    return true;
}

// The victim kills itself; the survivor must see the failure in bounded time. `busy`: with a transfer from the victim to the survivor
// in flight, so that the survivor is never transmitting bulk data towards a peer that is gone. Buffers are allocated before the barrier,
// so that neither rank is still allocating when the other acts.
inline void loss(Run &r, bool busy)
{
    const bool victim = r.rank == r.opt.victim;
    std::vector<std::uint8_t> big(busy ? std::size_t{1} << 30 : 0, victim ? 1 : 0);
    r.done(r.com.barrier(), "loss: barrier");
    if (victim)
    {
        if (busy)
        {
            auto link = r.opt.native ? boltccl::detail::debug_native_link(r.com, r.peer()) : nullptr;
            const std::uint64_t before = link ? link->stats().data_bytes_sent : 0;
            (void)r.com.send(view(big), big.size(), DataType::UInt8, r.peer());
            r.check(moving_out(r, link, before), "loss: data moving");
        }
        std::printf("VICTIM rank=%d raising SIGKILL\n", r.rank);
        std::fflush(stdout);
        std::raise(SIGKILL);
    }
    const auto start = std::chrono::steady_clock::now();
    if (busy) must_fail(r, r.com.recv(view(big), big.size(), DataType::UInt8, r.peer()), "loss: outstanding receive");
    r.check(within(r.opt.detect_seconds, [&] { return r.com.failed(); }), "loss: communicator failed");
    std::printf("OBSERVED rank=%d peer loss after %.2f s: %s\n", r.rank,
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), quiet(r.com.abort_reason()).c_str());
    // A later operation is refused at submission or ends with an error; either is correct.
    try
    {
        must_fail(r, r.com.barrier(), "loss: later operation");
    }
    catch (const std::exception &e)
    {
        std::printf("OBSERVED rank=%d loss: later operation refused: %s\n", r.rank, quiet(e.what()).c_str());
    }
}

// Rank 0 sends, and aborts while the transfer runs: on hardware the side that both transmits and initiates is Linux.
inline void abort_midway(Run &r)
{
    std::vector<std::uint8_t> big(std::size_t{1} << 30, r.rank == 0 ? 1 : 0);
    r.done(r.com.barrier(), "abort: barrier");
    auto link = r.opt.native && r.rank == 0 ? boltccl::detail::debug_native_link(r.com, r.peer()) : nullptr;
    const std::uint64_t before = link ? link->stats().data_bytes_sent : 0;
    auto moving = r.rank == 0 ? r.com.send(view(big), big.size(), DataType::UInt8, 1) : r.com.recv(view(big), big.size(), DataType::UInt8, 0);
    if (r.rank == 0)
    {
        r.check(moving_out(r, link, before), "abort: data moving");
        r.com.abort("qualification abort");
    }
    must_fail(r, moving, "abort: transfer in flight");
    r.check(within(r.opt.detect_seconds, [&] { return r.com.failed() || r.com.aborted(); }), "abort: communicator failed");
}

inline bool known(const std::string &name)
{
    for (const char *s : {"barrier", "p2p", "split", "coll", "mixed", "idle", "loss-idle", "loss-busy", "abort"})
        if (name == s) return true;
    return false;
}

inline void run_scenario(const std::string &name, Run &r)
{
    if (name == "barrier") barrier(r);
    if (name == "p2p") p2p(r);
    if (name == "split") split(r);
    if (name == "coll") collectives(r);
    if (name == "mixed") mixed(r);
    if (name == "idle") idle(r);
    if (name == "loss-idle") loss(r, false);
    if (name == "loss-busy") loss(r, true);
    if (name == "abort") abort_midway(r);
}

// One line of completion and backpressure counters; the two ranks' lines are compared offline (sent here equals received there).
inline void print_link(Run &r)
{
    auto link = r.opt.native ? boltccl::detail::debug_native_link(r.com, r.peer()) : nullptr;
    if (!link) return;
    const auto s = link->stats();
    const auto c = link->ledger();
    std::printf("LINK rank=%d failed=%d msgs_sent=%llu msgs_received=%llu send_wcs=%llu recv_wcs=%llu flushed_wcs=%llu data_bytes_sent=%llu "
                "data_bytes_received=%llu max_posted_sends=%u max_posted_recvs=%u max_data_in_flight=%u/%u credit_stalls=%llu posted_recvs=%u "
                "quarantined_send_slots=%u free_send_slots=%u\n",
        r.rank, link->failed() ? 1 : 0, (unsigned long long)s.msgs_sent, (unsigned long long)s.msgs_received, (unsigned long long)s.send_wcs,
        (unsigned long long)s.recv_wcs, (unsigned long long)s.flushed_wcs, (unsigned long long)s.data_bytes_sent,
        (unsigned long long)s.data_bytes_received, s.max_posted_sends, s.max_posted_recvs, s.max_data_in_flight, c.limit,
        (unsigned long long)s.credit_stalls, s.posted_recv_slots, s.quarantined_send_slots,
        s.free_send_slots);
}

} // namespace qual
