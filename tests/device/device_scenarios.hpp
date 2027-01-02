#pragma once

// Two-rank device-memory scenarios over the public Communicator. Both ranks call run_scenario() with the same name, each with buffers of its
// own memory kind. The same code runs over TCP, over the mock fabric and (device_qualify) on hardware.

#include "device_buffer.hpp"

#include <boltccl/communicator.hpp>

#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

namespace devq
{

using boltccl::DataType;

struct Options
{
    std::string memory = "host";            // this rank's buffers
    std::vector<DataType> reduce_types;     // the same list on both ranks
    std::size_t big = (33u << 20) + 13;     // beyond one staging chunk (32 MiB)
    unsigned delay_ms = 50;                 // producer delay on CUDA streams
};

struct Run
{
    boltccl::Communicator &com;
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
    std::unique_ptr<Buffer> buffer(std::size_t bytes) const { return make_buffer(opt.memory, bytes ? bytes : 1); }
    void expect(Buffer &b, DataType type, std::size_t count, unsigned seed, int second, unsigned mod, const std::string &what)
    {
        const std::size_t bad = b.mismatches(type, count, seed, second, mod);
        check(bad == 0, what + ": " + std::to_string(bad) + " of " + std::to_string(count) + " elements wrong");
    }
};

// Both directions, one after the other. The sender's data is still being produced when it is submitted; the receiver's buffer has a pending
// write of its own that the received bytes must come after.
inline void p2p(Run &r)
{
    const std::size_t sizes[] = {1, 4065, (std::size_t{1} << 20) + 1, r.opt.big};
    unsigned seed = 1;
    for (std::size_t n : sizes)
    {
        auto buf = r.buffer(n);
        for (int sender = 0; sender < 2; ++sender, ++seed)
        {
            const std::string tag = "p2p " + std::to_string(n) + " from rank " + std::to_string(sender);
            if (r.rank == sender)
            {
                buf->fill(DataType::UInt8, n, seed, kByteMod, r.opt.delay_ms);
                r.done(r.com.send(buf->view(n), n, DataType::UInt8, r.peer(), buf->context()), tag);
                r.expect(*buf, DataType::UInt8, n, seed, -1, kByteMod, tag + " source unchanged");
            }
            else
            {
                // Later than the sender's, so the sender's bytes are on their way while this write is still pending.
                buf->fill(DataType::UInt8, n, seed + 100, kByteMod, 3 * r.opt.delay_ms);
                r.done(r.com.recv(buf->view(n), n, DataType::UInt8, r.peer(), buf->context()), tag);
                r.expect(*buf, DataType::UInt8, n, seed, -1, kByteMod, tag);
            }
        }
    }
}

// Several transfers outstanding in each direction with a collective in flight beside them.
inline void duplex(Run &r)
{
    const int k = 4;
    const std::size_t n = (3u << 20) + 5;
    std::vector<std::unique_ptr<Buffer>> out, in;
    std::vector<boltccl::Work> works;
    auto bcast = r.buffer(n);
    bcast->fill(DataType::UInt8, n, r.rank == 0 ? 90u : 91u, kByteMod, r.opt.delay_ms);
    for (int i = 0; i < k; ++i)
    {
        out.push_back(r.buffer(n));
        in.push_back(r.buffer(n));
        out[i]->fill(DataType::UInt8, n, 10u * r.rank + i + 1, kByteMod, i == 0 ? r.opt.delay_ms : 0);
        works.push_back(r.com.send(out[i]->view(n), n, DataType::UInt8, r.peer(), out[i]->context()));
        works.push_back(r.com.recv(in[i]->view(n), n, DataType::UInt8, r.peer(), in[i]->context()));
    }
    works.push_back(r.com.broadcast(bcast->view(n), 0, bcast->context()));
    for (auto &w : works) r.done(w, "duplex");
    for (int i = 0; i < k; ++i) r.expect(*in[i], DataType::UInt8, n, static_cast<unsigned>(10 * r.peer() + i + 1), -1, kByteMod, "duplex receive " + std::to_string(i));
    r.expect(*bcast, DataType::UInt8, n, 90u, -1, kByteMod, "duplex broadcast");
}

inline void allreduce(Run &r)
{
    for (DataType type : r.opt.reduce_types)
        for (std::size_t bytes : {std::size_t{40}, std::size_t{4} << 20, r.opt.big / 4 * 4})
        for (int slow = 0; slow < 2; ++slow) // one rank's input is produced long after the other's: rank 0 reduces, rank 1 sends
        {
            const std::size_t count = bytes / boltccl::datatype_size(type);
            auto buf = r.buffer(bytes);
            buf->fill(type, count, r.rank == 0 ? 3u : 5u, kTypedMod, r.rank == slow ? 3 * r.opt.delay_ms : 0);
            const std::string tag = "all_reduce " + std::string(boltccl::datatype_label(type)) + " " + std::to_string(count);
            r.done(r.com.all_reduce(buf->view(bytes), buf->view(bytes), count, type, boltccl::ReduceOp::Sum, buf->context()), tag);
            r.expect(*buf, type, count, 3u, 5, kTypedMod, tag);
        }
}

inline void gather_bcast(Run &r)
{
    for (std::size_t n : {std::size_t{17}, r.opt.big})
    {
        const std::string tag = std::to_string(n);
        auto in = r.buffer(n), out0 = r.buffer(n), out1 = r.buffer(n);
        in->fill(DataType::UInt8, n, 20u + r.rank, kByteMod, r.opt.delay_ms);
        r.done(r.com.all_gather(in->view(n), {out0->view(n), out1->view(n)}, in->context()), "all_gather " + tag);
        r.expect(*out0, DataType::UInt8, n, 20u, -1, kByteMod, "all_gather slot 0 " + tag);
        r.expect(*out1, DataType::UInt8, n, 21u, -1, kByteMod, "all_gather slot 1 " + tag);
        for (int root = 0; root < 2; ++root)
        {
            auto buf = r.buffer(n);
            buf->fill(DataType::UInt8, n, r.rank == root ? 30u + root : 40u, kByteMod, r.rank == root ? r.opt.delay_ms : 3 * r.opt.delay_ms);
            r.done(r.com.broadcast(buf->view(n), static_cast<std::size_t>(root), buf->context()), "broadcast " + tag);
            r.expect(*buf, DataType::UInt8, n, 30u + root, -1, kByteMod, "broadcast from " + std::to_string(root) + " " + tag);
        }
    }
}

inline bool known(const std::string &name) { return name == "p2p" || name == "duplex" || name == "allreduce" || name == "gather_bcast"; }

inline void run_scenario(const std::string &name, Run &r)
{
    if (name == "p2p") p2p(r);
    else if (name == "duplex") duplex(r);
    else if (name == "allreduce") allreduce(r);
    else if (name == "gather_bcast") gather_bcast(r);
    else r.check(false, "unknown scenario " + name);
    r.done(r.com.barrier(), name + " barrier");
}

} // namespace devq
