// A collective rejected on one rank must abort the communicator on every rank: without that, the rejecting rank's next collective is matched with
// the one the others still have pending and they get another call's data with no error. Groups of two, three and four. Public API only, so it also
// builds against releases that have the defect. Every wait is bounded: a hang fails the process. Run with a substring of a case name to run only
// that case, and a second argument to run only that world size.

#include <boltccl/communicator.hpp>

#include "mesh_test_support.hpp"

#include <cstdio>
#include <cstring>
#include <future>
#include <iostream>
#include <sys/wait.h>
#include <unistd.h>

namespace
{

using namespace boltccl;
using mesh_test::expect;
using std::chrono::milliseconds;

template <class Fn>
void bounded(const std::string &what, Fn fn, milliseconds limit = milliseconds(10000))
{
    auto done = std::async(std::launch::async, fn);
    if (done.wait_for(limit) != std::future_status::ready)
    {
        std::fprintf(stderr, "[HANG] %s\n", what.c_str());
        std::_Exit(3);
    }
    done.get();
}

void finish(const Work &w, const std::string &what)
{
    const auto deadline = std::chrono::steady_clock::now() + milliseconds(10000);
    while (!w.is_completed())
    {
        if (std::chrono::steady_clock::now() > deadline)
        {
            std::fprintf(stderr, "[HANG] %s\n", what.c_str());
            std::_Exit(3);
        }
        std::this_thread::sleep_for(milliseconds(1));
    }
}

struct Group
{
    std::vector<std::unique_ptr<Communicator>> comm;
    std::size_t size() const { return comm.size(); }
    explicit Group(std::size_t world) : comm(world)
    {
        const auto id = CommunicatorId::generate();
        std::vector<std::shared_ptr<CommunicatorListeners>> listeners(world);
        RankDirectory dir;
        for (std::size_t r = 0; r < world; ++r)
        {
            RankEndpoint e;
            e.rank = r;
            if (rank_accepts_connections(r, world))
            {
                listeners[r] = CommunicatorListeners::bind("127.0.0.1");
                e.control = listeners[r]->control();
                e.data = listeners[r]->data();
            }
            dir.entries.push_back(e);
        }
        std::vector<std::string> errors(world);
        std::vector<std::thread> threads;
        for (std::size_t r = 0; r < world; ++r)
            threads.emplace_back([&, r] {
                try
                {
                    CommunicatorOptions o;
                    o.rank = r;
                    o.world_size = world;
                    o.communicator_id = id;
                    o.rank_directory = dir;
                    o.listeners = listeners[r];
                    o.bootstrap_timeout = std::chrono::seconds(10);
                    comm[r] = Communicator::create(o);
                }
                catch (const std::exception &e) { errors[r] = e.what(); }
            });
        for (auto &t : threads) t.join();
        for (const auto &e : errors) expect(e.empty(), e);
    }
    void destroy()
    {
        for (auto &c : comm) c.reset();
    }
};

using Floats = std::vector<float>;
BufferView view(void *data, std::size_t bytes, MemoryKind kind = MemoryKind::Host)
{
    BufferView v{};
    v.memory_kind = kind;
    v.data = data;
    v.bytes = bytes;
    return v;
}
BufferView view(Floats &f) { return view(f.data(), f.size() * 4); }
Work sum(Communicator &c, Floats &f) { return c.all_reduce(view(f), view(f), f.size(), DataType::Float32, ReduceOp::Sum); }

bool has(const std::string &s, const std::string &part) { return s.find(part) != std::string::npos; }

template <class Fn>
std::string thrown(Fn fn)
{
    try { fn(); }
    catch (const std::exception &e) { return e.what(); }
    return {};
}

void healthy(Group &g)
{
    std::vector<Floats> data(g.size(), Floats(8, 1));
    std::vector<Work> works;
    for (std::size_t r = 0; r < g.size(); ++r) works.push_back(sum(*g.comm[r], data[r]));
    for (std::size_t r = 0; r < g.size(); ++r)
    {
        finish(works[r], "healthy all_reduce");
        expect(!works[r].has_error() && data[r][0] == static_cast<float>(g.size()), "healthy all_reduce");
    }
}

// The others wait in an all_reduce; the victim's matching call is rejected; it then makes another, valid, call of the same shape. Rank 0 is the
// judge of the descriptor exchange with three or more ranks, so it is a victim too.
void test_next_call_is_not_paired(std::size_t world)
{
    for (std::size_t victim = 0; victim < world; ++victim)
    {
        const std::string label = "world " + std::to_string(world) + ", rank " + std::to_string(victim);
        Group g(world);
        healthy(g);
        std::vector<Floats> mine(world, Floats(4, 1));
        Floats next(4, 2000);
        std::vector<Work> pending;
        for (std::size_t r = 0; r < world; ++r)
            if (r != victim) pending.push_back(sum(*g.comm[r], mine[r]));
        const std::string first = thrown([&] {
            BufferView v = view(nullptr, 16); // refused at the call, on this rank only, by every release
            g.comm[victim]->all_reduce(v, v, 4, DataType::Float32, ReduceOp::Sum);
        });
        std::vector<Work> second;
        const std::string later = thrown([&] { second.push_back(sum(*g.comm[victim], next)); });
        for (auto &w : second) finish(w, label + ": second call");
        for (auto &w : pending) finish(w, label + ": pending call");
        for (std::size_t r = 0, i = 0; r < world; ++r)
        {
            if (r == victim) continue;
            expect(pending[i++].has_error() && mine[r][0] == 1,
                   label + ": rank " + std::to_string(r) + " completed with another call's data: value " + std::to_string(static_cast<int>(mine[r][0])));
        }
        expect(has(first, "data is null"), label + ": the rejected call reports its own reason: " + first);
        expect(!later.empty(), label + ": a later submission on the rejecting rank succeeded");
    }
}

struct Rejection
{
    const char *name;
    const char *operation; // as it appears in the abort reason
    const char *reason;    // part of the original error
    std::function<void(Communicator &)> call;
};

Floats g_a(8, 1), g_b(8, 2), g_c(8, 0);
std::uint8_t g_bytes[64];

std::vector<BufferView> gather_outputs(std::size_t world)
{
    std::vector<BufferView> out;
    for (std::size_t r = 0; r < world; ++r) out.push_back(view(g_bytes + 8 * (r + 1), 8));
    return out;
}

std::vector<Rejection> rejections_without_provider(std::size_t world)
{
    const auto reduce = [](Communicator &c, BufferView s, BufferView r, std::size_t n, DataType t, ReduceOp op) { c.all_reduce(s, r, n, t, op); };
    std::vector<Rejection> all = {
        {"unregistered kind, all_reduce", "all_reduce", "cuda",
         [=](Communicator &c) { auto v = view(g_bytes, 32, MemoryKind::Cuda); reduce(c, v, v, 8, DataType::Float32, ReduceOp::Sum); }},
        {"unregistered kind, broadcast", "broadcast", "cuda", [](Communicator &c) { c.broadcast(view(g_bytes, 32, MemoryKind::Cuda), 0); }},
        {"unregistered kind, all_gather output", "all_gather", "cuda",
         [world](Communicator &c) {
             auto outputs = gather_outputs(world);
             outputs.back() = view(g_bytes + 8, 8, MemoryKind::Cuda);
             c.all_gather(view(g_bytes, 8), outputs);
         }},
        {"unknown memory kind", "broadcast", "MemoryKind", [](Communicator &c) { c.broadcast(view(g_bytes, 32, static_cast<MemoryKind>(77)), 0); }},
        {"null pointer", "all_reduce", "data is null",
         [=](Communicator &c) { reduce(c, view(nullptr, 32), view(nullptr, 32), 8, DataType::Float32, ReduceOp::Sum); }},
        {"short buffer", "all_reduce", "validate_buffer_view",
         [=](Communicator &c) { reduce(c, view(g_a.data(), 32), view(g_a.data(), 32), 4096, DataType::Float32, ReduceOp::Sum); }},
        {"unsupported operation", "all_reduce", "Sum",
         [=](Communicator &c) { reduce(c, view(g_a), view(g_a), 8, DataType::Float32, ReduceOp::Product); }},
        {"null broadcast buffer", "broadcast", "data is null", [](Communicator &c) { c.broadcast(view(nullptr, 32), 0); }},
        {"root out of range", "broadcast", "root", [](Communicator &c) { c.broadcast(view(g_a), 7); }},
        {"output count", "all_gather", "world_size", [](Communicator &c) { c.all_gather(view(g_bytes, 8), {view(g_bytes + 8, 8)}); }},
        {"output size", "all_gather", "size",
         [world](Communicator &c) {
             auto outputs = gather_outputs(world);
             outputs.back().bytes = 4;
             c.all_gather(view(g_bytes, 8), outputs);
         }},
    };
    // Defined for two operands only, so refused when there are more: every rank would refuse it, one rank alone is enough.
    if (world > 2)
        all.push_back({"float16 across 3+ ranks", "all_reduce", "N>2",
                       [=](Communicator &c) { reduce(c, view(g_a), view(g_a), 8, DataType::Float16, ReduceOp::Sum); }});
    return all;
}

// A stand-in CUDA provider: refuses page-locked memory the way the real one does (the pointer 'g_c') and accepts anything else without being used.
std::vector<Rejection> rejections_with_provider()
{
    register_memory_provider_factory(MemoryKind::Cuda, [](const BufferView &b, const ExecutionContext &) -> std::unique_ptr<ExternalMemoryProvider> {
        if (b.data == g_c.data()) throw std::invalid_argument("invalid_argument: a MemoryKind::Cuda buffer points to page-locked host memory");
        return nullptr;
    });
    return {
        {"rejected CUDA pointer", "all_reduce", "page-locked",
         [](Communicator &c) { auto v = view(g_c.data(), 32, MemoryKind::Cuda); c.all_reduce(v, v, 8, DataType::Float32, ReduceOp::Sum); }},
        {"out-of-place CUDA", "all_reduce", "out-of-place",
         [](Communicator &c) { c.all_reduce(view(g_a.data(), 32, MemoryKind::Cuda), view(g_b.data(), 32, MemoryKind::Cuda), 8, DataType::Float32, ReduceOp::Sum); }},
    };
}

// The peer is told over the control connection, but the data connection closing can overtake that frame (as with any abort); its reason is then the
// transport failure. It must fail either way; the named reason must be what it normally gets.
int g_named = 0, g_overtaken = 0;

void check_rejection(const Rejection &rejection, std::size_t world, std::size_t victim)
{
    const std::string label = std::string(rejection.name) + ", world " + std::to_string(world) + ", rank " + std::to_string(victim);
    Group g(world);
    healthy(g);
    // Every other rank has a collective of each kind outstanding, and a P2P receive from the victim.
    struct Buffers
    {
        Floats a = Floats(1 << 16, 1), b = Floats(64, 3), c = Floats(64, 0), p2p = Floats(64, 0);
        std::vector<Floats> gathered;
    };
    std::vector<Buffers> buffers(world);
    std::vector<Work> pending;
    for (std::size_t r = 0; r < world; ++r)
    {
        if (r == victim) continue;
        Buffers &m = buffers[r];
        Communicator &o = *g.comm[r];
        m.gathered.assign(world, Floats(64));
        std::vector<BufferView> outputs;
        for (auto &f : m.gathered) outputs.push_back(view(f));
        pending.push_back(sum(o, m.a));
        pending.push_back(o.broadcast(view(m.b), victim));
        pending.push_back(o.barrier());
        pending.push_back(o.all_gather(view(m.c), outputs));
        pending.push_back(o.recv(view(m.p2p), m.p2p.size(), DataType::Float32, victim));
    }
    std::string at_call;
    bounded(label + ": rejected call", [&] { at_call = thrown([&] { rejection.call(*g.comm[victim]); }); });
    expect(has(at_call, rejection.reason), label + ": original error: " + at_call);
    expect(g.comm[victim]->failed(), label + ": the rejecting rank is not failed when the call returns");
    for (auto &w : pending)
    {
        finish(w, label + ": pending work of another rank");
        expect(w.has_error(), label + ": an operation of another rank succeeded");
    }
    const std::string mine = g.comm[victim]->abort_reason();
    expect(has(mine, std::string(rejection.operation) + " rejected") && has(mine, rejection.reason), label + ": local reason: " + mine);
    std::vector<std::string> reasons(world);
    for (std::size_t r = 0; r < world; ++r)
    {
        expect(g.comm[r]->failed(), label + ": a rank is not failed");
        reasons[r] = g.comm[r]->abort_reason();
        if (r == victim) continue;
        // Named, and attributed to the rank that refused even if another rank relayed it first.
        const bool named = has(reasons[r], "rank " + std::to_string(victim) + " aborted") && has(reasons[r], std::string(rejection.operation) + " rejected") &&
                           has(reasons[r], rejection.reason);
        expect(named || has(reasons[r], "peer closed") || has(reasons[r], "transport_error") || has(reasons[r], "onnection reset") || has(reasons[r], "Broken pipe"),
               label + ": reason on rank " + std::to_string(r) + ": " + reasons[r]);
        ++(named ? g_named : g_overtaken);
    }
    for (std::size_t r = 0; r < world; ++r)
    {
        Floats again(8, 1);
        std::vector<BufferView> outputs;
        std::vector<Floats> gathered(world, Floats(8));
        for (auto &f : gathered) outputs.push_back(view(f));
        Communicator &comm = *g.comm[r];
        expect(has(thrown([&] { sum(comm, again); }), comm.abort_reason()), label + ": all_reduce after the abort");
        expect(!thrown([&] { comm.broadcast(view(again), 0); }).empty(), label + ": broadcast after the abort");
        expect(!thrown([&] { comm.all_gather(view(again), outputs); }).empty(), label + ": all_gather after the abort");
        expect(!thrown([&] { comm.barrier(); }).empty(), label + ": barrier after the abort");
        expect(!thrown([&] { comm.send(view(again), 8, DataType::Float32, (r + 1) % world); }).empty(), label + ": send after the abort");
        expect(comm.abort_reason() == reasons[r], label + ": a later call replaced the first reason");
    }
    bounded(label + ": destroy", [&] { g.destroy(); });
}

void run_rejections(const std::vector<Rejection> &all, std::size_t world)
{
    const int before = mesh_test::open_fd_count();
    for (const auto &r : all)
        for (std::size_t victim : {std::size_t{0}, std::size_t{1}, world - 1})
        {
            if (victim == 1 && world == 2) continue; // the same as world - 1
            check_rejection(r, world, victim);
        }
    expect(mesh_test::open_fd_count() == before, "descriptors leaked");
}

// The rejecting rank's own earlier collectives, which the others have not matched yet, fail too.
void test_own_pending_operations_fail(std::size_t world)
{
    for (std::size_t victim = 0; victim < world; ++victim)
    {
        Group g(world);
        healthy(g);
        Floats a(1 << 16, 1), b(64, 1);
        Communicator &c = *g.comm[victim];
        std::vector<Work> pending = {sum(c, a), sum(c, b), c.barrier()};
        expect(!thrown([&] { c.broadcast(view(g_a), 9); }).empty(), "not rejected");
        for (auto &w : pending)
        {
            finish(w, "own pending work");
            expect(w.has_error() && has(w.error(), "abort"), "own pending work: " + (w.has_error() ? w.error() : std::string("succeeded")));
        }
        bounded("destroy", [&] { g.destroy(); });
    }
}

// Every rank streams collectives from its own thread while one rank (sometimes two at once) is refused: the large all_reduces are caught in their
// data phase (the ring with three or more ranks). Everything ends, a Work that succeeds has the right sum, and nothing succeeds afterwards.
void test_concurrent_submission(std::size_t world)
{
    constexpr std::size_t kOps = 60, kElems = 1 << 17;
    for (int round = 0; round < 24; ++round)
    {
        Group g(world);
        const std::size_t victim = static_cast<std::size_t>(round) % world;
        std::atomic<std::size_t> started{0};
        std::atomic<bool> stop{false};
        std::vector<std::vector<Work>> works(world);
        std::vector<std::vector<Floats>> data(world, std::vector<Floats>(kOps));
        for (auto &d : data)
            for (auto &f : d) f.assign(kElems, 1);
        std::vector<std::thread> threads;
        for (std::size_t r = 0; r < world; ++r)
            threads.emplace_back([&, r] {
                ++started;
                try
                {
                    for (std::size_t i = 0; i < kOps && !stop; ++i)
                        works[r].push_back(i % 2 ? g.comm[r]->barrier() : sum(*g.comm[r], data[r][i]));
                }
                catch (const std::exception &) {}
            });
        while (started < world) std::this_thread::yield();
        std::this_thread::sleep_for(std::chrono::microseconds(700 * (round % 12)));
        std::thread second;
        if (round % 4 >= 2) second = std::thread([&] { thrown([&] { g.comm[(victim + 1) % world]->broadcast(view(g_a), 9); }); });
        bounded("concurrent rejection", [&] { thrown([&] { g.comm[victim]->broadcast(view(g_b), 9); }); });
        if (second.joinable()) bounded("second rejection", [&] { second.join(); });
        stop = true;
        bounded("submitters", [&] { for (auto &t : threads) t.join(); });
        for (std::size_t r = 0; r < world; ++r)
        {
            for (std::size_t i = 0; i < works[r].size(); ++i)
            {
                finish(works[r][i], "work submitted concurrently");
                if (works[r][i].has_error() || i % 2) continue;
                for (float x : data[r][i]) expect(x == static_cast<float>(world), "a successful all_reduce has the wrong sum");
            }
            bounded("peer failed", [&] { while (!g.comm[r]->failed()) std::this_thread::sleep_for(milliseconds(1)); });
            expect(!thrown([&] { g.comm[r]->barrier(); }).empty(), "submission after the abort");
        }
        bounded("destroy", [&] { g.destroy(); });
    }
}

// A rejected point-to-point call is not a collective: the communicator stays usable.
void test_p2p_rejection_keeps_communicator(std::size_t world)
{
    Group g(world);
    expect(!thrown([&] { g.comm[0]->send(view(g_bytes, 32, MemoryKind::Cuda), 32, DataType::UInt8, 1); }).empty(), "not rejected");
    expect(!thrown([&] { g.comm[world - 1]->recv(view(nullptr, 32), 32, DataType::UInt8, 0); }).empty(), "not rejected");
    for (auto &c : g.comm) expect(!c->failed(), "a P2P rejection aborted the communicator");
    healthy(g);
}

// A barrier algorithm that only one rank was told to use, and that cannot run a barrier, is refused by that rank before anything is sent. The
// setting is read from the environment at creation, so the ranks are processes. Must run before any thread of this process exists.
void test_barrier_override_on_one_rank(std::size_t world)
{
    for (std::size_t victim : {std::size_t{0}, world - 1})
    {
        std::vector<std::shared_ptr<CommunicatorListeners>> listeners(world);
        RankDirectory dir;
        const auto id = CommunicatorId::generate();
        for (std::size_t r = 0; r < world; ++r)
        {
            RankEndpoint e;
            e.rank = r;
            if (rank_accepts_connections(r, world))
            {
                listeners[r] = CommunicatorListeners::bind("127.0.0.1");
                e.control = listeners[r]->control();
                e.data = listeners[r]->data();
            }
            dir.entries.push_back(e);
        }
        std::cout.flush();
        std::vector<pid_t> pids;
        for (std::size_t r = 0; r < world; ++r)
        {
            const pid_t pid = fork();
            expect(pid >= 0, "fork failed");
            if (pid == 0)
            {
                alarm(20); // a rank left waiting is the defect
                int code = 1;
                try
                {
                    if (r == victim) setenv("BOLTCCL_BARRIER_ALGORITHM", "ring", 1);
                    CommunicatorOptions o;
                    o.rank = r;
                    o.world_size = world;
                    o.communicator_id = id;
                    o.rank_directory = dir;
                    o.listeners = listeners[r];
                    auto c = Communicator::create(o);
                    // Another rank's call may be refused outright, if the abort arrives before it is made.
                    std::string error = thrown([&] {
                        Work w = c->barrier();
                        w.wait();
                        if (w.has_error()) throw std::runtime_error(w.error());
                    });
                    const bool local = r != victim || (has(error, "ring") && has(c->abort_reason(), "barrier rejected"));
                    code = !error.empty() && local && !thrown([&] { c->barrier(); }).empty() ? 0 : 2;
                }
                catch (const std::exception &e) { std::cerr << "  rank " << r << ": " << e.what() << "\n"; }
                _exit(code);
            }
            pids.push_back(pid);
        }
        listeners.clear();
        for (std::size_t r = 0; r < world; ++r)
        {
            int status = 0;
            expect(waitpid(pids[r], &status, 0) == pids[r], "waitpid");
            expect(WIFEXITED(status) && WEXITSTATUS(status) == 0,
                   "world " + std::to_string(world) + ", rank " + std::to_string(victim) + " refusing: rank " + std::to_string(r) +
                       (WIFSIGNALED(status) ? " was left waiting" : " exit " + std::to_string(WEXITSTATUS(status))));
        }
    }
}

} // namespace

int main(int argc, char **argv)
{
    const std::pair<const char *, std::function<void(std::size_t)>> cases[] = {
        {"barrier override on one rank", [](std::size_t world) { if (world > 2) test_barrier_override_on_one_rank(world); }}, // forks: first
        {"next call is not paired", test_next_call_is_not_paired},
        {"rejections without a provider", [](std::size_t world) { run_rejections(rejections_without_provider(world), world); }},
        {"own pending operations", test_own_pending_operations_fail},
        {"concurrent submission", test_concurrent_submission},
        {"point-to-point rejection", test_p2p_rejection_keeps_communicator},
        {"rejections with a provider", [](std::size_t world) { run_rejections(rejections_with_provider(), world); }}, // registers a process-wide provider: last
    };
    const std::size_t only = argc > 2 ? std::strtoul(argv[2], nullptr, 10) : 0;
    for (const auto &c : cases)
    {
        if (argc > 1 && !std::strstr(c.first, argv[1])) continue;
        for (std::size_t world : {std::size_t{2}, std::size_t{3}, std::size_t{4}})
        {
            if (only != 0 && world != only) continue;
            try
            {
                c.second(world);
            }
            catch (const std::exception &e)
            {
                std::cerr << "[FAIL] " << c.first << " (world " << world << "): " << e.what() << "\n";
                return 1;
            }
        }
        std::cout << "[PASS] " << c.first << std::endl;
    }
    std::cout << "       the reason named the rejecting rank " << g_named << " times, was overtaken by a connection closing " << g_overtaken << " times" << std::endl;
    if (g_named + g_overtaken > 0 && g_named <= g_overtaken)
    {
        std::cerr << "[FAIL] the other ranks are not normally told why\n";
        return 1;
    }
    return 0;
}
