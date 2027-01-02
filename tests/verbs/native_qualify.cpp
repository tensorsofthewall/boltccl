// Hardware qualification program for the native Verbs transport. It never arms, attaches or configures anything.
//
//   native_qualify probe [--cycles N] [--expect-hop H]
//       opens the device as Communicator would, registers pools of the link's size, releases everything; no traffic, no peer.
//   native_qualify run --rank R --host H --port P --scenarios a,b,... [--seconds S] [--victim R] [--cycles N] [--expect-hop H]
//       H is rank 0's address (rank 0 listens on P and P+1). Scenarios: barrier p2p split coll mixed idle loss-idle loss-busy abort.
//
// Device, GID index and transport come from BOLTCCL_VERBS_DEVICE, BOLTCCL_VERBS_GID_INDEX and BOLTCCL_TRANSPORT; `run` requires
// BOLTCCL_TRANSPORT=native (--allow-tcp exists to rehearse the command line without a device). Last line: RESULT PASS or RESULT FAIL.

#include "qual_scenarios.hpp"

#include "../../src/transport/verbs/native_config.hpp"

#include <boltccl/error.hpp>

#include <atomic>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <unistd.h>

using namespace boltccl::detail::verbs;

namespace
{

struct Seen
{
    std::mutex mutex;
    std::vector<std::uint32_t> qpns;
} seen;

// Records what each endpoint reports about itself.
class ReportingFactory final : public NativeFactory
{
public:
    explicit ReportingFactory(std::shared_ptr<NativeFactory> inner) : inner_(std::move(inner)) {}
    std::unique_ptr<NativeEndpoint> open(const NativeDeviceSelector &selector, const NativeQueueSizes &sizes, std::string &error) override
    {
        auto endpoint = inner_->open(selector, sizes, error);
        if (!endpoint)
        {
            std::printf("ENDPOINT open failed: %s\n", error.c_str());
            return nullptr;
        }
        std::printf("ENDPOINT %s\n", endpoint->describe().c_str());
        std::fflush(stdout);
        std::lock_guard<std::mutex> lock(seen.mutex);
        seen.qpns.push_back(endpoint->local_info().qpn);
        return endpoint;
    }

private:
    std::shared_ptr<NativeFactory> inner_;
};

struct Args
{
    std::string mode, host, scenarios;
    int rank = -1, port = 0, cycles = 1, expect_hop = -1, watchdog = 240;
    bool allow_tcp = false;
    qual::Options opt;
};

bool hop_ok(const Args &a)
{
    std::lock_guard<std::mutex> lock(seen.mutex);
    for (std::uint32_t q : seen.qpns)
        if (a.expect_hop >= 0 && int((q >> 8) & 0xffffu) != a.expect_hop)
        {
            std::printf("CHECK FAIL queue pair 0x%06x is not on hop %d\n", q, a.expect_hop);
            return false;
        }
    return true;
}

int probe(const Args &a, const NativeSetup &setup)
{
    if (!setup.factory)
    {
        std::printf("CHECK FAIL this build has no native Verbs support\n");
        return 1;
    }
    const std::size_t send_bytes = setup.link.send_slots * std::size_t(setup.link.slot_bytes);
    const std::size_t recv_bytes = (setup.link.recv_data_slots + setup.link.recv_ctl_slots) * std::size_t(setup.link.slot_bytes);
    std::printf("POOLS send=%u x %zu = %zu recv=%u x %zu = %zu bytes, 16 KiB aligned\n", setup.link.send_slots, std::size_t(setup.link.slot_bytes), send_bytes,
        setup.link.recv_data_slots + setup.link.recv_ctl_slots, std::size_t(setup.link.slot_bytes), recv_bytes);
    int failures = 0;
    for (int i = 0; i < a.cycles; ++i)
    {
        void *send_pool = std::aligned_alloc(16384, send_bytes), *recv_pool = std::aligned_alloc(16384, recv_bytes);
        std::string error;
        auto endpoint = setup.factory->open(setup.device, {setup.link.send_slots, setup.link.recv_data_slots + setup.link.recv_ctl_slots}, error);
        bool ok = endpoint != nullptr && send_pool != nullptr && recv_pool != nullptr;
        if (ok)
        {
            const auto caps = endpoint->qp().caps();
            const bool s = endpoint->registry().register_region(send_pool, send_bytes);
            const bool r = endpoint->registry().register_region(recv_pool, recv_bytes);
            std::printf("CYCLE %d register send=%d recv=%d caps send_wr=%u recv_wr=%u max_msg=%zu\n", i, s, r, caps.max_send_wr, caps.max_recv_wr,
                static_cast<std::size_t>(caps.max_msg_bytes));
            ok = s && r && caps.max_send_wr >= setup.link.send_slots && caps.max_recv_wr >= setup.link.recv_data_slots + setup.link.recv_ctl_slots &&
                caps.max_msg_bytes >= setup.link.slot_bytes;
            // A pool whose registration cannot be removed is never freed (the device may still write to it): it is left allocated and the cycle is not ok.
            if (s && endpoint->registry().unregister_region(send_pool) != 0) { send_pool = nullptr; ok = false; std::printf("CYCLE %d deregistration of the send pool FAILED: the pool is kept\n", i); }
            if (r && endpoint->registry().unregister_region(recv_pool) != 0) { recv_pool = nullptr; ok = false; std::printf("CYCLE %d deregistration of the receive pool FAILED: the pool is kept\n", i); }
        }
        endpoint.reset();
        std::free(send_pool);
        std::free(recv_pool);
        std::printf("CYCLE %d %s\n", i, ok ? "ok" : "FAILED");
        failures += ok ? 0 : 1;
    }
    failures += hop_ok(a) ? 0 : 1;
    return failures == 0 ? 0 : 1;
}

int run_once(const Args &a, const NativeSetup &setup, const std::vector<std::string> &scenarios, int cycle)
{
    boltccl::CommunicatorOptions o;
    o.rank = static_cast<std::size_t>(a.rank);
    o.bootstrap_timeout = std::chrono::milliseconds(60000);
    const auto p = static_cast<std::uint16_t>(a.port);
    // Rank 1 listens nowhere in a two-rank mesh: its entries only have to be well formed.
    o.rank_directory.entries = {{0, {a.host, p}, {a.host, static_cast<std::uint16_t>(p + 1)}},
        {1, {a.host, static_cast<std::uint16_t>(p + 2)}, {a.host, static_cast<std::uint16_t>(p + 3)}}};
    g_native_setup_override = &setup;
    std::unique_ptr<boltccl::Communicator> com = boltccl::Communicator::create(o);
    g_native_setup_override = nullptr;

    qual::Run r{*com, a.rank, a.opt};
    const bool native = boltccl::detail::debug_native_link(*com, r.peer()) != nullptr;
    std::printf("SELECTED rank=%d cycle=%d transport=%s\n", a.rank, cycle, native ? "native" : "tcp");
    r.check(native == a.opt.native, "transport selection");
    r.check((com->capabilities().negotiation().transport == boltccl::TransportKind::Rdma) == a.opt.native, "negotiated transport");
    qual::print_link(r); // before any operation: the receives are already posted

    std::atomic<bool> finished{false};
    struct Joiner
    {
        std::atomic<bool> &finished;
        std::thread thread;
        void stop()
        {
            finished = true;
            if (thread.joinable()) thread.join();
        }
        ~Joiner() { stop(); } // also when an operation throws
    } watchdog{finished, std::thread([&] {
        if (qual::within(a.watchdog, [&] { return finished.load(); })) return;
        std::printf("CHECK FAIL watchdog after %d s: aborting the communicator\n", a.watchdog);
        std::fflush(stdout);
        com->abort("qualification watchdog"); // flushes the queue pair; a plain kill with work posted is what this avoids
        if (qual::within(30, [&] { return finished.load(); })) return;
        std::printf("RESULT FAIL watchdog: still blocked 30 s after the abort\n");
        std::fflush(stdout);
        _exit(3);
    })};
    for (const std::string &name : scenarios)
    {
        const auto start = std::chrono::steady_clock::now();
        const int before = r.failures;
        qual::run_scenario(name, r);
        std::printf("SCENARIO rank=%d %s %s in %.3f s\n", a.rank, name.c_str(), r.failures == before ? "PASS" : "FAIL",
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        qual::print_link(r);
        std::fflush(stdout);
        if (r.failures != before) break;
    }
    const bool expected_failure = !scenarios.empty() && (scenarios.back().rfind("loss", 0) == 0 || scenarios.back() == "abort");
    if (!expected_failure) r.check(!com->failed(), "communicator healthy at the end: " + com->abort_reason());
    watchdog.stop();
    const auto start = std::chrono::steady_clock::now();
    com.reset();
    std::printf("TEARDOWN rank=%d in %.3f s\n", a.rank, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    std::printf("CHECKS rank=%d cycle=%d checks=%d failures=%d\n", a.rank, cycle, r.checks, r.failures);
    return r.failures == 0 ? 0 : 1;
}

} // namespace

int main(int argc, char **argv)
{
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    Args a;
    if (argc >= 2) a.mode = argv[1];
    for (int i = 2; i < argc; ++i)
    {
        const std::string k = argv[i];
        if (k == "--allow-tcp")
        {
            a.allow_tcp = true;
            continue;
        }
        if (k == "--corrupt")
        {
            a.opt.corrupt = true;
            continue;
        }
        if (i + 1 >= argc) return 2;
        const std::string v = argv[++i];
        if (k == "--rank") a.rank = std::atoi(v.c_str());
        else if (k == "--host") a.host = v;
        else if (k == "--port") a.port = std::atoi(v.c_str());
        else if (k == "--scenarios") a.scenarios = v;
        else if (k == "--cycles") a.cycles = std::atoi(v.c_str());
        else if (k == "--expect-hop") a.expect_hop = std::atoi(v.c_str());
        else if (k == "--seconds") a.opt.seconds = std::atoi(v.c_str());
        else if (k == "--victim") a.opt.victim = std::atoi(v.c_str());
        else if (k == "--big") a.opt.big = std::strtoull(v.c_str(), nullptr, 10);
        else if (k == "--watchdog") a.watchdog = std::atoi(v.c_str());
        else return 2;
    }
    std::vector<std::string> scenarios;
    for (std::size_t from = 0; from < a.scenarios.size();)
    {
        const std::size_t comma = std::min(a.scenarios.find(',', from), a.scenarios.size());
        scenarios.push_back(a.scenarios.substr(from, comma - from));
        from = comma + 1;
    }
    const bool run = a.mode == "run";
    // Only rank 0, the Linux side in a qualification run, may be the victim: the link keeps receives posted, and a macOS process killed
    // with posted work can leave its device unrecoverable.
    bool usable = a.mode == "probe" || (run && (a.rank == 0 || a.rank == 1) && !a.host.empty() && a.port > 0 && !scenarios.empty());
    for (const std::string &s : scenarios) usable = usable && qual::known(s) && (s.rfind("loss", 0) != 0 || a.opt.victim == 0);
    if (!usable)
    {
        std::fprintf(stderr, "usage: see the header of native_qualify.cpp\n");
        return 2;
    }
    int rc = 1;
    try
    {
        NativeSetup setup = native_setup_from_environment();
        if (a.mode == "probe")
        {
            if (setup.mode == TransportMode::Tcp) setup.factory = default_native_factory();
            if (setup.factory) setup.factory = std::make_shared<ReportingFactory>(setup.factory);
            rc = probe(a, setup);
        }
        else
        {
            a.opt.native = setup.mode == TransportMode::Native;
            if (!a.opt.native && !a.allow_tcp)
            {
                std::fprintf(stderr, "set BOLTCCL_TRANSPORT=native\n");
                return 2;
            }
            if (setup.factory) setup.factory = std::make_shared<ReportingFactory>(setup.factory);
            rc = 0;
            for (int c = 0; c < a.cycles && rc == 0; ++c)
            {
                if (c > 0 && a.rank != 0) std::this_thread::sleep_for(std::chrono::seconds(1)); // let rank 0 listen again
                rc = run_once(a, setup, scenarios, c);
            }
            if (!hop_ok(a)) rc = 1;
        }
    }
    catch (const std::exception &e)
    {
        std::printf("CHECK FAIL exception: %s\n", e.what());
        rc = 1;
    }
    std::printf("RESULT %s\n", rc == 0 ? "PASS" : "FAIL");
    return rc;
}
