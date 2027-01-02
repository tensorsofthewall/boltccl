// Hardware qualification program for device-memory communication over the native Verbs transport. It arms and configures nothing.
//
//   device_qualify --rank R --host H --port P --memory cuda|metal|host --peer-memory cuda|metal|host --scenarios p2p,duplex,allreduce,gather_bcast
//
// H is rank 0's address (rank 0 listens on P and P+1). Device, GID index and transport come from BOLTCCL_VERBS_DEVICE, BOLTCCL_VERBS_GID_INDEX
// and BOLTCCL_TRANSPORT, which must be "native" (--allow-tcp rehearses without a device). Last line: RESULT PASS or RESULT FAIL.

#include "device_scenarios.hpp"

#include "../verbs/qual_scenarios.hpp"

#include "../../src/transport/verbs/native_config.hpp"

#ifdef DEVQ_CUDA
#include <boltccl/cuda_support.hpp>
#endif

#include <atomic>
#include <cstdlib>
#include <sys/resource.h>
#include <thread>
#include <unistd.h>

using namespace boltccl::detail::verbs;
using boltccl::DataType;

int main(int argc, char **argv)
{
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    devq::Options opt;
    std::string host, peer_memory, scenarios = "p2p,duplex,allreduce,gather_bcast";
    int rank = -1, port = 0, watchdog = 240;
    bool allow_tcp = false;
    opt.memory.clear();
    for (int i = 1; i < argc; ++i)
    {
        const std::string k = argv[i];
        if (k == "--allow-tcp")
        {
            allow_tcp = true;
            continue;
        }
        if (i + 1 >= argc) return 2;
        const std::string v = argv[++i];
        if (k == "--rank") rank = std::atoi(v.c_str());
        else if (k == "--host") host = v;
        else if (k == "--port") port = std::atoi(v.c_str());
        else if (k == "--memory") opt.memory = v;
        else if (k == "--peer-memory") peer_memory = v;
        else if (k == "--scenarios") scenarios = v;
        else if (k == "--big") opt.big = std::strtoull(v.c_str(), nullptr, 10);
        else if (k == "--delay-ms") opt.delay_ms = static_cast<unsigned>(std::atoi(v.c_str()));
        else if (k == "--watchdog") watchdog = std::atoi(v.c_str());
        else return 2;
    }
    std::vector<std::string> names;
    for (std::size_t from = 0; from < scenarios.size();)
    {
        const std::size_t comma = std::min(scenarios.find(',', from), scenarios.size());
        names.push_back(scenarios.substr(from, comma - from));
        from = comma + 1;
    }
    bool usable = (rank == 0 || rank == 1) && !host.empty() && port > 0 && !opt.memory.empty() && !peer_memory.empty() && !names.empty();
    for (const auto &n : names) usable = usable && devq::known(n);
    if (!usable)
    {
        std::fprintf(stderr, "usage: see the header of device_qualify.cpp\n");
        return 2;
    }
    // Both ranks must reduce the same list: a Metal buffer only reduces the types its capability table names.
    const bool metal = opt.memory == "metal" || peer_memory == "metal";
    opt.reduce_types = {DataType::Float32, DataType::Int32};
    if (!metal) opt.reduce_types.push_back(DataType::Float16);
    if (!metal && opt.memory == "cuda" && peer_memory == "cuda") opt.reduce_types.push_back(DataType::BFloat16);

    int rc = 1;
    try
    {
#ifdef DEVQ_CUDA
        boltccl::register_cuda_support();
#endif
        NativeSetup setup = native_setup_from_environment();
        const bool native = setup.mode == TransportMode::Native;
        if (!native && !allow_tcp)
        {
            std::fprintf(stderr, "set BOLTCCL_TRANSPORT=native\n");
            return 2;
        }
        boltccl::CommunicatorOptions o;
        o.rank = static_cast<std::size_t>(rank);
        o.bootstrap_timeout = std::chrono::milliseconds(60000);
        const auto p = static_cast<std::uint16_t>(port);
        o.rank_directory.entries = {{0, {host, p}, {host, static_cast<std::uint16_t>(p + 1)}},
            {1, {host, static_cast<std::uint16_t>(p + 2)}, {host, static_cast<std::uint16_t>(p + 3)}}};
        g_native_setup_override = &setup;
        std::unique_ptr<boltccl::Communicator> com = boltccl::Communicator::create(o);
        g_native_setup_override = nullptr;

        const bool linked = boltccl::detail::debug_native_link(*com, rank == 0 ? 1 : 0) != nullptr;
        std::printf("SELECTED rank=%d transport=%s memory=%s peer-memory=%s\n", rank, linked ? "native" : "tcp", opt.memory.c_str(), peer_memory.c_str());
        devq::Run r{*com, rank, opt};
        r.check(linked == native, "transport selection");
        qual::Options qopt;
        qopt.native = native;
        qual::Run link{*com, rank, qopt};
        qual::print_link(link);

        std::atomic<bool> finished{false};
        std::thread dog([&] {
            if (qual::within(watchdog, [&] { return finished.load(); })) return;
            std::printf("CHECK FAIL watchdog after %d s: aborting the communicator\n", watchdog);
            com->abort("qualification watchdog"); // flushes the queue pair; a plain kill with work posted is what this avoids
            if (qual::within(30, [&] { return finished.load(); })) return;
            std::printf("RESULT FAIL watchdog: still blocked 30 s after the abort\n");
            std::fflush(stdout);
            _exit(3);
        });
        struct Join
        {
            std::atomic<bool> &finished;
            std::thread &t;
            ~Join()
            {
                finished = true;
                t.join();
            }
        };
        {
            Join join{finished, dog};
            for (const auto &name : names)
            {
                const auto start = std::chrono::steady_clock::now();
                const int before = r.failures;
                devq::run_scenario(name, r);
                std::printf("SCENARIO rank=%d %s %s in %.3f s\n", rank, name.c_str(), r.failures == before ? "PASS" : "FAIL",
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
                qual::print_link(link);
                if (r.failures != before) break;
            }
            r.check(!com->failed(), "communicator healthy at the end: " + com->abort_reason());
        }
#ifdef DEVQ_CUDA
        boltccl::CudaStagingStats s;
        if (boltccl::cuda_staging_stats(*com, s))
            std::printf("MEMORY rank=%d cuda pinned_peak=%llu pinned_allocs=%llu device_scratch=%llu\n", rank, static_cast<unsigned long long>(s.pinned_peak_capacity),
                static_cast<unsigned long long>(s.pinned_alloc_count), static_cast<unsigned long long>(s.device_scratch_capacity));
#endif
        rusage usage{};
        getrusage(RUSAGE_SELF, &usage);
        std::printf("MEMORY rank=%d max_rss_raw=%ld\n", rank, static_cast<long>(usage.ru_maxrss)); // KiB on Linux, bytes on macOS
        const auto start = std::chrono::steady_clock::now();
        com.reset();
        std::printf("TEARDOWN rank=%d in %.3f s\n", rank, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        std::printf("CHECKS rank=%d checks=%d failures=%d\n", rank, r.checks, r.failures + link.failures);
        rc = r.failures + link.failures == 0 ? 0 : 1;
    }
    catch (const std::exception &e)
    {
        std::printf("CHECK FAIL exception: %s\n", e.what());
    }
    std::printf("RESULT %s\n", rc == 0 ? "PASS" : "FAIL");
    return rc;
}
