#pragma once

// Shared helpers for the VerbsLink tests. Failures are tagged by kind so the mutation sweep can classify what killed a mutant:
//   FAIL[INV]   a direct invariant or functional assertion (wrong value, wrong state, wrong error)
//   FAIL[LIVE]  a bounded-liveness check: something did not complete within its tick bound
// A process killed by the sweep's wall-clock limit is an infrastructure timeout; a crash or sanitizer report is a crash.

#include "../../src/transport/verbs/link.hpp"

#include <boltccl/error.hpp>
#include "mock_fabric.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <iterator>
#include <unistd.h>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace verbs_test
{
inline int g_failures = 0;
inline std::string g_current;
} // namespace verbs_test

#define VT_FAIL(kind, expr)                                                                                       \
    do                                                                                                            \
    {                                                                                                             \
        if (verbs_test::g_failures < 200)                                                                          \
            std::fprintf(stderr, "FAIL[%s] [%s] %s:%d: %s\n", kind, verbs_test::g_current.c_str(), __FILE__, __LINE__, expr); \
        ++verbs_test::g_failures;                                                                                 \
    } while (0)
#define INV(cond)                       \
    do                                  \
    {                                   \
        if (!(cond)) VT_FAIL("INV", #cond); \
    } while (0)
#define LIVE(cond)                       \
    do                                   \
    {                                    \
        if (!(cond)) VT_FAIL("LIVE", #cond); \
    } while (0)

namespace verbs_test
{
using namespace boltccl::detail::verbs;

inline std::vector<std::uint8_t> pattern(std::size_t n, unsigned seed)
{
    std::vector<std::uint8_t> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = static_cast<std::uint8_t>((i * 131 + seed * 7919 + (i >> 8) * 17) & 0xff);
    return v;
}

inline bool all_terminal(const std::vector<StreamOpPtr> &ops)
{
    for (const auto &o : ops)
        if (!o || !o->terminal()) return false;
    return true;
}
inline bool all_done(const std::vector<StreamOpPtr> &ops)
{
    for (const auto &o : ops)
        if (!o || o->status() != OpStatus::Done) return false;
    return true;
}

// Stderr of the code under test, captured in a file (the adapter prints its warnings with fprintf(stderr)).
inline std::string stderr_capture_path() { return "/tmp/boltccl_test_stderr_" + std::to_string(::getpid()); }

struct StderrCapture
{
    std::string path = stderr_capture_path();
    int saved = -1;
    StderrCapture()
    {
        std::fflush(stderr);
        saved = ::dup(2);
        const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        ::dup2(fd, 2);
        ::close(fd);
    }
    std::string finish()
    {
        std::fflush(stderr);
        ::dup2(saved, 2);
        ::close(saved);
        std::ifstream in(path);
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        ::unlink(path.c_str());
        return text;
    }
};

inline LinkConfig default_cfg()
{
    LinkConfig c; // 28 data + 4 control receive slots, timers in ticks (1 tick = 1 ms)
    return c;
}

struct Rig
{
    TestFabric fab;
    TestQp *qa = nullptr, *qb = nullptr;
    LinkConfig ca, cb;
    std::unique_ptr<VerbsLink> a, b;
    // Leak hygiene: end every rig with an orderly close, so that only the tests that deliberately leave a slot device-owned (quarantine
    // tests) keep their pools alive. Never throws; bounded.
    ~Rig()
    {
        if (!a || !b) return;
        a->close(fab.now());
        b->close(fab.now());
        for (int i = 0; i < 20000 && !(a->closed() && b->closed()); ++i) tick();
        for (int i = 0; i < 200; ++i) tick(); // let flush completions of the final error transition surface
    }
    bool freeze_a = false, freeze_b = false;
    bool audit_each_tick = true;
    bool expect_clean_fabric = true; // no drops, no length errors on the fabric

    explicit Rig(LinkConfig c = default_cfg(), QueuePairCaps caps = QueuePairCaps(), std::uint64_t latency = 1, bool build_a = true,
                 bool build_b = true)
        : fab(latency), ca(c), cb(c)
    {
        init(caps, build_a, build_b);
    }
    Rig(LinkConfig x, LinkConfig y, QueuePairCaps caps = QueuePairCaps()) : fab(1), ca(x), cb(y) { init(caps, true, true); }

    void init(QueuePairCaps caps, bool build_a, bool build_b)
    {
        auto p = fab.make_pair(caps);
        qa = p.first;
        qb = p.second;
        NegotiatedLink na, nb;
        std::string why;
        INV(negotiate_link(local_link_params(ca), local_link_params(cb), na, why));
        INV(negotiate_link(local_link_params(cb), local_link_params(ca), nb, why));
        // Both receive queues are fully posted (constructors) before anything is sent: the bootstrap barrier of the real transport.
        if (build_a) a.reset(new VerbsLink(*qa, fab, ca, na));
        if (build_b) b.reset(new VerbsLink(*qb, fab, cb, nb));
    }

    // Conservation across the pair. Chain for A->B data class: peer_returned(A) <= advertised(B) <= processed(B) <= sent(A), and
    // sent(A) - peer_returned(A) <= limit. Same chain for the control class, with at most kMaxUnacked pure + 2 final outstanding.
    void audit()
    {
        if (!a || !b) return;
        const CreditLedger la = a->ledger(), lb = b->ledger();
        auto chain = [&](const CreditLedger &tx, const CreditLedger &rx) {
            INV(static_cast<std::int32_t>(rx.advertised - tx.peer_returned) >= 0);
            INV(static_cast<std::int32_t>(rx.processed - rx.advertised) >= 0);
            INV(static_cast<std::int32_t>(tx.sent - rx.processed) >= 0);
            INV(tx.unreturned() <= tx.limit);
            INV(static_cast<std::int32_t>(rx.ctl_advertised - tx.ctl_peer_acked) >= 0);
            INV(static_cast<std::int32_t>(rx.ctl_processed - rx.ctl_advertised) >= 0);
            INV(static_cast<std::int32_t>(tx.ctl_sent - rx.ctl_processed) >= 0);
            INV(tx.ctl_unacked() <= 4);
        };
        chain(la, lb);
        chain(lb, la);
        INV(a->stats().posted_recv_slots == ca.recv_data_slots + ca.recv_ctl_slots || a->failed() || a->closed());
        INV(b->stats().posted_recv_slots == cb.recv_data_slots + cb.recv_ctl_slots || b->failed() || b->closed());
        if (expect_clean_fabric)
        {
            const FabricStats fs = fab.stats();
            INV(fs.dropped_no_recv == 0 && fs.len_errors == 0);
        }
    }

    void tick()
    {
        fab.step();
        if (a && !freeze_a) a->progress(fab.now());
        if (b && !freeze_b) b->progress(fab.now());
        if (audit_each_tick) audit();
    }
    bool run(const std::function<bool()> &done, int max_ticks = 30000)
    {
        for (int i = 0; i < max_ticks; ++i)
        {
            if (done()) return true;
            tick();
        }
        return done();
    }
    void run_ticks(int n)
    {
        for (int i = 0; i < n; ++i) tick();
    }
};

struct Test
{
    const char *name;
    void (*fn)();
};

inline int run_tests(const Test *tests, std::size_t n, int argc, char **argv)
{
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    for (std::size_t i = 0; i < n; ++i)
    {
        if (argc > 1 && std::strcmp(argv[1], tests[i].name) != 0) continue;
        g_current = tests[i].name;
        const int before = g_failures;
        tests[i].fn();
        std::printf("%-48s %s\n", tests[i].name, g_failures == before ? "ok" : "FAILED");
    }
    std::printf("%s (%d failed checks)\n", g_failures == 0 ? "PASS" : "FAIL", g_failures);
    return g_failures == 0 ? 0 : 1;
}

} // namespace verbs_test
