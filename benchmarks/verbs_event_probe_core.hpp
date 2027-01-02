#pragma once

// BCCL-6E: the completion-event calls of a Verbs provider, one call at a time, with the exact return value and errno of each and a bound on every call.
//
// The Events idle policy asked the macOS provider for events and its arm call failed on every pass, and the process did not end after its data was written. This probe isolates the
// steps of the adapter's own sequence (open, protection domain, completion channel, queue with that channel, queue pair to INIT, arm, event acknowledgement, teardown in the adapter's
// order) without a peer and without traffic, so nothing here depends on the link. Each stage writes a line before the call and a line after it; a stage that does not return within the
// bound writes the stage's name and ends the process (exit status 40), so a hang is a recorded result, and the lines already written say where it was.
//
// The calls are a table, so the logic is tested against a fake provider (tests/verbs/verbs_event_probe_test.cpp); verbs_event_probe.cpp binds the real library.

#include <infiniband/verbs.h>

#include <cerrno>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <functional>
#include <poll.h>
#include <string>
#include <sys/time.h>
#include <unistd.h>

namespace boltccl::probe
{

struct ProbeCalls
{
    ibv_device **(*get_device_list)(int *count);
    void (*free_device_list)(ibv_device **list);
    const char *(*get_device_name)(ibv_device *device);
    ibv_context *(*open_device)(ibv_device *device);
    int (*close_device)(ibv_context *context);
    int (*query_port)(ibv_context *context, std::uint8_t port, ibv_port_attr *attr);
    ibv_pd *(*alloc_pd)(ibv_context *context);
    int (*dealloc_pd)(ibv_pd *pd);
    ibv_comp_channel *(*create_comp_channel)(ibv_context *context);
    int (*destroy_comp_channel)(ibv_comp_channel *channel);
    ibv_cq *(*create_cq)(ibv_context *context, int entries, ibv_comp_channel *channel);
    int (*destroy_cq)(ibv_cq *cq);
    ibv_qp *(*create_qp)(ibv_pd *pd, ibv_qp_init_attr *attr);
    int (*destroy_qp)(ibv_qp *qp);
    int (*modify_qp)(ibv_qp *qp, ibv_qp_attr *attr, int mask);
    int (*req_notify_cq)(ibv_cq *cq, int solicited_only);
    int (*get_cq_event)(ibv_comp_channel *channel, ibv_cq **cq, void **cq_context);
    void (*ack_cq_events)(ibv_cq *cq, unsigned int count);
};

enum class Variant
{
    Control, // no completion channel at all: tells a context problem from a channel problem
    Channel, // the channel and a queue with it, the descriptor made non-blocking as the adapter does, no arm, adapter teardown
    Arm      // as Channel, and the arm called three times (before and after the descriptor is made non-blocking, and for solicited events only)
};

inline const char *variant_name(Variant v) { return v == Variant::Control ? "ctrl" : v == Variant::Channel ? "chan" : "arm"; }

// 0: every stage ran (a call may have returned an error: it is in the lines). 2: no device or the context could not be opened. 3: a creation stage failed (the teardown of what exists ran).
// 40: a stage did not return within its bound.
constexpr int kExitHang = 40;

struct ProbeConfig
{
    Variant variant = Variant::Arm;
    std::string device;       // empty: the only device
    unsigned stage_seconds = 20;
    int out_fd = 1;
};

namespace detail
{
inline char g_stage[96];
inline int g_out_fd = 1;
inline const char *g_variant = "";
inline volatile std::sig_atomic_t g_in_stage = 0;

inline std::uint64_t now_ns()
{
    timespec ts{};
    ::clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<std::uint64_t>(ts.tv_sec) * 1000000000ull + static_cast<std::uint64_t>(ts.tv_nsec);
}

inline void write_all(int fd, const char *text, std::size_t n)
{
    while (n > 0)
    {
        const ssize_t w = ::write(fd, text, n);
        if (w <= 0) return;
        text += w;
        n -= static_cast<std::size_t>(w);
    }
}

inline void line(const std::string &text)
{
    const std::string out = text + "\n";
    write_all(g_out_fd, out.data(), out.size());
}

inline std::string esc(const char *s)
{
    std::string r;
    for (; s != nullptr && *s != '\0'; ++s)
    {
        if (*s == '"' || *s == '\\') r += '\\';
        r += (static_cast<unsigned char>(*s) < 0x20) ? ' ' : *s;
    }
    return r;
}

// The alarm handler: only write(2) and _exit(2). g_stage is a fixed buffer written before the alarm is armed.
inline void on_alarm(int)
{
    static const char head[] = "{\"probe\":\"verbs_event\",\"event\":\"hang\",\"stage\":\"";
    write_all(g_out_fd, head, sizeof head - 1);
    write_all(g_out_fd, g_stage, std::strlen(g_stage));
    static const char tail[] = "\"}\n";
    write_all(g_out_fd, tail, sizeof tail - 1);
    ::_exit(kExitHang);
}

inline void arm_alarm(unsigned seconds)
{
    itimerval t{};
    t.it_value.tv_sec = static_cast<time_t>(seconds);
    ::setitimer(ITIMER_REAL, &t, nullptr);
}

struct Recorded
{
    int rc = 0;
    int err = 0;
};

// One stage: the line before, the call under the alarm, the line after with the return value and errno of the call (errno cleared before it).
template <class F>
inline Recorded stage(const ProbeConfig &cfg, const char *name, F &&call, const std::function<std::string()> &after = nullptr)
{
    std::snprintf(g_stage, sizeof g_stage, "%s", name);
    line(std::string("{\"probe\":\"verbs_event\",\"variant\":\"") + g_variant + "\",\"stage\":\"" + esc(name) + "\",\"phase\":\"begin\"}");
    arm_alarm(cfg.stage_seconds);
    errno = 0;
    const std::uint64_t t0 = now_ns();
    Recorded r;
    r.rc = call();
    r.err = errno;
    const std::uint64_t dt = now_ns() - t0;
    arm_alarm(0);
    char num[160];
    std::snprintf(num, sizeof num, "\"rc\":%d,\"errno\":%d,\"ns\":%llu", r.rc, r.err, static_cast<unsigned long long>(dt));
    line(std::string("{\"probe\":\"verbs_event\",\"variant\":\"") + g_variant + "\",\"stage\":\"" + esc(name) + "\",\"phase\":\"end\"," + num +
        (r.err != 0 ? std::string(",\"errstr\":\"") + esc(std::strerror(r.err)) + "\"" : std::string()) + (after ? after() : std::string()) + "}");
    return r;
}
} // namespace detail

inline std::string fd_state(int fd)
{
    char b[200];
    const int fl = ::fcntl(fd, F_GETFL, 0);
    pollfd p{fd, POLLIN, 0};
    errno = 0;
    const int n = ::poll(&p, 1, 0);
    std::snprintf(b, sizeof b, ",\"fd\":%d,\"fl_nonblock\":%d,\"poll_rc\":%d,\"poll_revents\":%d", fd, fl < 0 ? -1 : ((fl & O_NONBLOCK) != 0), n, n > 0 ? p.revents : 0);
    return b;
}

// Runs one variant. Returns the exit status described above. The summary line carries the arm results for a reader that wants one line.
inline int run_variant(const ProbeCalls &c, const ProbeConfig &cfg)
{
    using namespace detail;
    g_out_fd = cfg.out_fd;
    g_variant = variant_name(cfg.variant);
    struct sigaction sa{};
    sa.sa_handler = on_alarm;
    ::sigaction(SIGALRM, &sa, nullptr);
    const bool channel_wanted = cfg.variant != Variant::Control;
    int status = 0;
    int arm_calls = 0, arm_failures = 0, arm_first_rc = 0, arm_first_errno = 0;
    ibv_context *ctx = nullptr;
    ibv_pd *pd = nullptr;
    ibv_comp_channel *ch = nullptr;
    ibv_cq *cq = nullptr;
    ibv_qp *qp = nullptr;

    ibv_device **list = nullptr;
    int count = 0;
    stage(cfg, "get_device_list", [&] { list = c.get_device_list(&count); return list == nullptr ? -1 : 0; }, [&] { return ",\"devices\":" + std::to_string(count); });
    ibv_device *dev = nullptr;
    for (int i = 0; list != nullptr && i < count; ++i)
        if (cfg.device.empty() ? count == 1 : cfg.device == c.get_device_name(list[i])) dev = list[i];
    if (dev == nullptr)
    {
        line("{\"probe\":\"verbs_event\",\"event\":\"no_device\",\"devices\":" + std::to_string(count) + "}");
        if (list != nullptr) c.free_device_list(list);
        return 2;
    }
    stage(cfg, "open_device", [&] { ctx = c.open_device(dev); return ctx == nullptr ? -1 : 0; }, [&] { return std::string(",\"device\":\"") + esc(c.get_device_name(dev)) + "\""; });
    c.free_device_list(list);
    if (ctx == nullptr) return 2;
    {
        ibv_port_attr pa{};
        char b[96];
        const int rc = c.query_port(ctx, 1, &pa);
        std::snprintf(b, sizeof b, "\"port_state\":%d,\"query_port_rc\":%d", static_cast<int>(pa.state), rc);
        line(std::string("{\"probe\":\"verbs_event\",\"variant\":\"") + g_variant + "\",\"event\":\"port\"," + b + "}");
    }
    do
    {
        stage(cfg, "alloc_pd", [&] { pd = c.alloc_pd(ctx); return pd == nullptr ? -1 : 0; });
        if (pd == nullptr) { status = 3; break; }
        if (channel_wanted)
        {
            stage(cfg, "create_comp_channel", [&] { ch = c.create_comp_channel(ctx); return ch == nullptr ? -1 : 0; });
            if (ch == nullptr) { status = 3; break; }
            line(std::string("{\"probe\":\"verbs_event\",\"variant\":\"") + g_variant + "\",\"event\":\"channel_descriptor_at_creation\"" + fd_state(ch->fd) + "}");
            if (cfg.variant == Variant::Channel)
            {
                // the adapter makes the descriptor non-blocking before the queue exists
                stage(cfg, "fcntl_nonblock", [&] { return ::fcntl(ch->fd, F_SETFL, ::fcntl(ch->fd, F_GETFL, 0) | O_NONBLOCK); }, [&] { return fd_state(ch->fd); });
            }
        }
        stage(cfg, channel_wanted ? "create_cq_with_channel" : "create_cq", [&] { cq = c.create_cq(ctx, 64, ch); return cq == nullptr ? -1 : 0; });
        if (cq == nullptr) { status = 3; break; }
        ibv_qp_init_attr init{};
        init.send_cq = init.recv_cq = cq;
        init.qp_type = IBV_QPT_UC;
        init.cap.max_send_wr = 16;
        init.cap.max_recv_wr = 32;
        init.cap.max_send_sge = init.cap.max_recv_sge = 1;
        stage(cfg, "create_qp", [&] { qp = c.create_qp(pd, &init); return qp == nullptr ? -1 : 0; });
        if (qp == nullptr) { status = 3; break; }
        ibv_qp_attr attr{};
        attr.qp_state = IBV_QPS_INIT;
        attr.port_num = 1;
        if (stage(cfg, "modify_qp_init", [&] { return c.modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS); }).rc != 0) { status = 3; break; }
        if (cfg.variant == Variant::Arm)
        {
            auto arm = [&](const char *name, int solicited) {
                const Recorded r = stage(cfg, name, [&] { return c.req_notify_cq(cq, solicited); }, [&] { return fd_state(ch->fd); });
                ++arm_calls;
                if (r.rc != 0 || r.err != 0)
                {
                    if (arm_failures == 0) { arm_first_rc = r.rc; arm_first_errno = r.err; }
                    if (r.rc != 0) ++arm_failures;
                }
            };
            arm("req_notify_cq_1_blocking_descriptor", 0);
            arm("req_notify_cq_2_again", 0);
            stage(cfg, "fcntl_nonblock", [&] { return ::fcntl(ch->fd, F_SETFL, ::fcntl(ch->fd, F_GETFL, 0) | O_NONBLOCK); }, [&] { return fd_state(ch->fd); });
            arm("req_notify_cq_3_nonblocking_descriptor", 0);
            arm("req_notify_cq_4_solicited_only", 1);
        }
    } while (false);

    // Teardown in the adapter's order: the queue pair, every reported event taken and acknowledged without blocking (the descriptor says whether one is waiting), the queue, the channel,
    // the protection domain, the context.
    if (qp != nullptr) stage(cfg, "destroy_qp", [&] { return c.destroy_qp(qp); });
    if (ch != nullptr && cq != nullptr)
    {
        int taken = 0;
        for (int i = 0; i < 8; ++i)
        {
            pollfd p{ch->fd, POLLIN, 0};
            errno = 0;
            const int n = ::poll(&p, 1, 0);
            line(std::string("{\"probe\":\"verbs_event\",\"variant\":\"") + g_variant + "\",\"event\":\"drain_poll\",\"poll_rc\":" + std::to_string(n) + ",\"revents\":" + std::to_string(n > 0 ? p.revents : 0) + "}");
            if (n <= 0 || (p.revents & POLLIN) == 0) break;
            ibv_cq *ecq = nullptr;
            void *ectx = nullptr;
            const Recorded r = stage(cfg, "drain_get_cq_event", [&] { return c.get_cq_event(ch, &ecq, &ectx); });
            if (r.rc != 0) break;
            stage(cfg, "drain_ack_cq_events", [&] { c.ack_cq_events(ecq, 1); return 0; });
            ++taken;
        }
        line(std::string("{\"probe\":\"verbs_event\",\"variant\":\"") + g_variant + "\",\"event\":\"drain_done\",\"taken\":" + std::to_string(taken) + "}");
    }
    if (cq != nullptr) stage(cfg, "destroy_cq", [&] { return c.destroy_cq(cq); });
    if (ch != nullptr) stage(cfg, "destroy_comp_channel", [&] { return c.destroy_comp_channel(ch); });
    if (pd != nullptr) stage(cfg, "dealloc_pd", [&] { return c.dealloc_pd(pd); });
    if (ctx != nullptr) stage(cfg, "close_device", [&] { return c.close_device(ctx); });

    char b[200];
    std::snprintf(b, sizeof b, "\"status\":%d,\"arm_calls\":%d,\"arm_failures\":%d,\"arm_first_rc\":%d,\"arm_first_errno\":%d", status, arm_calls, arm_failures, arm_first_rc, arm_first_errno);
    line(std::string("{\"probe\":\"verbs_event\",\"variant\":\"") + g_variant + "\",\"event\":\"summary\"," + b + "}");
    return status;
}

} // namespace boltccl::probe
