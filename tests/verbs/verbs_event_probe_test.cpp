// BCCL-6E: the event probe against a fake provider (no device is opened): the order of its calls, the exact return value and errno of each, the drain of reported events, a bounded stage
// that never returns, and the release of everything after a creation failure.
#include "test_support.hpp"

#include "../../benchmarks/verbs_event_probe_core.hpp"

#include <sys/wait.h>
#include <vector>

using namespace verbs_test;
using namespace boltccl::probe;

namespace
{
struct Fake
{
    std::vector<std::string> calls;
    std::string fail_at;      // a creation call that returns null (errno set to fail_errno)
    int fail_errno = 0;
    int arm_rc = 0, arm_errno = 0;
    int get_rc = 0, get_errno = 0;
    std::string hang_at;      // the call that never returns
    int events = 0;           // bytes in the channel's descriptor
    int pipe_fd[2] = {-1, -1};
    int live = 0, acks = 0, gets = 0;
    ibv_device dev{};
    ibv_device *list[2] = {&dev, nullptr};
    ibv_context ctx{};
    ibv_pd pd{};
    ibv_comp_channel ch{};
    ibv_cq cq{};
    ibv_qp qp{};
    ibv_qp_attr last_attr{};
    int last_mask = 0;
} F;

void reset()
{
    for (const int fd : F.pipe_fd)
        if (fd >= 0) ::close(fd);
    F = Fake();
    INV(::pipe(F.pipe_fd) == 0);
    F.ch.fd = F.pipe_fd[0];
}

void maybe_hang(const char *name)
{
    if (F.hang_at == name)
        for (;;) ::pause();
}
bool fails(const char *name)
{
    if (F.fail_at != name) return false;
    errno = F.fail_errno;
    return true;
}

const ProbeCalls calls = {
    [](int *n) { F.calls.push_back("get_device_list"); *n = 1; return F.list; },
    [](ibv_device **) { F.calls.push_back("free_device_list"); },
    [](ibv_device *) { return "fake0"; },
    [](ibv_device *) -> ibv_context * { F.calls.push_back("open_device"); ++F.live; return &F.ctx; },
    [](ibv_context *) { F.calls.push_back("close_device"); --F.live; return 0; },
    [](ibv_context *, std::uint8_t, ibv_port_attr *a) { a->state = IBV_PORT_ACTIVE; return 0; },
    [](ibv_context *) -> ibv_pd * { F.calls.push_back("alloc_pd"); if (fails("alloc_pd")) return nullptr; ++F.live; errno = EEXIST; /* a success that leaves errno set, as libraries do */ return &F.pd; },
    [](ibv_pd *) { F.calls.push_back("dealloc_pd"); --F.live; return 0; },
    [](ibv_context *) -> ibv_comp_channel * { F.calls.push_back("create_comp_channel"); if (fails("create_comp_channel")) return nullptr; ++F.live; return &F.ch; },
    [](ibv_comp_channel *) { F.calls.push_back("destroy_comp_channel"); --F.live; return 0; },
    [](ibv_context *, int, ibv_comp_channel *c) -> ibv_cq * { F.calls.push_back(c != nullptr ? "create_cq_channel" : "create_cq"); if (fails("create_cq")) return nullptr; ++F.live; return &F.cq; },
    [](ibv_cq *) { F.calls.push_back("destroy_cq"); maybe_hang("destroy_cq"); --F.live; return 0; },
    [](ibv_pd *, ibv_qp_init_attr *) -> ibv_qp * { F.calls.push_back("create_qp"); if (fails("create_qp")) return nullptr; ++F.live; return &F.qp; },
    [](ibv_qp *) { F.calls.push_back("destroy_qp"); --F.live; return 0; },
    [](ibv_qp *, ibv_qp_attr *a, int mask) { F.calls.push_back("modify_qp"); F.last_attr = *a; F.last_mask = mask; return 0; },
    [](ibv_cq *, int solicited) {
        F.calls.push_back(solicited ? "req_notify_cq_solicited" : "req_notify_cq");
        if (F.arm_rc != 0) errno = F.arm_errno;
        return F.arm_rc;
    },
    [](ibv_comp_channel *, ibv_cq **cq, void **) {
        F.calls.push_back("get_cq_event");
        maybe_hang("get_cq_event");
        ++F.gets;
        if (F.get_rc != 0)
        {
            errno = F.get_errno;
            return F.get_rc;
        }
        char b;
        if (::read(F.pipe_fd[0], &b, 1) != 1) return -1;
        *cq = &F.cq;
        return 0;
    },
    [](ibv_cq *, unsigned n) { F.calls.push_back("ack_cq_events"); F.acks += static_cast<int>(n); },
};

// Runs a variant with its lines going to a temporary file; returns the status and the lines.
int run(Variant v, std::string &text, unsigned seconds = 5)
{
    char path[] = "/tmp/verbs_event_probe_testXXXXXX";
    const int fd = ::mkstemp(path);
    INV(fd >= 0);
    ProbeConfig cfg;
    cfg.variant = v;
    cfg.out_fd = fd;
    cfg.stage_seconds = seconds;
    const int st = run_variant(calls, cfg);
    ::lseek(fd, 0, SEEK_SET);
    char buf[4096];
    ssize_t n;
    text.clear();
    while ((n = ::read(fd, buf, sizeof buf)) > 0) text.append(buf, static_cast<std::size_t>(n));
    ::close(fd);
    ::unlink(path);
    return st;
}

std::string joined()
{
    std::string r;
    for (const auto &c : F.calls) r += c + " ";
    return r;
}
bool has(const std::string &text, const std::string &part) { return text.find(part) != std::string::npos; }

// The control never touches a channel; the others follow the adapter's order and its teardown order (queue pair, events, queue, channel, protection domain, context).
void test_sequences()
{
    std::string t;
    reset();
    INV(run(Variant::Control, t) == 0);
    INV(joined() == "get_device_list open_device free_device_list alloc_pd create_cq create_qp modify_qp destroy_qp destroy_cq dealloc_pd close_device ");
    INV(F.live == 0 && F.ch.fd == F.pipe_fd[0]);
    reset();
    INV(run(Variant::Channel, t) == 0);
    INV(joined() == "get_device_list open_device free_device_list alloc_pd create_comp_channel create_cq_channel create_qp modify_qp destroy_qp destroy_cq destroy_comp_channel dealloc_pd close_device ");
    INV((::fcntl(F.pipe_fd[0], F.pipe_fd[0] >= 0 ? F_GETFL : F_GETFL, 0) & O_NONBLOCK) != 0); // made non-blocking before the queue exists
    INV(F.live == 0);
    INV(F.last_mask == (IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) && F.last_attr.qp_state == IBV_QPS_INIT && F.last_attr.port_num == 1);
    reset();
    INV(run(Variant::Arm, t) == 0);
    INV(joined() == "get_device_list open_device free_device_list alloc_pd create_comp_channel create_cq_channel create_qp modify_qp req_notify_cq req_notify_cq req_notify_cq req_notify_cq_solicited "
                    "destroy_qp destroy_cq destroy_comp_channel dealloc_pd close_device ");
    INV(has(t, "\"arm_calls\":4,\"arm_failures\":0,\"arm_first_rc\":0,\"arm_first_errno\":0"));
    // the third arm is the one made after the descriptor is non-blocking, the first two before
    INV(has(t, "\"stage\":\"req_notify_cq_1_blocking_descriptor\",\"phase\":\"end\",\"rc\":0,\"errno\":0") && has(t, "req_notify_cq_3_nonblocking_descriptor"));
    INV(F.live == 0);
    // errno is cleared before every call: the stale value left by alloc_pd is not the next call's
    INV(has(t, "\"stage\":\"create_comp_channel\",\"phase\":\"end\",\"rc\":0,\"errno\":0,"));
}

// The return value and errno are recorded apart, whichever convention the provider follows.
void test_arm_codes()
{
    const struct { int rc, err; } cases[] = {{38, 0}, {-1, 95}, {-1, 0}, {22, 12}};
    for (const auto &c : cases)
    {
        std::string t;
        reset();
        F.arm_rc = c.rc;
        F.arm_errno = c.err;
        INV(run(Variant::Arm, t) == 0); // an arm that fails is a result, not a failure of the probe
        char want[160];
        std::snprintf(want, sizeof want, "\"stage\":\"req_notify_cq_1_blocking_descriptor\",\"phase\":\"end\",\"rc\":%d,\"errno\":%d", c.rc, c.err);
        INV(has(t, want));
        std::snprintf(want, sizeof want, "\"arm_calls\":4,\"arm_failures\":4,\"arm_first_rc\":%d,\"arm_first_errno\":%d", c.rc, c.err);
        INV(has(t, want));
        if (const char *dump = std::getenv("VERBS_EVENT_PROBE_DUMP"); dump != nullptr && c.rc == -1 && c.err == 95) // fixtures for the lab's report tests: the real lines of the real code
            if (FILE *f = std::fopen(dump, "w")) { std::fputs(t.c_str(), f); std::fclose(f); }
        INV(has(t, "destroy_comp_channel") && F.live == 0); // the teardown ran after the failures
    }
}

// Events reported on the channel are taken and acknowledged one for one before the queue is destroyed, without blocking; a get that fails ends the drain and is recorded.
void test_drain()
{
    std::string t;
    reset();
    F.events = 3;
    INV(::write(F.pipe_fd[1], "eee", 3) == 3);
    INV(run(Variant::Arm, t) == 0);
    INV(F.gets == 3 && F.acks == 3 && has(t, "\"event\":\"drain_done\",\"taken\":3"));
    INV(joined().find("destroy_qp destroy_cq") == std::string::npos && joined().find("get_cq_event") < joined().find("destroy_cq")); // events first, then the queue
    reset();
    INV(::write(F.pipe_fd[1], "e", 1) == 1);
    F.get_rc = -1;
    F.get_errno = EAGAIN;
    INV(run(Variant::Channel, t) == 0);
    INV(F.gets == 1 && F.acks == 0 && has(t, "\"stage\":\"drain_get_cq_event\",\"phase\":\"end\",\"rc\":-1,\"errno\":11") && has(t, "\"taken\":0"));
    reset();
    INV(run(Variant::Channel, t) == 0);
    INV(F.gets == 0 && has(t, "\"event\":\"drain_poll\",\"poll_rc\":0")); // an empty channel is never asked
}

// A creation that fails ends the creation part; what exists is released in the teardown order, and the status says so.
void test_creation_failures()
{
    for (const char *step : {"alloc_pd", "create_comp_channel", "create_cq", "create_qp"})
    {
        std::string t;
        reset();
        F.fail_at = step;
        F.fail_errno = ENOMEM;
        INV(run(Variant::Arm, t) == 3);
        INV(F.live == 0);
        INV(joined().find("req_notify_cq") == std::string::npos);
        INV(has(t, std::string("\"stage\":\"") + (std::string(step) == "create_cq" ? "create_cq_with_channel" : step) + "\",\"phase\":\"end\",\"rc\":-1,\"errno\":12,") && has(t, "\"errstr\":"));
    }
}

// A stage that does not return ends the process with status 40 and its name in the last line; the lines before it are on file. Run in a child: the handler ends the process.
void test_hang()
{
    for (const char *where : {"destroy_cq", "get_cq_event"})
    {
        reset();
        F.hang_at = where;
        INV(::write(F.pipe_fd[1], "e", 1) == 1);
        char path[] = "/tmp/verbs_event_probe_hangXXXXXX";
        const int fd = ::mkstemp(path);
        INV(fd >= 0);
        const pid_t pid = ::fork();
        if (pid == 0)
        {
            ProbeConfig cfg;
            cfg.variant = Variant::Arm;
            cfg.out_fd = fd;
            cfg.stage_seconds = 1;
            (void)run_variant(calls, cfg);
            ::_exit(0); // not reached when the bound works
        }
        int st = 0;
        INV(::waitpid(pid, &st, 0) == pid);
        INV(WIFEXITED(st) && WEXITSTATUS(st) == kExitHang);
        ::lseek(fd, 0, SEEK_SET);
        char buf[8192];
        const ssize_t n = ::read(fd, buf, sizeof buf - 1);
        INV(n > 0);
        const std::string t(buf, n > 0 ? static_cast<std::size_t>(n) : 0);
        const std::string stage = std::string(where) == "get_cq_event" ? "drain_get_cq_event" : where;
        INV(has(t, "\"event\":\"hang\",\"stage\":\"" + stage + "\"}"));
        INV(has(t, "\"stage\":\"destroy_qp\",\"phase\":\"end\"")); // what ran before is there
        INV(!has(t, "\"event\":\"summary\""));
        ::close(fd);
        ::unlink(path);
    }
}

// No device, or two without a name: the probe stops before it creates anything.
void test_no_device()
{
    reset();
    ProbeCalls none = calls;
    none.get_device_list = [](int *n) -> ibv_device ** { F.calls.push_back("get_device_list"); *n = 0; return F.list; };
    char path[] = "/tmp/verbs_event_probe_nodevXXXXXX";
    const int fd = ::mkstemp(path);
    ProbeConfig cfg;
    cfg.out_fd = fd;
    INV(run_variant(none, cfg) == 2 && F.live == 0 && joined() == "get_device_list free_device_list ");
    ::close(fd);
    ::unlink(path);
}
} // namespace

int main(int argc, char **argv)
{
    static const Test kTests[] = {
        {"sequences", test_sequences}, {"arm_codes", test_arm_codes}, {"drain", test_drain},
        {"creation_failures", test_creation_failures}, {"hang", test_hang}, {"no_device", test_no_device},
    };
    return run_tests(kTests, sizeof(kTests) / sizeof(kTests[0]), argc, argv);
}
