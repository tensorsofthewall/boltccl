// The libibverbs / macOS RDMA adapter against a fake call table: object lifetime, partial initialisation, the exact connection
// attributes, completion mapping and retention. It includes the Verbs headers but calls no Verbs function and opens no device.
#include "test_support.hpp"

#include "../../src/transport/verbs/native/verbs_adapter.hpp"
#include "../../src/transport/verbs/quarantine.hpp"

#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <fcntl.h>
#include <unistd.h>

using namespace verbs_test;

#if defined(__SANITIZE_ADDRESS__)
#include <sanitizer/lsan_interface.h>
#define LSAN_DISABLE() __lsan_disable()
#define LSAN_ENABLE() __lsan_enable()
#else
#define LSAN_DISABLE() ((void)0)
#define LSAN_ENABLE() ((void)0)
#endif

namespace
{

struct Fake
{
    int devices = 1;
    const char *names[2] = {"tbrdma0", "other0"};
    std::string fail_at;      // name of the call that fails
    int live = 0;             // objects created and not destroyed
    int lists = 0;            // device lists not freed
    std::string destroyed;    // destruction order
    std::string log;          // queue-pair calls in order: "init rtr rts err destroy" (lifecycle tests)
    int mr_fail_from = -1;    // registrations numbered from this one (1-based) fail (-1: only the "mr" failure point applies)
    ibv_port_state port_state = IBV_PORT_ACTIVE;
    ibv_qp_attr attr[4] = {};
    int mask[4] = {};
    int modifies = 0;
    std::uint32_t req_send = 0, req_recv = 0, grant_send = 0, grant_recv = 0; // the queue depths asked for; what the fake provider grants instead (0: as asked)
    int req_cqe = 0, grant_cqe = 0;
    ibv_send_wr send{};
    ibv_sge sge{};
    int send_opened_index = -1;
    std::vector<ibv_wc> completions;
    int poll_error = 0;
    // completion events
    ibv_comp_channel channel{};
    int channel_pipe[2] = {-1, -1};
    int arm_rc = 0, arm_errno = 0; // what the fake provider's arm returns, and the errno it leaves (0: the plain behaviour of the fake)
    int events_pending = 0, acks = 0, arms = 0, events_at_cq_destroy = -1, empty_get_calls = 0;
    void add_events(int n) // an event is a byte in the channel's descriptor, as it is a readable descriptor in a Verbs library
    {
        for (int i = 0; i < n; ++i)
            if (::write(channel_pipe[1], "e", 1) == 1) ++events_pending;
    }

    ibv_device device[2] = {};
    ibv_context context{};
    ibv_pd pd{};
    ibv_cq cq{};
    ibv_qp qp{};
    ibv_mr mr[4] = {};
    int mrs = 0;
    ibv_device *list[3] = {};

    bool fails(const char *call) const { return fail_at == call; }
} fake;

const VerbsCalls calls = {
    [](int *count) -> ibv_device ** {
        if (fake.fails("list")) return nullptr;
        for (int i = 0; i < 2; ++i) fake.list[i] = i < fake.devices ? &fake.device[i] : nullptr;
        *count = fake.devices;
        ++fake.lists;
        return fake.list;
    },
    [](ibv_device **) { --fake.lists; },
    [](ibv_device *d) -> const char * { return fake.names[d - fake.device]; },
    [](ibv_device *d) -> ibv_context * {
        if (fake.fails("open")) return nullptr;
        fake.send_opened_index = static_cast<int>(d - fake.device);
        ++fake.live;
        return &fake.context;
    },
    [](ibv_context *) {
        --fake.live;
        fake.destroyed += "ctx ";
        return 0;
    },
    [](ibv_context *, std::uint8_t, ibv_port_attr *a) {
        a->state = fake.port_state;
        a->lid = 1;
        a->max_msg_sz = 1u << 20;
        return fake.fails("port") ? EIO : 0;
    },
    [](ibv_context *, std::uint8_t, int index, ibv_gid *gid) {
        for (int i = 0; i < 16; ++i) gid->raw[i] = static_cast<std::uint8_t>(index * 16 + i);
        return fake.fails("gid") ? -1 : 0;
    },
    [](ibv_context *) -> ibv_pd * {
        if (fake.fails("pd")) return nullptr;
        ++fake.live;
        return &fake.pd;
    },
    [](ibv_pd *) {
        --fake.live;
        fake.destroyed += "pd ";
        return 0;
    },
    [](ibv_pd *, void *, std::size_t) -> ibv_mr * {
        if (fake.fails("mr") || (fake.mr_fail_from > 0 && fake.mrs + 1 >= fake.mr_fail_from)) return nullptr;
        ++fake.live;
        ibv_mr &m = fake.mr[fake.mrs++ % 4];
        m.lkey = 100 + static_cast<std::uint32_t>(fake.mrs);
        return &m;
    },
    [](ibv_mr *) {
        if (fake.fails("dereg_mr")) return EBUSY; // the registration stays active
        --fake.live;
        fake.destroyed += "mr ";
        return 0;
    },
    [](ibv_context *, int entries) -> ibv_cq * {
        if (fake.fails("cq")) return nullptr;
        ++fake.live;
        fake.req_cqe = entries;
        fake.cq.cqe = fake.grant_cqe != 0 ? fake.grant_cqe : entries;
        return &fake.cq;
    },
    [](ibv_cq *) {
        --fake.live;
        fake.destroyed += "cq ";
        fake.events_at_cq_destroy = fake.events_pending; // every event reported must have been acknowledged by now
        return 0;
    },
    [](ibv_pd *, ibv_qp_init_attr *init) -> ibv_qp * {
        if (fake.fails("qp"))
        {
            errno = EIO; // what the Linux driver returns for a path it quarantined after a torn message (BCCL-7R): the reason must carry it
            return nullptr;
        }
        INV(init->qp_type == IBV_QPT_UC && init->cap.max_send_sge == 1 && init->cap.max_recv_sge == 1 && init->cap.max_inline_data == 0);
        INV(init->send_cq == init->recv_cq && init->sq_sig_all == 0);
        fake.req_send = init->cap.max_send_wr;
        fake.req_recv = init->cap.max_recv_wr;
        if (fake.grant_send != 0) init->cap.max_send_wr = fake.grant_send;
        if (fake.grant_recv != 0) init->cap.max_recv_wr = fake.grant_recv;
        ++fake.live;
        fake.qp.qp_num = 0x1200;
        return &fake.qp;
    },
    [](ibv_qp *) {
        fake.log += "destroy ";
        if (fake.fails("destroy_qp")) return EBUSY;
        --fake.live;
        fake.destroyed += "qp ";
        return 0;
    },
    [](ibv_qp *, ibv_qp_attr *attr, int mask) {
        const int n = fake.modifies++;
        if (n < 4)
        {
            fake.attr[n] = *attr;
            fake.mask[n] = mask;
        }
        fake.log += attr->qp_state == IBV_QPS_INIT ? "init " : attr->qp_state == IBV_QPS_RTR ? "rtr " : attr->qp_state == IBV_QPS_RTS ? "rts " : attr->qp_state == IBV_QPS_ERR ? "err " : "other ";
        if (fake.fails("err") && attr->qp_state == IBV_QPS_ERR) return EIO;
        if (fake.fails("err_neg") && attr->qp_state == IBV_QPS_ERR) { errno = EBUSY; return -1; } // a provider that returns -1 and sets errno
        if (fake.fails("init") && attr->qp_state == IBV_QPS_INIT) return EIO; // the quarantine refusal of the Linux driver
        if (fake.fails("rtr") && attr->qp_state == IBV_QPS_RTR) return EINVAL;
        if (fake.fails("rts") && attr->qp_state == IBV_QPS_RTS) return EINVAL;
        return 0;
    },
    [](ibv_qp *, ibv_send_wr *wr, ibv_send_wr **) {
        fake.send = *wr;
        fake.sge = *wr->sg_list;
        return 0;
    },
    [](ibv_qp *, ibv_recv_wr *wr, ibv_recv_wr **) {
        if (fake.fails("post_recv")) return EIO;
        fake.sge = *wr->sg_list;
        return 0;
    },
    [](ibv_cq *, int count, ibv_wc *wc) {
        if (fake.poll_error != 0) return -fake.poll_error;
        int n = 0;
        while (n < count && !fake.completions.empty())
        {
            wc[n++] = fake.completions.front();
            fake.completions.erase(fake.completions.begin());
        }
        return n;
    },
    [](ibv_context *) -> ibv_comp_channel * {
        if (fake.fails("channel") || ::pipe(fake.channel_pipe) != 0) return nullptr;
        fake.channel.fd = fake.channel_pipe[0];
        ++fake.live;
        return &fake.channel;
    },
    [](ibv_comp_channel *) {
        --fake.live;
        fake.destroyed += "chan ";
        ::close(fake.channel_pipe[0]);
        ::close(fake.channel_pipe[1]);
        return 0;
    },
    [](ibv_context *, int entries, ibv_comp_channel *ch) -> ibv_cq * {
        if (fake.fails("cq")) return nullptr;
        INV(ch == &fake.channel);
        ++fake.live;
        fake.cq.cqe = fake.grant_cqe != 0 ? fake.grant_cqe : entries;
        return &fake.cq;
    },
    [](ibv_cq *, int) {
        ++fake.arms;
        if (fake.arm_rc != 0)
        {
            errno = fake.arm_errno;
            return fake.arm_rc;
        }
        return fake.fails("arm") ? EIO : 0;
    },
    [](ibv_comp_channel *, ibv_cq **cq, void **) {
        char b;
        if (fake.events_pending == 0 || ::read(fake.channel_pipe[0], &b, 1) != 1)
        {
            ++fake.empty_get_calls; // a library may block here: the adapter must not ask
            errno = EAGAIN;
            return -1;
        }
        --fake.events_pending;
        *cq = &fake.cq;
        return 0;
    },
    [](ibv_cq *, unsigned int n) { fake.acks += static_cast<int>(n); },
};

void reset() { fake = Fake{}; }

std::unique_ptr<NativeEndpoint> open_events(const VerbsCalls &table, std::string &error) { return make_verbs_factory(table)->open({"", -1}, {16, 32, true}, error); }

std::unique_ptr<NativeEndpoint> open(std::string &error, const std::string &name = "", int gid_index = -1)
{
    return make_verbs_factory(calls)->open({name, gid_index}, {16, 32}, error);
}

void test_partial_initialisation()
{
    for (const char *step : {"list", "open", "port", "gid", "pd", "cq", "qp", "init"})
    {
        reset();
        fake.fail_at = step;
        std::string error;
        auto e = open(error);
        INV(!e && !error.empty());
        INV(fake.live == 0 && fake.lists == 0);
    }
    reset();
    fake.port_state = IBV_PORT_DOWN;
    std::string error;
    INV(!open(error) && error.find("not active") != std::string::npos && fake.live == 0);
}

// BCCL-7R: the Linux driver quarantines a path after a message was abandoned part-way and then refuses a new queue pair, and the RESET to INIT of an old one, with EIO. The endpoint is not
// opened, nothing is leaked, and the reason names the call and the error, so that neither rank starts a connection on a path the driver refuses (the mode semantics on an endpoint that
// cannot be opened are pinned in native_transport_test: native fails explicitly, auto at 4096 may use TCP, auto above 4096 fails explicitly).
void test_driver_refusal_is_reported()
{
    for (const char *step : {"qp", "init"})
    {
        reset();
        fake.fail_at = step;
        std::string error;
        auto e = open(error);
        INV(!e);
        INV(error.find(std::string(step) == "qp" ? "ibv_create_qp failed" : "ibv_modify_qp to INIT failed") != std::string::npos);
        INV(error.find(std::strerror(EIO)) != std::string::npos);
        INV(fake.live == 0 && fake.lists == 0);
    }
}

// BCCL-6D: completion events. The queue is created with a channel that never blocks, an arm is a call, an event is taken and acknowledged one at a time, every event reported is
// acknowledged before the queue is destroyed (destroying it waits for that), and the channel goes last but for the protection domain and the context.
void test_completion_events()
{
    reset();
    std::string error;
    auto e = open_events(calls, error);
    INV(e != nullptr);
    if (!e) return;
    INV(e->qp().event_fd() == fake.channel.fd && e->qp().event_fd() >= 0);
    INV(e->qp().arm_events() == 0 && fake.arms == 1);
    INV((::fcntl(fake.channel.fd, F_GETFL, 0) & O_NONBLOCK) != 0); // set by the first accepted arm
    INV(e->qp().take_event() == EAGAIN && fake.empty_get_calls == 0); // empty: no call into the library at all
    fake.add_events(3);
    for (int i = 0; i < 3; ++i) INV(e->qp().take_event() == 0);
    INV(e->qp().take_event() == EAGAIN && fake.acks == 3 && fake.empty_get_calls == 0);
    fake.add_events(2); // reported, never taken
    e.reset();
    INV(fake.acks == 5 && fake.events_at_cq_destroy == 0 && fake.empty_get_calls == 0);
    INV(fake.destroyed == "qp cq chan pd ctx ");
    INV(fake.live == 0);
    // a failing step releases everything, the channel included
    for (const char *step : {"channel", "cq", "qp"})
    {
        reset();
        fake.fail_at = step;
        INV(!open_events(calls, error) && fake.live == 0);
    }
    // a library without the calls refuses an endpoint with events and leaves nothing behind; the same endpoint without events has none
    reset();
    VerbsCalls none = calls;
    none.create_comp_channel = nullptr;
    INV(!open_events(none, error) && error.find("completion events") != std::string::npos && fake.live == 0);
    reset();
    auto plain = open(error);
    INV(plain != nullptr && plain->qp().event_fd() == -1 && plain->qp().arm_events() != 0 && plain->qp().take_event() != 0);
}

// A provider may return the error number (rdma-core) or -1 with errno set (another provider): the endpoint reports the error number either way, and a provider that sets neither is EIO.
void test_arm_failure_codes()
{
    const struct { int rc, err, want; } cases[] = {{ENOSYS, 0, ENOSYS}, {-1, ENOTSUP, ENOTSUP}, {-1, 0, EIO}, {EINVAL, ENOMEM, EINVAL}};
    for (const auto &c : cases)
    {
        reset();
        std::string error;
        auto e = open_events(calls, error);
        INV(e != nullptr);
        if (!e) return;
        fake.arm_rc = c.rc;
        fake.arm_errno = c.err;
        INV(e->qp().arm_events() == c.want && fake.arms == 1);
        fake.arm_rc = 0;
        INV(e->qp().arm_events() == 0 && fake.arms == 2); // a later arm is the link's decision (it does not try again), not the endpoint's
        e.reset();
        INV(fake.live == 0);
    }
}

// BCCL-6E, hardware (macOS): the provider refused every arm and its channel "descriptor" was 0, the standard input; with stdin on /dev/null it polled readable, so the teardown drain called
// ibv_get_cq_event, which blocked for ever. Without an accepted arm the descriptor is not read, polled for events or changed, and the endpoint closes.
void test_refused_arm_leaves_descriptor_alone()
{
    reset();
    std::string error;
    auto e = open_events(calls, error);
    INV(e != nullptr);
    if (!e) return;
    INV(::write(fake.channel_pipe[1], "x", 1) == 1); // the descriptor polls readable, but no event was ever armed or reported
    const int flags = ::fcntl(fake.channel.fd, F_GETFL, 0);
    fake.arm_rc = ENOTSUP;
    INV(e->qp().arm_events() == ENOTSUP);
    INV(e->qp().take_event() == EAGAIN && fake.empty_get_calls == 0);
    INV(::fcntl(fake.channel.fd, F_GETFL, 0) == flags && (flags & O_NONBLOCK) == 0);
    e.reset(); // the drain must not call into the library
    INV(fake.empty_get_calls == 0 && fake.live == 0);
}

void test_device_selection()
{
    std::string error;
    reset();
    fake.devices = 0;
    INV(!open(error) && error.find("no Verbs device") == 0 && fake.lists == 0);
    reset();
    fake.devices = 2;
    // Two devices, none named: the single Thunderbolt-RDMA device (tbrdma<N>) is the one a Thunderbolt peer is reached through.
    INV(open(error) != nullptr && fake.send_opened_index == 0);
    INV(fake.live == 0 && fake.lists == 0);
    {   // two devices and neither is a Thunderbolt-RDMA device, or both are: nothing is guessed
        const char *saved = fake.names[0];
        fake.names[0] = "mlx5_0";
        reset();
        fake.names[0] = "mlx5_0";
        fake.devices = 2;
        INV(!open(error) && error.find("BOLTCCL_VERBS_DEVICE") != std::string::npos);
        fake.names[0] = "tbrdma0"; fake.names[1] = "tbrdma1";
        INV(!open(error) && error.find("BOLTCCL_VERBS_DEVICE") != std::string::npos);
        fake.names[0] = saved; fake.names[1] = "other0";
    }
    reset();
    fake.devices = 2;
    INV(!open(error, "missing0") && error.find("not found") != std::string::npos);
    INV(open(error, "other0") != nullptr && fake.send_opened_index == 1);
    INV(fake.live == 0 && fake.lists == 0);
}

void test_connection_attributes()
{
    reset();
    std::string error;
    auto e = open(error);
    INV(e != nullptr);
    if (!e) return;
#ifdef __APPLE__
    const int gid_index = 1;
#else
    const int gid_index = 0;
#endif
    const NativeConnInfo mine = e->local_info();
    const std::string text = e->describe();
    INV(text.find("device=tbrdma0 ") == 0 && text.find(" qpn=0x001200 hop=18 send_wr=16/16 recv_wr=32/32 cqe=48/") != std::string::npos);
    INV(mine.qpn == 0x1200 && mine.lid == 1 && mine.psn == 7 && mine.gid[0] == gid_index * 16);
    INV(fake.mask[0] == (IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS));
    INV(fake.attr[0].qp_state == IBV_QPS_INIT && fake.attr[0].port_num == 1 && fake.attr[0].qp_access_flags == 0);
    NativeConnInfo peer;
    peer.qpn = 0;
    INV(!e->connect(peer, error));
    peer.qpn = 1u << 24;
    INV(!e->connect(peer, error));
    peer.qpn = 0x3400;
    peer.psn = 7;
    peer.lid = 0; // the peer's address must be usable: refused before any state change
    peer.gid.fill(0xee);
    INV(!e->connect(peer, error) && fake.modifies == 1);
    peer.lid = 0x10000;
    INV(!e->connect(peer, error) && fake.modifies == 1);
    peer.lid = 9;
    NativeConnInfo zero_gid = peer;
    zero_gid.gid.fill(0);
    INV(!e->connect(zero_gid, error) && fake.modifies == 1);
    INV(e->connect(peer, error)); // standard form: the address vector names the PEER's LID and GID, not this side's
    INV(fake.mask[1] == (IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN));
    const ibv_qp_attr &rtr = fake.attr[1];
    INV(rtr.dest_qp_num == 0x3400 && rtr.path_mtu == IBV_MTU_4096 && rtr.rq_psn == 7);
    INV(rtr.ah_attr.is_global == 1 && rtr.ah_attr.dlid == 9 && rtr.ah_attr.dlid != mine.lid && rtr.ah_attr.grh.sgid_index == gid_index); // negative control: not the local LID
    INV(std::memcmp(rtr.ah_attr.grh.dgid.raw, peer.gid.data(), 16) == 0 && std::memcmp(rtr.ah_attr.grh.dgid.raw, mine.gid.data(), 16) != 0);
    INV(fake.mask[2] == (IBV_QP_STATE | IBV_QP_SQ_PSN) && fake.attr[2].qp_state == IBV_QPS_RTS);
    INV(e->qp().caps().max_send_wr == 16 && e->qp().caps().max_recv_wr == 32 && e->qp().caps().max_msg_bytes == (1u << 20));
    for (const char *step : {"rtr", "rts"})
    {
        fake.fail_at = step;
        INV(!e->connect(peer, error) && !error.empty());
    }
}

// TN3205 audit, queue capacity: a platform whose depth counts 4 KiB frames is asked for depth x frames per buffer, a platform that counts messages for the logical depth; the completion
// queue is never scaled; the granted capability decides (a shortfall is refused with the numbers) and is reported back to the link in messages.
void test_queue_capacity_accounting()
{
    for (int unit : {0, 1})
        for (std::uint32_t slot : {4096u, 16384u})
        {
            VerbsCalls t = calls;
            t.frame_based_queue_depth = unit;
            reset();
            std::string error;
            auto e = make_verbs_factory(t)->open({"", -1}, {16, 32, false, slot}, error);
            INV(e != nullptr);
            if (!e) continue;
            const std::uint32_t fpm = unit == 1 ? slot / 4096u : 1u;
            INV(fake.req_send == 16 * fpm && fake.req_recv == 32 * fpm); // the unit of the platform (negative control: 4096-byte buffers and message-counting platforms are not scaled)
            INV(e->qp().caps().max_send_wr == 16 && e->qp().caps().max_recv_wr == 32); // reported to the link in messages
            {   // the raw evidence: unit, request and grant in the provider's unit (what the link's open report records)
                const QueuePairCaps c = e->qp().caps();
                INV(c.depth_unit_frames == static_cast<std::uint32_t>(unit) && c.requested_send_depth == 16 * fpm && c.requested_recv_depth == 32 * fpm);
                INV(c.granted_send_depth >= c.requested_send_depth && c.granted_recv_depth >= c.requested_recv_depth);
            }
            INV(e->describe().find(unit == 1 ? "depth_unit=frames" : "depth_unit=messages") != std::string::npos);
        }
    // The completion queue is not multiplied: one entry per completed message (the fake records the size it was created with through cqe).
    {
        VerbsCalls t = calls;
        t.frame_based_queue_depth = 1;
        reset();
        std::string error;
        auto e = make_verbs_factory(t)->open({"", -1}, {16, 32, false, 16384}, error);
        INV(e != nullptr && e->describe().find("cqe=48/") != std::string::npos && fake.req_cqe == 48); // not scaled by the frames per buffer
        reset();
        fake.grant_cqe = 40;
        INV(make_verbs_factory(t)->open({"", -1}, {16, 32, false, 16384}, error) == nullptr && error.find("completion queue of 40") != std::string::npos && fake.live == 0);
    }
    // The granted capability decides: a shortfall in either direction is refused with the numbers; a larger grant is converted back to messages.
    VerbsCalls t = calls;
    t.frame_based_queue_depth = 1;
    for (int which : {0, 1})
    {
        reset();
        (which == 0 ? fake.grant_send : fake.grant_recv) = 40;
        std::string error;
        INV(make_verbs_factory(t)->open({"", -1}, {16, 32, false, 16384}, error) == nullptr);
        INV(error.find("granted queue depths") != std::string::npos && fake.live == 0);
    }
    reset();
    fake.grant_recv = 400;
    std::string error;
    auto e = make_verbs_factory(t)->open({"", -1}, {16, 32, false, 16384}, error);
    INV(e != nullptr && e->qp().caps().max_recv_wr == 100);
    // the raw grant is kept as granted (400 frames), the request as asked (128), the converted value is 100 messages
    INV(e != nullptr && e->qp().caps().granted_recv_depth == 400 && e->qp().caps().requested_recv_depth == 128 && e->qp().caps().depth_unit_frames == 1);
}

void test_posting_and_completions()
{
    reset();
    std::string error;
    auto e = open(error);
    INV(e != nullptr);
    if (!e) return;
    static std::uint8_t pool_a[8192], pool_b[4096], outside[16];
    INV(e->registry().register_region(pool_a, sizeof pool_a) && e->registry().register_region(pool_b, sizeof pool_b));
    QueuePair &qp = e->qp();
    INV(qp.post_send(5, pool_b + 8, 100) == 0);
    INV(fake.send.wr_id == 5 && fake.send.opcode == IBV_WR_SEND && fake.send.send_flags == IBV_SEND_SIGNALED && fake.send.num_sge == 1);
    INV(fake.sge.lkey == 102 && fake.sge.length == 100 && fake.sge.addr == reinterpret_cast<std::uint64_t>(pool_b + 8));
    INV(qp.post_recv(6, pool_a + 4096, 4096) == 0 && fake.sge.lkey == 101);
    INV(qp.post_recv(7, pool_a + 4097, 4096) == EINVAL && qp.post_send(8, outside, 1) == EINVAL);

    auto wc = [](std::uint64_t id, ibv_wc_status status, ibv_wc_opcode opcode, std::uint32_t bytes, std::uint32_t qpn = 0x1200) {
        ibv_wc w{};
        w.wr_id = id;
        w.status = status;
        w.opcode = opcode;
        w.byte_len = bytes;
        w.qp_num = qpn;
        return w;
    };
    fake.completions = {wc(1, IBV_WC_SUCCESS, IBV_WC_SEND, 999), wc(2, IBV_WC_SUCCESS, IBV_WC_RECV, 64),
        wc(3, IBV_WC_SUCCESS, IBV_WC_RECV, 64, 0x9999), wc(4, IBV_WC_SUCCESS, IBV_WC_RDMA_WRITE, 0)};
    WorkCompletion out[16];
    INV(qp.poll(out, 16) == 4 && !qp.in_error());
    INV(out[0].wr_id == 1 && out[0].opcode == WcOpcode::Send && out[0].byte_len == 0); // send byte_len is not meaningful
    INV(out[1].wr_id == 2 && out[1].opcode == WcOpcode::Recv && out[1].byte_len == 64);
    INV(out[2].wr_id == ~0ull && out[3].wr_id == ~0ull);
    fake.completions = {wc(9, IBV_WC_WR_FLUSH_ERR, static_cast<ibv_wc_opcode>(0x7f), 123), wc(10, IBV_WC_LOC_LEN_ERR, IBV_WC_SEND, 0)};
    INV(qp.poll(out, 16) == 2 && qp.in_error());
    INV(out[0].wr_id == 9 && out[0].status == WcStatus::WrFlushErr && out[0].byte_len == 0 && out[1].status == WcStatus::LocLenErr);
    fake.poll_error = EIO;
    INV(qp.poll(out, 16) == -EIO);
    qp.move_to_error();
    INV(fake.attr[1].qp_state == IBV_QPS_ERR && fake.mask[1] == IBV_QP_STATE);
    e->registry().unregister_region(pool_a);
    e->registry().unregister_region(pool_b);
}

void test_teardown_and_retention()
{
    static std::uint8_t pool[4096];
    std::string error;
    // Everything unregistered: the queue pair goes first, then the rest.
    reset();
    auto e = open(error);
    INV(e && e->registry().register_region(pool, sizeof pool));
    fake.fail_at = "mr";
    INV(e && !e->registry().register_region(pool, sizeof pool));
    fake.fail_at.clear();
    if (e) e->registry().unregister_region(pool);
    fake.destroyed.clear();
    e.reset();
    INV(fake.destroyed == "qp cq pd ctx " && fake.live == 0);
    // A region still registered (the link could not quiesce): only the queue pair is destroyed, nothing is deregistered.
    reset();
    e = open(error);
    INV(e && e->registry().register_region(pool, sizeof pool));
    e.reset();
    INV(fake.destroyed == "qp " && fake.live == 4);
    // TN3205 audit: a deregistration that fails is reported to the caller and the region stays registered (the owner must keep the memory); a later attempt that succeeds removes it.
    reset();
    e = open(error);
    INV(e && e->registry().register_region(pool, sizeof pool));
    fake.fail_at = "dereg_mr";
    INV(e->registry().unregister_region(pool) == EBUSY);
    fake.fail_at.clear();
    e.reset();
    INV(fake.destroyed == "qp " && fake.live == 4); // still registered: only the queue pair went
    reset();
    e = open(error);
    INV(e && e->registry().register_region(pool, sizeof pool));
    fake.fail_at = "dereg_mr";
    INV(e->registry().unregister_region(pool) == EBUSY);
    fake.fail_at.clear();
    INV(e->registry().unregister_region(pool) == 0 && e->registry().unregister_region(pool) == 0); // the retry removes it; an address that is not registered is not an error
    e.reset();
    INV(fake.live == 0);
    // The queue pair cannot be destroyed: nothing is released.
    reset();
    e = open(error);
    INV(e != nullptr);
    fake.fail_at = "destroy_qp";
    e.reset();
    INV(fake.destroyed.empty() && fake.live == 4);
}

void test_link_over_the_adapter()
{
    // The link's constructor against the adapter: pools registered, every receive posted; a registration failure leaves nothing behind.
    std::string error;
    reset();
    auto e = open(error);
    INV(e != nullptr);
    if (!e) return;
    fake.fail_at = "mr";
    NegotiatedLink n;
    std::string why;
    INV(negotiate_link(local_link_params(LinkConfig()), local_link_params(LinkConfig()), n, why));
    bool threw = false;
    try
    {
        VerbsLink link(e->qp(), e->registry(), LinkConfig(), n);
    }
    catch (const boltccl::Error &ex)
    {
        threw = ex.code() == boltccl::ErrorCode::ResourceExhausted;
    }
    INV(threw && fake.live == 4); // context, pd, cq, qp: no registration
    e.reset();
    INV(fake.live == 0);
}


// ---- BoltCCL lifecycle candidate: the ERROR transition before the queue pair is destroyed, its recorded result, and the quarantine reason -----------------------------------------------

NativeConnInfo peer_info()
{
    NativeConnInfo i;
    i.qpn = 0x1300;
    i.lid = 2;
    i.psn = 5;
    i.gid.fill(7);
    return i;
}

int count_of(const std::string &hay, const std::string &needle)
{
    int n = 0;
    for (std::size_t at = hay.find(needle); at != std::string::npos; at = hay.find(needle, at + 1)) ++n;
    return n;
}

// Destruction of a queue pair in each state. RTS and RTR leave through the ERROR transition (the link's own, or the destructor's when no link made it), exactly once; RESET and INIT are
// destroyed as before. The transition comes before the destroy, and everything is released.
void test_lifecycle_error_before_destroy()
{
    std::string error;
    // normal destruction after the link's transition: one ERROR, before the destroy, not repeated by the destructor
    reset();
    auto e = open(error);
    INV(e && e->connect(peer_info(), error));
    INV(!e->qp().error_attempted() && e->qp().error_rc() == 0);
    e->qp().move_to_error();
    e->qp().move_to_error(); // the link asks again at its destruction: no second transition
    INV(e->qp().in_error() && e->qp().error_attempted() && e->qp().error_rc() == 0);
    e.reset();
    INV(fake.log == "init rtr rts err destroy " && fake.live == 0);
    INV(fake.destroyed == "qp cq pd ctx ");
    // no link ever owned it (the link constructor threw, or bootstrap ended): the destructor makes the transition
    reset();
    e = open(error);
    INV(e && e->connect(peer_info(), error));
    e.reset();
    INV(fake.log == "init rtr rts err destroy " && fake.live == 0);
    // connect failed at RTS: the queue pair is in RTR and is moved to ERROR
    reset();
    fake.fail_at = "rts";
    e = open(error);
    INV(e && !e->connect(peer_info(), error));
    fake.fail_at.clear();
    e.reset();
    INV(fake.log == "init rtr rts err destroy " && fake.live == 0);
    // connect failed at RTR, or never attempted: INIT, destroyed as before, no transition
    reset();
    fake.fail_at = "rtr";
    e = open(error);
    INV(e && !e->connect(peer_info(), error));
    fake.fail_at.clear();
    e.reset();
    INV(fake.log == "init rtr destroy " && fake.live == 0);
    reset();
    e = open(error);
    INV(e != nullptr);
    e.reset();
    INV(fake.log == "init destroy " && fake.live == 0);
    // the INIT attempt failed: the queue pair is still in RESET, destroyed without a transition
    reset();
    fake.fail_at = "init";
    INV(!open(error));
    INV(fake.log == "init destroy " && fake.live == 0);
}

// The queue pair of a connected endpoint is destroyed after the transition even when the link constructor threw at each of its resource failure points, and the registration
// that was made is removed first (memory ownership: nothing stays registered, nothing registered is freed).
void test_lifecycle_constructor_failure_paths()
{
    NegotiatedLink n;
    std::string why, error;
    INV(negotiate_link(local_link_params(LinkConfig()), local_link_params(LinkConfig()), n, why));
    struct Case
    {
        const char *name;
        int mr_from;       // registrations from this one fail (0: none)
        bool bad_config;
        int regs_made;     // registrations that succeed before the throw
    };
    const Case cases[] = {{"send pool registration fails", 1, false, 0}, {"receive pool registration fails", 2, false, 1}, {"invalid configuration", 0, true, 0}};
    for (const Case &c : cases)
    {
        reset();
        fake.mr_fail_from = c.mr_from;
        auto e = open(error);
        INV(e && e->connect(peer_info(), error));
        if (!e) return;
        LinkConfig cfg;
        if (c.bad_config) cfg.send_slots = 0;
        bool threw = false;
        try
        {
            VerbsLink link(e->qp(), e->registry(), cfg, n);
        }
        catch (const boltccl::Error &ex)
        {
            threw = true;
            (void)ex;
        }
        INV(threw);
        INV(count_of(fake.destroyed, "mr ") == c.regs_made);                                       // ...were removed by the constructor, before anything else
        INV(!e->qp().error_attempted());                                                           // the constructor never reached the queue pair
        e.reset();
        INV(fake.log == "init rtr rts err destroy " && fake.live == 0);
        INV(fake.destroyed.find("mr ") < fake.destroyed.find("qp ") || c.regs_made == 0);
    }
}

// The transition fails: the result is recorded and reported once, with what to do; the destroy still happens, the destructor tries once more, and nothing leaks. A provider that
// returns -1 and sets errno is read the same way.
void test_lifecycle_error_transition_failure()
{
    for (const char *mode : {"err", "err_neg"})
    {
        std::string error;
        reset();
        auto e = open(error);
        INV(e && e->connect(peer_info(), error));
        fake.fail_at = mode;
        StderrCapture cap;
        e->qp().move_to_error();
        const std::string first = cap.finish();
        INV(e->qp().in_error() && e->qp().error_attempted() && e->qp().error_rc() == (std::string(mode) == "err" ? EIO : EBUSY));
        INV(count_of(first, "could not be moved to ERROR") == 1 && first.find("link close") != std::string::npos);
        INV(first.find("Recovery") != std::string::npos && first.find("native-verbs.md") != std::string::npos);
        StderrCapture cap2;
        e.reset(); // the destructor retries the transition (still failing), warns no second time, and destroys the queue pair
        const std::string second = cap2.finish();
        INV(second.empty());
        INV(fake.log == "init rtr rts err err destroy " && fake.live == 0);
    }
    // a failure that clears: the retry at destruction succeeds and is recorded
    std::string error;
    reset();
    auto e = open(error);
    INV(e && e->connect(peer_info(), error));
    fake.fail_at = "err";
    StderrCapture cap;
    e->qp().move_to_error();
    fake.fail_at.clear();
    INV(e->qp().error_rc() == EIO);
    e->qp().move_to_error(); // a refused transition is not repeated by every caller
    INV(e->qp().error_rc() == EIO && count_of(fake.log, "err ") == 1);
    (void)cap.finish();
    e.reset(); // the destructor makes one last attempt, which now succeeds
    INV(fake.log == "init rtr rts err err destroy " && fake.live == 0);
}


// The link constructor's own failure path (a receive could not be posted): exactly one ERROR transition, made by the constructor, the destructor adds none, and the order holds.
void test_lifecycle_post_recv_failure_in_constructor()
{
    NegotiatedLink n;
    std::string why, error;
    INV(negotiate_link(local_link_params(LinkConfig()), local_link_params(LinkConfig()), n, why));
    reset();
    auto e = open(error);
    INV(e && e->connect(peer_info(), error));
    if (!e) return;
    fake.fail_at = "post_recv";
    bool threw = false;
    try
    {
        VerbsLink link(e->qp(), e->registry(), LinkConfig(), n);
    }
    catch (const boltccl::Error &ex)
    {
        threw = ex.code() == boltccl::ErrorCode::ResourceExhausted;
    }
    fake.fail_at.clear();
    INV(threw);
    INV(e->qp().error_attempted() && e->qp().error_rc() == 0);
    e.reset();
    INV(fake.log == "init rtr rts err destroy " && count_of(fake.log, "err ") == 1 && fake.live == 0);
}

// After a completion error the queue pair is already in an error state and a refusal of the transition is expected: it is recorded, noted once, and is NOT presented as a link-loss risk.
void test_lifecycle_refusal_after_completion_error_is_a_note()
{
    std::string error;
    reset();
    auto e = open(error);
    INV(e && e->connect(peer_info(), error));
    if (!e) return;
    static std::uint8_t pool[4096];
    INV(e->registry().register_region(pool, sizeof pool));
    ibv_wc w{};
    w.wr_id = 1;
    w.status = IBV_WC_LOC_LEN_ERR;
    w.qp_num = 0x1200;
    fake.completions = {w};
    WorkCompletion out[4];
    INV(e->qp().poll(out, 4) == 1 && e->qp().in_error());
    fake.fail_at = "err";
    StderrCapture cap;
    e->qp().move_to_error();
    const std::string text = cap.finish();
    INV(e->qp().error_attempted() && e->qp().error_rc() == EIO);
    INV(text.find("note: the native queue pair was already in an error state") != std::string::npos && text.find("WARNING") == std::string::npos);
    fake.fail_at.clear();
    e->registry().unregister_region(pool);
    e.reset();
}

// The close report carries the transition: attempted and the result, for a link that closed; the line stays complete (the writer's buffer is bounded).
void test_lifecycle_close_report_fields()
{
    namespace fs = std::filesystem;
    const std::string prefix = (fs::temp_directory_path() / ("boltccl_close_report_" + std::to_string(::getpid()))).string();
    const std::string file = prefix + "." + std::to_string(static_cast<long>(::getpid()));
    ::unlink(file.c_str());
    std::string error;
    NegotiatedLink n;
    std::string why;
    INV(negotiate_link(local_link_params(LinkConfig()), local_link_params(LinkConfig()), n, why));
    for (const char *mode : {"", "err"})
    {
        ::unlink(file.c_str());
        reset();
        auto e = open(error);
        INV(e && e->connect(peer_info(), error));
        if (!e) return;
        fake.fail_at = mode;
        StderrCapture cap;
        {
            // The fake raises no flush completions, so the link cannot prove the device quiet and leaves its pools allocated on purpose (the rule under test elsewhere): not a leak of the test.
            LSAN_DISABLE();
            LinkConfig cfg;
            cfg.report_prefix = prefix;
            VerbsLink link(e->qp(), e->registry(), cfg, n);
            link.close(0);
            for (std::uint64_t t = 0; t < 5000 && !link.closed(); t += 10) link.progress(t);
            LSAN_ENABLE();
        }
        (void)cap.finish();
        std::ifstream in(file);
        std::string line, close_line;
        while (std::getline(in, line))
            if (line.find("\"event\":\"close\"") != std::string::npos) close_line = line;
        INV(!close_line.empty() && close_line.size() < 1200 && close_line.back() == '}'); // complete, not cut by the bounded buffer
        if (std::string(mode).empty())
            INV(close_line.find("\"qp_err_attempted\":1,\"qp_err_rc\":0") != std::string::npos);
        else
            INV(close_line.find("\"qp_err_attempted\":1,\"qp_err_rc\":" + std::to_string(EIO)) != std::string::npos);
        // the registrations the link could not prove quiet stay (the fake raises no flush completions): the endpoint still ends the queue pair after the transition, once
        e.reset();
        INV(count_of(fake.log, "err ") == (std::string(mode).empty() ? 1 : 2)); // a refused transition is retried once at destruction
        INV(fake.log.rfind("destroy ") > fake.log.rfind("err "));
    }
    ::unlink(file.c_str());
}

// EIO is called a quarantine only when the driver says so. The text is short (it travels in an 87-character record), starts with the marker, and every other EIO keeps the plain reason.
void test_quarantine_reason_is_established_not_assumed()
{
#ifndef __APPLE__
    namespace fs = std::filesystem;
    const fs::path root = fs::temp_directory_path() / ("boltccl_iso_" + std::to_string(::getpid()));
    fs::create_directories(root / "tbrdma0");
    const std::string root_text = root.string();
    VerbsCalls table = calls;
    table.infiniband_sysfs_root = root_text.c_str();
    auto reason_for = [&](const char *step, const char *isolation, int err_for_qp) {
        reset();
        const fs::path file = root / "tbrdma0" / "isolation";
        fs::remove(file);
        if (isolation != nullptr) std::ofstream(file) << isolation;
        fake.fail_at = step;
        (void)err_for_qp;
        std::string error;
        INV(!make_verbs_factory(table)->open({"", -1}, {16, 32}, error));
        INV(fake.live == 0);
        return error;
    };
    const char *live = "uncertain=1 tainted=0 retired=1 refused=0 refused_tainted=0 policy=1 tx_msgs=3\n";
    for (const char *step : {"qp", "init"})
    {
        const std::string q = reason_for(step, live, EIO);
        INV(q.rfind(kQuarantineReasonPrefix, 0) == 0 && reason_names_quarantine(q) && q.size() <= 87);
        INV(q.find("uncertain=1 tainted=0") != std::string::npos);
        INV(q.find(std::string(step) == "qp" ? "ibv_create_qp" : "ibv_modify_qp to INIT") != std::string::npos);
        // a torn-message taint is a quarantine as well
        INV(reason_names_quarantine(reason_for(step, "uncertain=0 tainted=1 retired=0\n", EIO)));
        // not established: no isolation attribute (a driver without the policy), a clean path, a malformed or partial attribute
        for (const char *other : {static_cast<const char *>(nullptr), "uncertain=0 tainted=0 retired=0\n", "garbage\n", "", "uncertain=1\n", "tainted=1\n", "xuncertain=1 tainted=0\n", "uncertain=x tainted=0\n"})
        {
            const std::string r = reason_for(step, other, EIO);
            INV(!reason_names_quarantine(r) && r.find("Input/output error") != std::string::npos);
        }
    }
    // the native EIO text is the driver's quarantine signal only: another failure at the same call is never labelled, even when the attribute says quarantined
    reset();
    std::ofstream(root / "tbrdma0" / "isolation") << live;
    fake.fail_at = "cq"; // not a queue-pair refusal
    std::string error;
    INV(!make_verbs_factory(table)->open({"", -1}, {16, 32}, error) && !reason_names_quarantine(error));
    // the reader is strict
    IsolationState s;
    INV(read_isolation(root_text, "tbrdma0", s) && s.uncertain == 1 && s.tainted == 0);
    INV(!read_isolation(root_text, "", s) && !read_isolation(root_text, "../x", s) && !read_isolation(root_text, "missing0", s));
    std::error_code ec;
    fs::remove_all(root, ec);
#endif
}

// The notice a rank prints when it uses TCP although both ranks offered native: always one statement with the reason; a quarantine only when the reason names one; the recovery text
// and the management-LAN requirement are in the quarantine form; neither form promises a retry or a switch.
void test_fallback_notice()
{
    const std::string generic = native_fallback_notice(0, 1, "no Verbs device (the administrator must arm the Thunderbolt path and attach the device; BoltCCL never does that)");
    INV(generic.find("boltccl: rank 0 uses TCP with rank 1") == 0 && generic.find("no Verbs device") != std::string::npos);
    INV(generic.find("quarantine") == std::string::npos && generic.find("WARNING") == std::string::npos && generic.find("BOLTCCL_TRANSPORT=tcp") != std::string::npos);
    const std::string eio = native_fallback_notice(1, 0, "rank 0: ibv_create_qp failed: Input/output error"); // an EIO that was not established as a quarantine
    INV(eio.find("quarantine") == std::string::npos && eio.find("Input/output error") != std::string::npos);
    const std::string q = native_fallback_notice(1, 0, std::string("rank 0: ") + kQuarantineReasonPrefix + "ibv_create_qp refused (isolation uncertain=1 tainted=0)");
    INV(q.find("WARNING") != std::string::npos && q.find("quarantined") != std::string::npos && q.find("management LAN") != std::string::npos);
    INV(q.find("confirmation") != std::string::npos && q.find("detach and attach alone does not clear") != std::string::npos && q.find("native-verbs.md") != std::string::npos);
    INV(q.find("Native is not retried") != std::string::npos && generic.find("Native is not retried") != std::string::npos);
    INV(!reason_names_quarantine("") && !reason_names_quarantine("ibv_create_qp failed: Input/output error"));
}

} // namespace

// BCCL-7I: the receive ring the driver publishes reaches QueuePairCaps; a missing or unreadable attribute is UNKNOWN (never zero and never "not applicable") on Linux,
// and macOS never reads it. The sysfs root is a test hook of the call table.
void test_rx_ring_capacity()
{
    namespace fs = std::filesystem;
    const fs::path root = fs::temp_directory_path() / ("boltccl_ring_" + std::to_string(::getpid()));
    fs::create_directories(root / "tbrdma0");
    const std::string root_text = root.string();
    VerbsCalls table = calls;
    table.infiniband_sysfs_root = root_text.c_str();
    auto ring_for = [&](const char *content) {
        reset();
        const fs::path file = root / "tbrdma0" / "rx_ring_descriptors";
        fs::remove(file);
        if (content != nullptr) std::ofstream(file) << content;
        std::string error;
        auto e = make_verbs_factory(table)->open({"", -1}, {16, 32}, error);
        INV(e != nullptr);
        return e ? e->qp().caps().rx_ring_descriptors : 0xdeadbeefu;
    };
#ifdef __APPLE__
    INV(ring_for("160\n") == kRxRingNotApplicable);
    INV(ring_for(nullptr) == kRxRingNotApplicable);
#else
    INV(ring_for("160\n") == 160);
    INV(ring_for("32\n") == 32);
    INV(ring_for("1056") == 1056);
    INV(ring_for(nullptr) == kRxRingUnknown); // attribute missing
    INV(ring_for("") == kRxRingUnknown);
    INV(ring_for("garbage\n") == kRxRingUnknown);
    INV(ring_for("0\n") == kRxRingUnknown);
    INV(ring_for("-5\n") == kRxRingUnknown);
    INV(ring_for("16 0\n") == kRxRingUnknown);
    INV(ring_for("99999999999999999999\n") == kRxRingUnknown);
    // The default root is the real sysfs: a fake device name is not there, so the ring is unknown, not zero and not applicable.
    reset();
    std::string error;
    auto e = open(error);
    INV(e != nullptr);
    if (e)
    {
        const std::uint32_t v = e->qp().caps().rx_ring_descriptors;
        INV(v != kRxRingNotApplicable && v != 0);
    }
#endif
    std::error_code ec;
    fs::remove_all(root, ec);
}

int main(int argc, char **argv)
{
    const Test tests[] = {
        {"partial_initialisation", test_partial_initialisation},
        {"driver_refusal_is_reported", test_driver_refusal_is_reported},
        {"queue_capacity_accounting", test_queue_capacity_accounting},
        {"device_selection", test_device_selection},
        {"completion_events", test_completion_events},
        {"arm_failure_codes", test_arm_failure_codes},
        {"refused_arm_leaves_descriptor_alone", test_refused_arm_leaves_descriptor_alone},
        {"connection_attributes", test_connection_attributes},
        {"posting_and_completions", test_posting_and_completions},
        {"teardown_and_retention", test_teardown_and_retention},
        {"link_over_the_adapter", test_link_over_the_adapter},
        {"lifecycle_error_before_destroy", test_lifecycle_error_before_destroy},
        {"lifecycle_constructor_failure_paths", test_lifecycle_constructor_failure_paths},
        {"lifecycle_error_transition_failure", test_lifecycle_error_transition_failure},
        {"lifecycle_post_recv_failure_in_constructor", test_lifecycle_post_recv_failure_in_constructor},
        {"lifecycle_refusal_after_completion_error_is_a_note", test_lifecycle_refusal_after_completion_error_is_a_note},
        {"lifecycle_close_report_fields", test_lifecycle_close_report_fields},
        {"quarantine_reason_is_established_not_assumed", test_quarantine_reason_is_established_not_assumed},
        {"fallback_notice", test_fallback_notice},
        {"rx_ring_capacity", test_rx_ring_capacity},
    };
    return run_tests(tests, sizeof tests / sizeof tests[0], argc, argv);
}
