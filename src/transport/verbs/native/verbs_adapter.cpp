#include "verbs_adapter.hpp"

#include "../quarantine.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <string>
#include <fcntl.h>
#include <poll.h>
#include <fstream>
#include <vector>

namespace boltccl::detail::verbs
{
namespace
{

constexpr std::uint8_t kPort = 1;
constexpr std::uint32_t kPsn = 7;
constexpr std::uint32_t kMaxQpn = 0xffffffu;
#ifdef __APPLE__
constexpr int kDefaultGidIndex = 1;
#else
constexpr int kDefaultGidIndex = 0;
#endif

// Mappings of a uverbs device in this process. A provider that maps a queue into user space adds two when the queue is created, which
// is the only way to see the effective (mapped or kernel-mediated) mode. -1 where it cannot be read (macOS).
int uverbs_mappings()
{
    std::ifstream maps("/proc/self/maps");
    if (!maps) return -1;
    int n = 0;
    for (std::string line; std::getline(maps, line);)
        if (line.find("uverbs") != std::string::npos) ++n;
    return n;
}

const char *queue_mode(int before, int after) { return before < 0 ? "unknown" : after - before == 2 ? "mapped" : after == before ? "mediated" : "unexpected"; }

std::string failed(const char *what, int err) { return std::string(what) + " failed: " + std::strerror(err != 0 ? err : EIO); }

class VerbsEndpoint final : public NativeEndpoint, public QueuePair, public MemoryRegistry
{
public:
    explicit VerbsEndpoint(const VerbsCalls &calls) : v_(calls) {}

    ~VerbsEndpoint() override
    {
        // The queue pair goes first: after that no work request is processed. A registration that is still here means the link could
        // not prove every slot was returned, so it, its protection domain, the completion queue and the context are all retained.
        // A queue pair that is connected (or half connected) leaves through the ERROR transition even when no link owns it any more (a link that was never built, or whose constructor
        // threw): after the transition the provider has nothing in flight to retire silently. A link that already made the transition has recorded it, and it is not repeated. A queue pair
        // that never left RESET or INIT cannot receive and is destroyed as before.
        if (qp_ != nullptr && (qp_state_ == QpState::Rtr || qp_state_ == QpState::Rts)) (void)transition_to_error("endpoint destroyed", /*final_try=*/true, error_);
        if (qp_ != nullptr && v_.destroy_qp(qp_) != 0)
        {
            std::fprintf(stderr, "boltccl: the Verbs queue pair could not be destroyed; its resources and memory stay allocated\n");
            return;
        }
        if (!regions_.empty())
        {
            std::fprintf(stderr, "boltccl: %zu memory region(s) could not be released safely and stay registered until the process exits\n", regions_.size());
            return;
        }
        // Every event that was reported must be acknowledged before the queue is destroyed (destroying it waits for them): drain the channel without blocking.
        if (channel_ != nullptr)
            for (int i = 0; i < (1 << 20) && take_event() == 0; ++i)
            {
            }
        if (cq_ != nullptr) (void)v_.destroy_cq(cq_);
        if (channel_ != nullptr) (void)v_.destroy_comp_channel(channel_);
        if (pd_ != nullptr) (void)v_.dealloc_pd(pd_);
        if (context_ != nullptr) (void)v_.close_device(context_);
    }

    bool open(const NativeDeviceSelector &selector, const NativeQueueSizes &sizes, std::string &error)
    {
        if (!open_device(selector.device_name, error)) return false;
        ibv_port_attr port{};
        int rc = v_.query_port(context_, kPort, &port);
        if (rc != 0) return fail(error, failed("ibv_query_port", rc));
        if (port.state != IBV_PORT_ACTIVE) return fail(error, "port 1 of the Verbs device is not active");
        gid_index_ = selector.gid_index >= 0 ? selector.gid_index : kDefaultGidIndex;
        ibv_gid gid{};
        errno = 0;
        if (v_.query_gid(context_, kPort, gid_index_, &gid) != 0) return fail(error, failed("ibv_query_gid", errno));
        errno = 0;
        pd_ = v_.alloc_pd(context_);
        if (pd_ == nullptr) return fail(error, failed("ibv_alloc_pd", errno));
        const int maps0 = uverbs_mappings();
        errno = 0;
        if (sizes.events)
        {
            if (v_.create_comp_channel == nullptr || v_.destroy_comp_channel == nullptr || v_.create_cq_channel == nullptr || v_.req_notify_cq == nullptr || v_.get_cq_event == nullptr ||
                v_.ack_cq_events == nullptr)
                return fail(error, "completion events are not available in this Verbs library");
            channel_ = v_.create_comp_channel(context_);
            if (channel_ == nullptr) return fail(error, failed("ibv_create_comp_channel", errno));
            cq_ = v_.create_cq_channel(context_, static_cast<int>(sizes.send_wr + sizes.recv_wr), channel_);
        }
        else
            cq_ = v_.create_cq(context_, static_cast<int>(sizes.send_wr + sizes.recv_wr));
        if (cq_ == nullptr) return fail(error, failed("ibv_create_cq", errno));
        if (cq_->cqe < static_cast<int>(sizes.send_wr + sizes.recv_wr))
            return fail(error, "the Verbs provider granted a completion queue of " + std::to_string(cq_->cqe) + " entries, below the " + std::to_string(sizes.send_wr + sizes.recv_wr) + " this link needs");
        const int maps1 = uverbs_mappings();
        ibv_qp_init_attr init{};
        init.send_cq = init.recv_cq = cq_;
        init.qp_type = IBV_QPT_UC;
        // The queue depths requested are in the platform's unit: frames on a platform that counts frames (a buffer of N frames then needs N entries), messages elsewhere. The
        // completion queue holds one entry per completed message on both and is NOT scaled. What the provider actually grants is read back below and checked.
#ifdef __APPLE__
        const bool frame_depth = v_.frame_based_queue_depth != 0;
#else
        const bool frame_depth = v_.frame_based_queue_depth == 1;
#endif
        const std::uint32_t fpm = frame_depth ? std::max<std::uint32_t>(1, (sizes.slot_bytes + 4095u) / 4096u) : 1u;
        init.cap.max_send_wr = sizes.send_wr * fpm;
        init.cap.max_recv_wr = sizes.recv_wr * fpm;
        init.cap.max_send_sge = init.cap.max_recv_sge = 1;
        errno = 0;
        qp_ = v_.create_qp(pd_, &init);
        if (qp_ == nullptr)
        {
            const int err = errno;
            return fail(error, refusal("ibv_create_qp", err));
        }
        qp_state_ = QpState::Reset;
        const int maps2 = uverbs_mappings();
        // The granted capabilities, not the request, decide: a provider may grant less (or more). They are converted back to messages for the link, which counts messages.
        if (init.cap.max_send_wr < sizes.send_wr * fpm || init.cap.max_recv_wr < sizes.recv_wr * fpm)
            return fail(error, "the Verbs provider granted queue depths (send " + std::to_string(init.cap.max_send_wr) + ", receive " + std::to_string(init.cap.max_recv_wr) + ") below the " +
                                   std::to_string(sizes.send_wr * fpm) + " and " + std::to_string(sizes.recv_wr * fpm) + (frame_depth ? " frame entries" : " entries") + " this link needs");
        caps_.max_send_wr = init.cap.max_send_wr / fpm;
        caps_.max_recv_wr = init.cap.max_recv_wr / fpm;
        caps_.depth_unit_frames = frame_depth ? 1u : 0u;
        caps_.requested_send_depth = sizes.send_wr * fpm;
        caps_.requested_recv_depth = sizes.recv_wr * fpm;
        caps_.granted_send_depth = init.cap.max_send_wr;
        caps_.granted_recv_depth = init.cap.max_recv_wr;
        caps_.max_msg_bytes = port.max_msg_sz;
#ifdef __APPLE__
        caps_.rx_ring_descriptors = kRxRingNotApplicable;
#else
        caps_.rx_ring_descriptors = read_rx_ring_descriptors(v_.infiniband_sysfs_root != nullptr ? v_.infiniband_sysfs_root : kInfinibandSysfsRoot, device_);
#endif
        ibv_qp_attr attr{};
        attr.qp_state = IBV_QPS_INIT;
        attr.port_num = kPort;
        rc = v_.modify_qp(qp_, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
        if (rc != 0) return fail(error, refusal("ibv_modify_qp to INIT", rc));
        qp_state_ = QpState::Init;
        info_.qpn = qp_->qp_num;
        info_.lid = port.lid;
        info_.psn = kPsn;
        std::memcpy(info_.gid.data(), gid.raw, info_.gid.size());
        char hex[33] = {};
        for (int i = 0; i < 16; ++i) std::snprintf(hex + 2 * i, 3, "%02x", gid.raw[i]);
        char text[512];
        std::snprintf(text, sizeof text,
            "device=%s port=active lid=%u gid_index=%d gid=%s qpn=0x%06x hop=%u send_wr=%u/%u recv_wr=%u/%u cqe=%u/%d max_msg=%u recv_queue=%s completion_queue=%s depth_unit=%s",
            device_.c_str(), info_.lid, gid_index_, hex, info_.qpn, (info_.qpn >> 8) & 0xffffu, sizes.send_wr, caps_.max_send_wr, sizes.recv_wr,
            caps_.max_recv_wr, sizes.send_wr + sizes.recv_wr, cq_->cqe, port.max_msg_sz, queue_mode(maps1, maps2), queue_mode(maps0, maps1),
            frame_depth ? "frames" : "messages");
        description_ = text;
        return true;
    }

    // ---- NativeEndpoint
    QueuePair &qp() override { return *this; }
    MemoryRegistry &registry() override { return *this; }
    NativeConnInfo local_info() const override { return info_; }
    std::string describe() const override { return description_; }

    bool connect(const NativeConnInfo &remote, std::string &error) override
    {
        if (remote.qpn == 0 || remote.qpn > kMaxQpn) return fail(error, "the peer's queue pair number is out of range");
        ibv_qp_attr attr{};
        attr.qp_state = IBV_QPS_RTR;
        attr.path_mtu = IBV_MTU_4096;
        attr.dest_qp_num = remote.qpn;
        attr.rq_psn = remote.psn;
        // The address vector names the PEER's LID and GID, as a standard application supplies them (TN3205; the M1 wire probe R2.6.3 showed the Mac accepts it: "the own-address
        // workaround is not needed"). The Linux driver reads only the GID index of the vector, so this changes nothing there. No own-address fallback is kept: if a platform
        // refuses the peer form the connection fails closed at RTR with the platform's error, which is the evidence needed to decide on any workaround.
        if (remote.lid == 0 || remote.lid > 0xffffu) return fail(error, "the peer's LID is not usable (zero or above 16 bits)");
        {
            bool any = false;
            for (const std::uint8_t b : remote.gid) any = any || b != 0;
            if (!any) return fail(error, "the peer's GID is not usable (all zero)");
        }
        attr.ah_attr.dlid = static_cast<std::uint16_t>(remote.lid);
        attr.ah_attr.port_num = kPort;
        attr.ah_attr.is_global = 1;
        attr.ah_attr.grh.hop_limit = 1;
        attr.ah_attr.grh.sgid_index = static_cast<std::uint8_t>(gid_index_);
        std::memcpy(attr.ah_attr.grh.dgid.raw, remote.gid.data(), remote.gid.size());
        int rc = v_.modify_qp(qp_, &attr, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN);
        if (rc != 0) return fail(error, failed("ibv_modify_qp to RTR", rc));
        qp_state_ = QpState::Rtr;
        std::memset(&attr, 0, sizeof attr);
        attr.qp_state = IBV_QPS_RTS;
        attr.sq_psn = info_.psn;
        rc = v_.modify_qp(qp_, &attr, IBV_QP_STATE | IBV_QP_SQ_PSN);
        if (rc != 0) return fail(error, failed("ibv_modify_qp to RTS", rc));
        qp_state_ = QpState::Rts;
        return true;
    }

    // ---- MemoryRegistry
    bool register_region(void *base, std::size_t bytes) override
    {
        ibv_mr *mr = v_.reg_mr_local_write(pd_, base, bytes);
        if (mr == nullptr) return false;
        regions_.push_back({static_cast<const std::uint8_t *>(base), bytes, mr});
        return true;
    }

    int unregister_region(void *base) override
    {
        for (auto it = regions_.begin(); it != regions_.end(); ++it)
            if (it->base == base)
            {
                errno = 0;
                const int rc = v_.dereg_mr(it->mr);
                if (rc == 0)
                {
                    regions_.erase(it);
                    return 0;
                }
                return rc > 0 ? rc : (errno != 0 ? errno : EIO); // still registered: the owner must keep the memory
            }
        return 0; // not registered here: nothing is registered for this address
    }

    // ---- QueuePair
    int post_send(std::uint64_t wr_id, const void *data, std::size_t bytes) override
    {
        ibv_sge sge{};
        if (!make_sge(data, bytes, sge)) return EINVAL;
        ibv_send_wr wr{}, *bad = nullptr;
        wr.wr_id = wr_id;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode = IBV_WR_SEND;
        wr.send_flags = IBV_SEND_SIGNALED; // every send: the macOS sender does not honour selective signaling
        return v_.post_send(qp_, &wr, &bad);
    }

    int post_recv(std::uint64_t wr_id, void *data, std::size_t bytes) override
    {
        ibv_sge sge{};
        if (!make_sge(data, bytes, sge)) return EINVAL;
        ibv_recv_wr wr{}, *bad = nullptr;
        wr.wr_id = wr_id;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        return v_.post_recv(qp_, &wr, &bad);
    }

    int poll(WorkCompletion *out, int max) override
    {
        ibv_wc wc[16];
        const int n = v_.poll_cq(cq_, std::min(max, 16), wc);
        if (n < 0)
        {
            error_ = true;
            return n;
        }
        for (int i = 0; i < n; ++i)
        {
            WorkCompletion &o = out[i];
            o = WorkCompletion{};
            o.wr_id = wc[i].wr_id;
            if (wc[i].qp_num != qp_->qp_num) o.wr_id = ~0ull; // another queue pair's completion: the link rejects it
            switch (wc[i].status)
            {
            case IBV_WC_SUCCESS: o.status = WcStatus::Success; break;
            case IBV_WC_LOC_LEN_ERR: o.status = WcStatus::LocLenErr; break;
            case IBV_WC_WR_FLUSH_ERR: o.status = WcStatus::WrFlushErr; break;
            default: o.status = WcStatus::GeneralErr; break;
            }
            if (o.status != WcStatus::Success)
            {
                error_ = true; // opcode and byte_len are undefined here
                continue;
            }
            if (wc[i].opcode == IBV_WC_RECV)
            {
                o.opcode = WcOpcode::Recv;
                o.byte_len = wc[i].byte_len;
            }
            else if (wc[i].opcode == IBV_WC_SEND)
                o.opcode = WcOpcode::Send; // byte_len of a send completion is not meaningful
            else
                o.wr_id = ~0ull;
        }
        return n;
    }

    bool in_error() const override { return error_; }

    int event_fd() const override { return channel_ != nullptr ? channel_->fd : -1; }
    int arm_events() override
    {
        if (channel_ == nullptr) return ENOTSUP;
        errno = 0;
        const int rc = v_.req_notify_cq(cq_, 0);
        if (rc == 0)
        {
            // Never block in ibv_get_cq_event: the thread waits in poll() on the descriptor, and a drain at teardown must end. The descriptor is only touched once the provider has
            // accepted an arm: the macOS provider (BCCL-6E) refuses the arm and reports descriptor 0, which is the process's standard input, not a channel.
            if (!armed_)
            {
                if (::fcntl(channel_->fd, F_SETFL, ::fcntl(channel_->fd, F_GETFL, 0) | O_NONBLOCK) != 0) return errno != 0 ? errno : EIO;
                armed_ = true;
            }
            return 0;
        }
        // The return value and errno are kept apart: rdma-core returns the error number, another provider may return -1 and set errno. The first failure is reported once, with both values.
        const int err = errno;
        const int code = rc > 0 ? rc : (err != 0 ? err : EIO);
        if (!arm_failure_reported_)
        {
            arm_failure_reported_ = true;
            std::fprintf(stderr, "boltccl: ibv_req_notify_cq failed: return value %d, errno %d (%s); completion events are not usable on this endpoint\n", rc, err,
                std::strerror(code));
        }
        return code;
    }
    int take_event() override
    {
        if (channel_ == nullptr) return ENOTSUP;
        // No event can exist before an arm was accepted, and the descriptor of a channel whose arm was refused is not to be trusted (on macOS it was descriptor 0, which polls readable
        // when the standard input is /dev/null, and ibv_get_cq_event then blocked for ever in the teardown drain).
        if (!armed_) return EAGAIN;
        // Never call ibv_get_cq_event on an empty channel: whether a library returns EAGAIN there (as the descriptor's non-blocking mode asks) is a property of the library, and a call that
        // blocked would hold the link's mutex for ever. The descriptor is read-ready exactly when an event is waiting.
        pollfd pfd{channel_->fd, POLLIN, 0};
        if (::poll(&pfd, 1, 0) <= 0 || (pfd.revents & POLLIN) == 0) return EAGAIN;
        ibv_cq *cq = nullptr;
        void *context = nullptr;
        errno = 0;
        if (v_.get_cq_event(channel_, &cq, &context) == 0)
        {
            v_.ack_cq_events(cq, 1);
            return 0;
        }
        return errno == EAGAIN || errno == EWOULDBLOCK ? EAGAIN : (errno != 0 ? errno : EIO);
    }

    void move_to_error() override
    {
        if (qp_ == nullptr) return;
        const bool already = error_; // a completion error already put the queue pair in error: the provider has usually moved it to ERROR itself
        error_ = true;               // the link treats the queue pair as in error from here on, whatever the provider answers
        (void)transition_to_error("link close", /*final_try=*/false, already);
    }
    bool error_attempted() const override { return err_attempted_; }
    int error_rc() const override { return err_rc_; }

    QueuePairCaps caps() const override { return caps_; }

private:
    enum class QpState
    {
        None,
        Reset,
        Init,
        Rtr,
        Rts,
        Err
    };

    // The failure text of a refused queue-pair call. EIO from the Linux driver means a quarantined path only when the driver's isolation attribute says so (quarantine.hpp); any other
    // EIO keeps the plain text. The reason travels in the 87-character bootstrap record: the quarantine text is short and starts the string.
    std::string refusal(const char *what, int err) const
    {
#ifndef __APPLE__
        if (err == EIO)
        {
            const std::string q = quarantine_reason(v_.infiniband_sysfs_root != nullptr ? v_.infiniband_sysfs_root : kInfinibandSysfsRoot, device_, what);
            if (!q.empty()) return q;
        }
#endif
        return failed(what, err);
    }

    // The ERROR transition, made at most once successfully (a queue pair already in ERROR is not transitioned again). The caller decides whether a transition is due: the link asks for it
    // explicitly, the destructor only for a queue pair that left INIT, as a last attempt when an earlier one was refused. Returns the provider's result. A failure is recorded and reported once, with what to do.
    int transition_to_error(const char *when, bool final_try, bool already_in_error)
    {
        if (qp_ == nullptr || qp_state_ == QpState::Err) return 0;
        if (err_attempted_ && !final_try) return err_rc_; // a refused transition is not repeated by every caller: the destructor makes one last attempt
        if (final_try && err_final_tried_) return err_rc_;
        if (final_try) err_final_tried_ = true;
        ibv_qp_attr attr{};
        attr.qp_state = IBV_QPS_ERR;
        errno = 0;
        const int rc = v_.modify_qp(qp_, &attr, IBV_QP_STATE);
        const int err = rc > 0 ? rc : (rc < 0 ? (errno != 0 ? errno : EIO) : 0);
        err_attempted_ = true;
        err_rc_ = err;
        if (err == 0)
        {
            qp_state_ = QpState::Err;
            return 0;
        }
        if (!err_reported_ && already_in_error)
        {
            // After a completion error (or on a revoked device) a refusal is expected and says nothing about the link: recorded in the close report, noted once, no link-loss warning.
            err_reported_ = true;
            std::fprintf(stderr, "boltccl: note: the native queue pair was already in an error state and the ERROR transition (%s) returned %s (error %d); nothing further is done\n", when, std::strerror(err), err);
        }
        else if (!err_reported_)
        {
            err_reported_ = true;
            std::fprintf(stderr,
                "boltccl: WARNING: the native queue pair could not be moved to ERROR (%s) before it was released: %s (error %d). A queue pair that ends without this transition has been seen to be "
                "followed by the Apple host dropping the Thunderbolt link (observed in a controlled test, cause not established). If the link is lost, stop every native application on both hosts "
                "and follow \"Recovery\" in docs/guides/native-verbs.md (a cold power cycle of the Linux host may be needed).\n",
                when, std::strerror(err), err);
        }
        return err;
    }

    struct Region
    {
        const std::uint8_t *base;
        std::size_t bytes;
        ibv_mr *mr;
    };

    static bool fail(std::string &error, std::string text)
    {
        error = std::move(text);
        return false;
    }

    bool open_device(const std::string &name, std::string &error)
    {
        int count = 0;
        errno = 0;
        ibv_device **list = v_.get_device_list(&count);
        if (list == nullptr) return fail(error, failed("ibv_get_device_list", errno));
        ibv_device *chosen = nullptr;
        std::string names;
        for (int i = 0; i < count; ++i)
        {
            const char *n = v_.get_device_name(list[i]);
            names += std::string(names.empty() ? "" : ", ") + n;
            if (!name.empty() && name == n) chosen = list[i];
        }
        if (name.empty() && count == 1) chosen = list[0];
        if (name.empty() && chosen == nullptr)
        {   // several devices and none named: the one Thunderbolt-RDMA device (tbrdma<N>), if there is exactly one, is the one a Thunderbolt peer can be reached through
            int found = 0;
            for (int i = 0; i < count; ++i)
                if (std::string(v_.get_device_name(list[i])).rfind("tbrdma", 0) == 0) { chosen = list[i]; ++found; }
            if (found != 1) chosen = nullptr;
        }
        if (chosen != nullptr)
        {
            errno = 0;
            device_ = v_.get_device_name(chosen);
            context_ = v_.open_device(chosen);
            if (context_ == nullptr) error = failed("ibv_open_device", errno);
        }
        else if (count == 0)
            error = std::string(kNoDeviceReason) + " (the administrator must arm the Thunderbolt path and attach the device; BoltCCL never does that)";
        else if (name.empty())
            error = "several Verbs devices (" + names + "): set BOLTCCL_VERBS_DEVICE";
        else
            error = "Verbs device '" + name + "' not found (present: " + names + ")";
        v_.free_device_list(list);
        return context_ != nullptr;
    }

    bool make_sge(const void *data, std::size_t bytes, ibv_sge &sge) const
    {
        const auto *p = static_cast<const std::uint8_t *>(data);
        for (const Region &r : regions_)
            if (p >= r.base && bytes <= r.bytes && static_cast<std::size_t>(p - r.base) <= r.bytes - bytes)
            {
                sge.addr = reinterpret_cast<std::uint64_t>(data);
                sge.length = static_cast<std::uint32_t>(bytes);
                sge.lkey = r.mr->lkey;
                return true;
            }
        return false;
    }

    VerbsCalls v_;
    ibv_context *context_ = nullptr;
    ibv_pd *pd_ = nullptr;
    ibv_cq *cq_ = nullptr;
    ibv_comp_channel *channel_ = nullptr;
    bool armed_ = false; // an arm was accepted once: events can exist and the descriptor is a real, non-blocking channel
    bool arm_failure_reported_ = false;
    ibv_qp *qp_ = nullptr;
    QpState qp_state_ = QpState::None;
    bool err_attempted_ = false, err_reported_ = false, err_final_tried_ = false;
    int err_rc_ = 0;
    std::vector<Region> regions_;
    NativeConnInfo info_;
    QueuePairCaps caps_;
    int gid_index_ = 0;
    std::string device_, description_;
    bool error_ = false;
};

class VerbsFactory final : public NativeFactory
{
public:
    explicit VerbsFactory(const VerbsCalls &calls) : calls_(calls) {}

    std::unique_ptr<NativeEndpoint> open(const NativeDeviceSelector &selector, const NativeQueueSizes &sizes, std::string &error) override
    {
        auto endpoint = std::make_unique<VerbsEndpoint>(calls_);
        if (!endpoint->open(selector, sizes, error)) return nullptr;
        return endpoint;
    }

private:
    VerbsCalls calls_;
};

} // namespace

const VerbsCalls &system_verbs_calls()
{
    // Wrappers, because several of these are inline functions or macros in the headers.
    static const VerbsCalls calls = {
        [](int *count) { return ibv_get_device_list(count); },
        [](ibv_device **list) { ibv_free_device_list(list); },
        [](ibv_device *d) -> const char * { return ibv_get_device_name(d); },
        [](ibv_device *d) { return ibv_open_device(d); },
        [](ibv_context *c) { return ibv_close_device(c); },
        [](ibv_context *c, std::uint8_t port, ibv_port_attr *attr) { return ibv_query_port(c, port, attr); },
        [](ibv_context *c, std::uint8_t port, int index, ibv_gid *gid) { return ibv_query_gid(c, port, index, gid); },
        [](ibv_context *c) { return ibv_alloc_pd(c); },
        [](ibv_pd *pd) { return ibv_dealloc_pd(pd); },
        [](ibv_pd *pd, void *base, std::size_t bytes) { return ibv_reg_mr(pd, base, bytes, IBV_ACCESS_LOCAL_WRITE); },
        [](ibv_mr *mr) { return ibv_dereg_mr(mr); },
        [](ibv_context *c, int entries) { return ibv_create_cq(c, entries, nullptr, nullptr, 0); },
        [](ibv_cq *cq) { return ibv_destroy_cq(cq); },
        [](ibv_pd *pd, ibv_qp_init_attr *attr) { return ibv_create_qp(pd, attr); },
        [](ibv_qp *qp) { return ibv_destroy_qp(qp); },
        [](ibv_qp *qp, ibv_qp_attr *attr, int mask) { return ibv_modify_qp(qp, attr, mask); },
        [](ibv_qp *qp, ibv_send_wr *wr, ibv_send_wr **bad) { return ibv_post_send(qp, wr, bad); },
        [](ibv_qp *qp, ibv_recv_wr *wr, ibv_recv_wr **bad) { return ibv_post_recv(qp, wr, bad); },
        [](ibv_cq *cq, int count, ibv_wc *wc) { return ibv_poll_cq(cq, count, wc); },
        [](ibv_context *c) { return ibv_create_comp_channel(c); },
        [](ibv_comp_channel *ch) { return ibv_destroy_comp_channel(ch); },
        [](ibv_context *c, int entries, ibv_comp_channel *ch) { return ibv_create_cq(c, entries, nullptr, ch, 0); },
        [](ibv_cq *cq, int solicited_only) { return ibv_req_notify_cq(cq, solicited_only); },
        [](ibv_comp_channel *ch, ibv_cq **cq, void **ctx) { return ibv_get_cq_event(ch, cq, ctx); },
        [](ibv_cq *cq, unsigned int n) { ibv_ack_cq_events(cq, n); },
    };
    return calls;
}

std::shared_ptr<NativeFactory> make_verbs_factory(const VerbsCalls &calls) { return std::make_shared<VerbsFactory>(calls); }

} // namespace boltccl::detail::verbs
