#include "bootstrap.hpp"

#include "peer_session.hpp"
#include "ring_admission.hpp"

#include <boltccl/error.hpp>

#include <cstring>

namespace boltccl::detail::verbs
{
namespace
{

void put32(std::uint8_t *p, std::uint32_t v)
{
    p[0] = static_cast<std::uint8_t>(v >> 24);
    p[1] = static_cast<std::uint8_t>(v >> 16);
    p[2] = static_cast<std::uint8_t>(v >> 8);
    p[3] = static_cast<std::uint8_t>(v);
}

std::uint32_t get32(const std::uint8_t *p)
{
    return (std::uint32_t(p[0]) << 24) | (std::uint32_t(p[1]) << 16) | (std::uint32_t(p[2]) << 8) | std::uint32_t(p[3]);
}

} // namespace

void encode_bootstrap(const BootstrapRecord &r, std::uint8_t *out) noexcept
{
    std::memset(out, 0, kBootstrapRecordBytes);
    const std::uint32_t words[] = {kBootstrapMagic, r.version, static_cast<std::uint32_t>(r.type), static_cast<std::uint32_t>(r.mode),
        r.ok ? 1u : 0u, r.rank, r.world_size, r.link.link_version, r.link.channels, r.link.slot_bytes, r.link.recv_data_slots,
        r.link.recv_ctl_slots, r.conn.qpn, r.conn.lid, r.conn.psn, r.heartbeat_ms, r.peer_timeout_ms, r.slot_defaulted ? kBootstrapFlagSlotDefaulted : 0u};
    for (std::size_t i = 0; i < sizeof words / sizeof words[0]; ++i) put32(out + 4 * i, words[i]);
    std::memcpy(out + 72, r.communicator_id.bytes().data(), CommunicatorId::kBytes);
    std::memcpy(out + 88, r.conn.gid.data(), r.conn.gid.size());
    std::memcpy(out + 104, r.reason.data(), std::min(r.reason.size(), kBootstrapReasonBytes - 1));
}

bool decode_bootstrap(const std::uint8_t *in, BootstrapRecord &out, std::string &why)
{
    auto bad = [&why](const char *text) {
        why = text;
        return false;
    };
    if (get32(in) != kBootstrapMagic) return bad("not a native bootstrap record");
    BootstrapRecord r;
    r.version = get32(in + 4);
    const std::uint32_t type = get32(in + 8), mode = get32(in + 12), ok = get32(in + 16);
    if (type != 1 && type != 2) return bad("unknown record type");
    if (mode != static_cast<std::uint32_t>(TransportMode::Auto) && mode != static_cast<std::uint32_t>(TransportMode::Native))
        return bad("invalid transport mode");
    if (ok > 1) return bad("invalid status");
    r.type = static_cast<BootstrapType>(type);
    r.mode = static_cast<TransportMode>(mode);
    r.ok = ok == 1;
    if (r.version != kBootstrapVersion)
    {
        out = r;
        return true;
    }
    r.rank = get32(in + 20);
    r.world_size = get32(in + 24);
    r.link.link_version = get32(in + 28);
    const std::uint32_t channels = get32(in + 32);
    if (channels > 0xffff) return bad("invalid channel count");
    r.link.channels = static_cast<std::uint16_t>(channels);
    r.link.slot_bytes = get32(in + 36);
    r.link.recv_data_slots = get32(in + 40);
    r.link.recv_ctl_slots = get32(in + 44);
    if (r.link.recv_data_slots > 4096 || r.link.recv_ctl_slots > 4096) return bad("implausible receive slot count");
    r.conn.qpn = get32(in + 48);
    r.conn.lid = get32(in + 52);
    r.conn.psn = get32(in + 56);
    r.heartbeat_ms = get32(in + 60);
    r.peer_timeout_ms = get32(in + 64);
    const std::uint32_t flags = get32(in + 68);
    if ((flags & ~kBootstrapFlagSlotDefaulted) != 0) return bad("reserved flags are not zero");
    r.slot_defaulted = (flags & kBootstrapFlagSlotDefaulted) != 0;
    std::array<std::uint8_t, CommunicatorId::kBytes> id{};
    std::memcpy(id.data(), in + 72, id.size());
    r.communicator_id = CommunicatorId(id);
    std::memcpy(r.conn.gid.data(), in + 88, r.conn.gid.size());
    const char *text = reinterpret_cast<const char *>(in + 104);
    r.reason.assign(text, strnlen(text, kBootstrapReasonBytes));
    out = r;
    return true;
}

std::unique_ptr<NativePeerSession> negotiate_native(
    Connection &connection, const BootstrapContext &context, const NativeSetup &setup, std::string &declined, const SessionHooks *hooks)
{
    const std::string who = "rank " + std::to_string(context.peer);
    auto hard = [&who](const std::string &stage, const std::string &why) {
        return boltccl::Error(boltccl::ErrorCode::TransportError, "transport_error: native bootstrap with " + who + " failed at " + stage + ": " + why);
    };
    auto exchange = [&](const BootstrapRecord &mine) {
        std::uint8_t out[kBootstrapRecordBytes], in[kBootstrapRecordBytes];
        const char *stage = mine.type == BootstrapType::Offer ? "OFFER" : "READY";
        encode_bootstrap(mine, out);
        try
        {
            connection.send(out, sizeof out);
            connection.recv(in, sizeof in);
        }
        catch (const std::exception &e)
        {
            throw hard(stage, e.what());
        }
        BootstrapRecord theirs;
        std::string why;
        if (!decode_bootstrap(in, theirs, why)) throw hard(stage, why);
        if (theirs.type != mine.type) throw hard(stage, "record out of sequence");
        return theirs;
    };

    const LinkConfig &config = setup.link;
    std::unique_ptr<NativeEndpoint> endpoint;
    BootstrapRecord mine;
    mine.mode = setup.mode;
    mine.rank = static_cast<std::uint32_t>(context.rank);
    mine.world_size = static_cast<std::uint32_t>(context.world_size);
    mine.communicator_id = context.communicator_id;
    mine.link = local_link_params(config);
    mine.slot_defaulted = setup.slot_bytes_defaulted;
    mine.heartbeat_ms = static_cast<std::uint32_t>(config.heartbeat_interval_ms);
    mine.peer_timeout_ms = static_cast<std::uint32_t>(config.failure_threshold_ms);
    if (!setup.factory)
        mine.reason = "this build has no native Verbs support";
    else
    {
        const bool events = config.idle_policy == LinkConfig::IdlePolicy::Events;
        endpoint = setup.factory->open(setup.device, {config.send_slots, config.recv_data_slots + config.recv_ctl_slots, events, config.slot_bytes}, mine.reason);
        if (endpoint && events && endpoint->qp().event_fd() < 0)
        {
            mine.reason = "the idle policy Events (3) needs completion events, which this endpoint does not provide";
            endpoint.reset();
        }
        // Slots above one frame need a receive ring that holds a full window of frames (ring_admission.hpp). Refused before any receive is posted and before any credit is
        // advertised; credits and slot size are never reduced to fit.
        if (endpoint)
        {
            const std::string ring = rx_ring_refusal(config.slot_bytes, config.recv_data_slots + config.recv_ctl_slots, endpoint->qp().caps().rx_ring_descriptors);
            if (!ring.empty())
            {
                mine.reason = ring;
                endpoint.reset();
            }
        }
    }
    if (endpoint)
    {
        mine.ok = true;
        mine.conn = endpoint->local_info();
    }

    const BootstrapRecord theirs = exchange(mine);
    const bool both_auto = mine.mode == TransportMode::Auto && theirs.mode == TransportMode::Auto;
    auto refuse = [&](const std::string &why) -> std::unique_ptr<NativePeerSession> {
        // BCCL-7R: a rank that configured a multi-frame slot size (either side's record says so) never changes transport quietly: any refusal, whatever its cause (the ring admission, a
        // slot size that differs between the ranks, a device that cannot be opened, a version or heartbeat mismatch), is an explicit error in Auto mode as well. The decision reads the
        // slot sizes of the two bootstrap records, never the text of a reason. Both ranks must run this build for the error to appear on both.
        // A slot size that came from the shipped default profile (the record's flag) is not a deliberate request: when it cannot be met, both ranks leave for TCP at initial selection.
        const bool multi_frame = (mine.link.slot_bytes > kRxRingFrameBytes && !mine.slot_defaulted) || (theirs.link.slot_bytes > kRxRingFrameBytes && !theirs.slot_defaulted);
        if (!both_auto || multi_frame)
            throw boltccl::Error(boltccl::ErrorCode::Unsupported, "unsupported: native transport with " + who + " is not possible: " + why +
                (multi_frame ? " [a slot size above 4096 (BOLTCCL_VERBS_SLOT_BYTES) requires native and a receive ring that holds its window: load the Linux driver with rx_ring=160 and run both ranks"
                               " with the same slot size on this build, or unset BOLTCCL_VERBS_SLOT_BYTES to use 4096-byte slots; TCP is never substituted for a configured slot size]"
                             : ""));
        declined = why;
        return nullptr;
    };
    if (theirs.version != mine.version) return refuse("bootstrap protocol version " + std::to_string(theirs.version) + " differs");
    if (theirs.rank != context.peer || theirs.world_size != context.world_size || theirs.communicator_id != context.communicator_id)
        throw hard("OFFER", "the peer identifies as another rank or communicator");
    if (!mine.ok) return refuse(mine.reason);
    if (!theirs.ok) return refuse(who + ": " + theirs.reason);
    // Every check is made in both directions, so both ranks reach the same answer.
    NegotiatedLink negotiated, reverse;
    std::string why;
    if (!negotiate_link(mine.link, theirs.link, negotiated, why) || !negotiate_link(theirs.link, mine.link, reverse, why)) return refuse(why);
    if (negotiated.channels < 2) return refuse("fewer than two link channels");
    if (std::uint64_t(theirs.heartbeat_ms) * 2 > mine.peer_timeout_ms || std::uint64_t(mine.heartbeat_ms) * 2 > theirs.peer_timeout_ms)
        return refuse("heartbeat interval and peer timeout of the two ranks are incompatible");

    BootstrapRecord ready = mine;
    ready.type = BootstrapType::Ready;
    ready.ok = false;
    ready.reason.clear();
    std::shared_ptr<VerbsLink> link;
    if (endpoint->connect(theirs.conn, ready.reason))
    {
        try
        {
            // The constructor posts every receive, so they are all in place before this side reports READY.
            link = std::make_shared<VerbsLink>(endpoint->qp(), endpoint->registry(), config, negotiated);
            ready.ok = true;
        }
        catch (const std::exception &e)
        {
            ready.reason = e.what();
        }
    }
    const BootstrapRecord peer_ready = exchange(ready);
    if (peer_ready.version != mine.version) throw hard("READY", "the protocol version changed");
    if (!ready.ok || !peer_ready.ok)
    {
        if (link)
        {
            // Abandoned after the receives were posted: the same teardown as any session (flush, drain, then release).
            link->fail_external("native setup abandoned");
            NativePeerSession(std::move(endpoint), std::move(link));
        }
        return refuse(!ready.ok ? ready.reason : who + ": " + peer_ready.reason);
    }
    if (hooks != nullptr) return std::make_unique<NativePeerSession>(std::move(endpoint), std::move(link), *hooks);
    return std::make_unique<NativePeerSession>(std::move(endpoint), std::move(link));
}

} // namespace boltccl::detail::verbs
