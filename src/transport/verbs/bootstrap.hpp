#pragma once

// The native bootstrap protocol, version 2 (version 1 had a zero reserved word; version 2 carries the slot-size provenance flag in it, so a version 1 peer refuses by version and never meets a nonzero reserved field): how two ranks agree on using a Verbs link and connect it. It runs on its own TCP connection
// (opened only after both capability records advertised native support), so it never enters a wire-protocol-4 control or data stream.
//
// Both ends do the same: send OFFER, read OFFER, decide; move the queue pair to RTS and post every receive; send READY, read READY,
// decide. A refusal (a side that cannot use native transport, or incompatible parameters) is seen by both and gives a coordinated TCP
// fallback only when both are in auto mode. An I/O error, a timeout or a malformed record always fails.

#include "native_config.hpp"

#include <boltccl/rank_directory.hpp>
#include <boltccl/transport.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace boltccl::detail::verbs
{

constexpr std::uint32_t kBootstrapMagic = 0x54424e42u; // "TBNB"
constexpr std::uint32_t kBootstrapVersion = 2;
constexpr std::uint32_t kBootstrapFlagSlotDefaulted = 1u; // the slot size in this record came from the shipped default profile, not from the user
constexpr std::size_t kBootstrapRecordBytes = 192;
constexpr std::size_t kBootstrapReasonBytes = 88;

enum class BootstrapType : std::uint32_t
{
    Offer = 1,
    Ready = 2,
};

// Big endian, fixed width. magic, version, type, mode and ok keep their offsets in every version.
struct BootstrapRecord
{
    std::uint32_t version = kBootstrapVersion;
    BootstrapType type = BootstrapType::Offer;
    TransportMode mode = TransportMode::Auto;
    bool ok = false;
    std::uint32_t rank = 0, world_size = 0;
    LinkParams link;
    NativeConnInfo conn;
    std::uint32_t heartbeat_ms = 0, peer_timeout_ms = 0;
    bool slot_defaulted = false; // kBootstrapFlagSlotDefaulted
    CommunicatorId communicator_id;
    std::string reason; // why ok is false; truncated on the wire
};

void encode_bootstrap(const BootstrapRecord &record, std::uint8_t *out) noexcept;
// False (with `why`) for a record that is not this protocol or is malformed. Of another version only the fixed header is read.
bool decode_bootstrap(const std::uint8_t *in, BootstrapRecord &out, std::string &why);

class NativePeerSession;
struct SessionHooks;

struct BootstrapContext
{
    std::size_t rank = 0;
    std::size_t peer = 0;
    std::size_t world_size = 0;
    CommunicatorId communicator_id;
};

// Runs the protocol on `connection`, whose I/O timeout the caller has set. Returns the connected session, or null for a coordinated TCP
// fallback (with `declined` saying why). Throws boltccl::Error otherwise.
// With `hooks`, the session is a shared one (a hub): it reports through them instead of through set_failure_handler(). The link then comes
// from `setup.link` as it is: the caller sets its channel count and link version.
std::unique_ptr<NativePeerSession> negotiate_native(
    Connection &connection, const BootstrapContext &context, const NativeSetup &setup, std::string &declined,
    const SessionHooks *hooks = nullptr);

} // namespace boltccl::detail::verbs
