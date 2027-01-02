#pragma once

// The records two ranks exchange on their communicator's native-bootstrap connection to share one native link between several
// communicators (the hub). Only ranks that both advertised the multi-communicator capability marker ever send or read one, so a peer that
// does not know them never sees them, and neither the BoltCCL wire protocol (4) nor the native bootstrap record (version 1) changes.
//
// Fixed size, big endian, one record per message:
//   HELLO    both       instance id, link version and channel pool wanted, transport mode
//   DECISION low -> high   create a hub, join the one created by communicator `creator`, or refuse (with a reason)
//   ACK      high -> low   the high side agrees (or cannot, with a reason)
//   LEASE    low -> high   the channel pair this communicator may use (or no pair, with a reason)
//   CONFIRM  high -> low   the pair is open on the high side (or not, with a reason)
// "low" is the rank of the process whose instance id is smaller; it allocates channel pairs and decides who creates the hub.

#include <boltccl/rank_directory.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace boltccl::detail::verbs
{

constexpr std::uint32_t kHubMagic = 0x54424d48u; // "TBMH"
constexpr std::uint32_t kHubRecordVersion = 1;
constexpr std::size_t kHubRecordBytes = 160;
constexpr std::size_t kHubReasonBytes = 88;

using InstanceId = std::array<std::uint8_t, 16>;

enum class HubRecordKind : std::uint32_t
{
    Hello = 1,
    Decision = 2,
    Ack = 3,
    Lease = 4,
    Confirm = 5,
};

enum class HubVerdict : std::uint32_t
{
    None = 0,
    Create = 1,
    Join = 2,
    Refuse = 3,
};

struct HubRecord
{
    std::uint32_t version = kHubRecordVersion;
    HubRecordKind kind = HubRecordKind::Hello;
    std::uint32_t mode = 0;         // Hello: the TransportMode
    std::uint32_t link_version = 0; // Hello
    std::uint32_t channels = 0;     // Hello: channel pool wanted
    HubVerdict verdict = HubVerdict::None; // Decision
    std::uint32_t pair = 0;         // Lease: index of the channel pair (channels 2*pair and 2*pair+1)
    bool ok = false;                // Ack, Lease, Confirm
    InstanceId instance{};          // Hello
    CommunicatorId creator;         // Decision: the communicator that created the hub (Create: this one)
    std::string reason;             // why not ok / refused; truncated on the wire
};

void encode_hub_record(const HubRecord &record, std::uint8_t *out) noexcept; // kHubRecordBytes
// False (with `why`) for bytes that are not a record of this protocol, are malformed, or are of another version.
bool decode_hub_record(const std::uint8_t *in, HubRecord &out, std::string &why);

} // namespace boltccl::detail::verbs
