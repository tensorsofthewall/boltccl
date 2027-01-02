#pragma once

// VerbsLink wire format ("link protocol" version 1). It is versioned independently of the BoltCCL wire protocol (4), the C ABI (2) and the
// native bootstrap record. Big endian, never a struct on the wire. One UC SEND = 32-byte header + at most (slot - 32) payload bytes.
//
// The slot size S is agreed at bootstrap. At S = 4096 (default) a SEND is exactly header + payload. Above that, every SEND has length S
// (the provider takes a message only into a receive of the same number of 4 KiB frames) and payload_len says how much of it counts.
//
//   0 u32 magic 'TBVL'   4 u8 link version   5 u8 type   6 u16 channel
//   8 u32 seq            12 u32 data_ret     16 u32 ctl_ack   20 u32 payload_len   24 u64 value
//
// seq counts every message of this direction; data_ret is the cumulative number of data-class messages (Data, Window) this side has
// processed AND re-posted; ctl_ack the cumulative number of control-class messages (Credit, Heartbeat, Abort, Goodbye) processed. All
// counters are cumulative and wrap at 2^32, so every update is idempotent and a lost update is repaired by the next message.
// value: Data = byte offset in the channel's stream; Window = cumulative bytes the receiver has made room for; Abort = error code.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace boltccl::detail::verbs
{

constexpr std::uint32_t kLinkMagic = 0x5442564cu;
constexpr std::uint8_t kLinkVersion = 1;
// Link protocol version 2 ("leased channels"): used only by a hub link, negotiated by the native bootstrap only between peers that both
// advertised the multi-communicator marker. It adds MsgType::LeaseCtl and nothing else; a version 1 link never carries or accepts it, and
// the bytes of every version 1 message are unchanged.
constexpr std::uint8_t kLinkVersionLeased = 2;
constexpr std::size_t kLinkHeaderBytes = 32;
constexpr std::size_t kLinkSlotBytes = 4096;                                    // default slot size
constexpr std::size_t kLinkMaxPayload = kLinkSlotBytes - kLinkHeaderBytes;      // at the default slot size
constexpr bool link_slot_bytes_allowed(std::size_t s) noexcept { return s == 4096 || s == 16384 || s == 65536 || s == 131072; }
constexpr std::size_t kMaxAbortText = 200;
// LeaseCtl payload: up to kMaxLeaseCtlEntries entries of 4 bytes (u16 channel, u8 kind, u8 code).
constexpr std::size_t kLeaseCtlEntryBytes = 4;
constexpr std::size_t kMaxLeaseCtlEntries = 64;

enum class MsgType : std::uint8_t
{
    Data = 1,
    Window = 2,
    Credit = 3,
    Heartbeat = 4,
    Abort = 5,
    Goodbye = 6,
    LeaseCtl = 7, // link version 2 only: channel-scoped Goodbye and Abort, coalesced (control class, value 0, channel 0)
};

enum class LeaseCtlKind : std::uint8_t
{
    Goodbye = 1, // the sender closed its end of the channel cleanly; nothing more follows on it
    Abort = 2,   // the sender aborted the channel (code = LinkErr); nothing more follows on it
};

struct LeaseCtlEntry
{
    std::uint16_t channel = 0;
    LeaseCtlKind kind = LeaseCtlKind::Goodbye;
    std::uint8_t code = 0;
};
void encode_lease_ctl(const LeaseCtlEntry *entries, std::size_t n, std::uint8_t *out) noexcept; // n * kLeaseCtlEntryBytes bytes
bool decode_lease_ctl(const std::uint8_t *in, std::size_t bytes, std::vector<LeaseCtlEntry> &out, std::string &why);

inline bool is_data_class(MsgType t) noexcept { return t == MsgType::Data || t == MsgType::Window; }

struct LinkHeader
{
    MsgType type = MsgType::Credit;
    std::uint16_t channel = 0;
    std::uint32_t seq = 0;
    std::uint32_t data_ret = 0;
    std::uint32_t ctl_ack = 0;
    std::uint32_t payload_len = 0;
    std::uint64_t value = 0;
};

void encode_link_header(const LinkHeader &h, std::uint8_t *out, std::uint8_t version = kLinkVersion) noexcept;
// Validates magic, version, type, per-type field rules and the length rule of the slot size: at 4096 payload_len equals the received size
// minus the header; above, the received size is the slot size and payload_len fits in it.
bool decode_link_header(const std::uint8_t *in, std::size_t bytes, LinkHeader &out, std::string &why,
                        std::size_t slot_bytes = kLinkSlotBytes, std::uint8_t version = kLinkVersion);

} // namespace boltccl::detail::verbs
