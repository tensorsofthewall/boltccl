#pragma once

// Experimental message format of the prototype Verbs protocol ("vproto" version 1). Every integer is big endian; a message is one UC
// SEND of a 32-byte header followed by at most (slot_bytes - 32) payload bytes. Never sent as a struct.
//
//   0  u32 magic 'TBVP'      4  u8 version      5  u8 type       6  u16 channel
//   8  u32 seq               12 u32 credits     16 u32 msg_id    20 u32 offset (Data)
//   24 u32 total (Data message length / Ready capacity)          28 u32 payload_len
//
// seq numbers every message of one direction of one QP consecutively; UC may lose a message silently, so a gap is a fatal protocol error.
// credits returns receive slots to the peer (piggybacked on every message).

#include <cstddef>
#include <cstdint>
#include <string>

namespace tbccl::experimental::vproto
{

constexpr std::uint32_t kWireMagic = 0x54425650u;
constexpr std::uint8_t kWireVersion = 1;
constexpr std::size_t kHeaderBytes = 32;
constexpr std::size_t kMaxAbortText = 200;

enum class MsgType : std::uint8_t
{
    Data = 1,      // one segment of one logical message (consumes a data credit)
    Ready = 2,     // receiver has posted a buffer of `total` bytes for the next message of the channel (consumes a data credit)
    Credit = 3,    // credit return only; uses a control slot, never a data credit
    Heartbeat = 4, // liveness; consumes a data credit
    Abort = 5,     // best effort failure notice: msg_id = error code, payload = text; control slot
    Goodbye = 6,   // orderly close; control slot
};

inline bool is_data_class(MsgType t) { return t == MsgType::Data || t == MsgType::Ready || t == MsgType::Heartbeat; }

struct Header
{
    MsgType type = MsgType::Credit;
    std::uint16_t channel = 0;
    std::uint32_t seq = 0;
    std::uint32_t credits = 0;
    std::uint32_t msg_id = 0;
    std::uint32_t offset = 0;
    std::uint32_t total = 0;
    std::uint32_t payload_len = 0;
};

void encode_header(const Header &h, std::uint8_t *out) noexcept;
// Validates magic, version, type, field consistency and that payload_len matches the received byte count. Never reads past `bytes`.
bool decode_header(const std::uint8_t *in, std::size_t bytes, Header &out, std::string &why);

} // namespace tbccl::experimental::vproto
