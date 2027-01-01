#include "vproto_wire.hpp"

namespace tbccl::experimental::vproto
{
namespace
{
void put32(std::uint8_t *o, std::uint32_t v) noexcept
{
    o[0] = static_cast<std::uint8_t>(v >> 24);
    o[1] = static_cast<std::uint8_t>(v >> 16);
    o[2] = static_cast<std::uint8_t>(v >> 8);
    o[3] = static_cast<std::uint8_t>(v);
}
std::uint32_t get32(const std::uint8_t *i) noexcept
{
    return (std::uint32_t(i[0]) << 24) | (std::uint32_t(i[1]) << 16) | (std::uint32_t(i[2]) << 8) | std::uint32_t(i[3]);
}
} // namespace

void encode_header(const Header &h, std::uint8_t *o) noexcept
{
    put32(o, kWireMagic);
    o[4] = kWireVersion;
    o[5] = static_cast<std::uint8_t>(h.type);
    o[6] = static_cast<std::uint8_t>(h.channel >> 8);
    o[7] = static_cast<std::uint8_t>(h.channel);
    put32(o + 8, h.seq);
    put32(o + 12, h.credits);
    put32(o + 16, h.msg_id);
    put32(o + 20, h.offset);
    put32(o + 24, h.total);
    put32(o + 28, h.payload_len);
}

bool decode_header(const std::uint8_t *in, std::size_t bytes, Header &h, std::string &why)
{
    if (bytes < kHeaderBytes)
    {
        why = "short message";
        return false;
    }
    if (get32(in) != kWireMagic)
    {
        why = "bad magic";
        return false;
    }
    if (in[4] != kWireVersion)
    {
        why = "bad version";
        return false;
    }
    if (in[5] < 1 || in[5] > 6)
    {
        why = "unknown type";
        return false;
    }
    h.type = static_cast<MsgType>(in[5]);
    h.channel = static_cast<std::uint16_t>((in[6] << 8) | in[7]);
    h.seq = get32(in + 8);
    h.credits = get32(in + 12);
    h.msg_id = get32(in + 16);
    h.offset = get32(in + 20);
    h.total = get32(in + 24);
    h.payload_len = get32(in + 28);
    if (h.payload_len != bytes - kHeaderBytes)
    {
        why = "payload length does not match message size";
        return false;
    }
    switch (h.type)
    {
    case MsgType::Data:
        if (std::uint64_t(h.offset) + h.payload_len > h.total)
        {
            why = "segment exceeds message length";
            return false;
        }
        break;
    case MsgType::Ready:
        if (h.payload_len != 0 || h.offset != 0)
        {
            why = "malformed Ready";
            return false;
        }
        break;
    case MsgType::Credit:
    case MsgType::Heartbeat:
    case MsgType::Goodbye:
        if (h.payload_len != 0 || h.offset != 0 || h.total != 0 || h.msg_id != 0)
        {
            why = "non-zero fields in a control message";
            return false;
        }
        break;
    case MsgType::Abort:
        if (h.payload_len > kMaxAbortText || h.offset != 0 || h.total != 0)
        {
            why = "malformed Abort";
            return false;
        }
        break;
    }
    return true;
}

} // namespace tbccl::experimental::vproto
