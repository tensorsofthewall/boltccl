#include "link_wire.hpp"

namespace boltccl::detail::verbs
{
namespace
{
void put32(std::uint8_t *o, std::uint32_t v) noexcept
{
    for (int i = 0; i < 4; ++i) o[i] = static_cast<std::uint8_t>(v >> (24 - 8 * i));
}
void put64(std::uint8_t *o, std::uint64_t v) noexcept
{
    for (int i = 0; i < 8; ++i) o[i] = static_cast<std::uint8_t>(v >> (56 - 8 * i));
}
std::uint32_t get32(const std::uint8_t *i) noexcept
{
    std::uint32_t v = 0;
    for (int k = 0; k < 4; ++k) v = (v << 8) | i[k];
    return v;
}
std::uint64_t get64(const std::uint8_t *i) noexcept
{
    std::uint64_t v = 0;
    for (int k = 0; k < 8; ++k) v = (v << 8) | i[k];
    return v;
}
} // namespace

void encode_link_header(const LinkHeader &h, std::uint8_t *o, std::uint8_t version) noexcept
{
    put32(o, kLinkMagic);
    o[4] = version;
    o[5] = static_cast<std::uint8_t>(h.type);
    o[6] = static_cast<std::uint8_t>(h.channel >> 8);
    o[7] = static_cast<std::uint8_t>(h.channel);
    put32(o + 8, h.seq);
    put32(o + 12, h.data_ret);
    put32(o + 16, h.ctl_ack);
    put32(o + 20, h.payload_len);
    put64(o + 24, h.value);
}

bool decode_link_header(const std::uint8_t *in, std::size_t bytes, LinkHeader &h, std::string &why, std::size_t slot_bytes, std::uint8_t version)
{
    if (bytes < kLinkHeaderBytes)
    {
        why = "short message";
        return false;
    }
    if (get32(in) != kLinkMagic)
    {
        why = "bad magic";
        return false;
    }
    if (in[4] != version)
    {
        why = "bad link version";
        return false;
    }
    if (in[5] < 1 || in[5] > (version >= kLinkVersionLeased ? 7 : 6))
    {
        why = "unknown message type";
        return false;
    }
    h.type = static_cast<MsgType>(in[5]);
    h.channel = static_cast<std::uint16_t>((in[6] << 8) | in[7]);
    h.seq = get32(in + 8);
    h.data_ret = get32(in + 12);
    h.ctl_ack = get32(in + 16);
    h.payload_len = get32(in + 20);
    h.value = get64(in + 24);
    if (slot_bytes != kLinkSlotBytes)
    {
        if (bytes != slot_bytes || h.payload_len > slot_bytes - kLinkHeaderBytes)
        {
            why = "message does not have the slot size";
            return false;
        }
    }
    else if (h.payload_len != bytes - kLinkHeaderBytes)
    {
        why = "payload length does not match the message size";
        return false;
    }
    switch (h.type)
    {
    case MsgType::Data:
        if (h.payload_len == 0 || h.payload_len > slot_bytes - kLinkHeaderBytes)
        {
            why = "data segment with an invalid length";
            return false;
        }
        break;
    case MsgType::Window:
        if (h.payload_len != 0)
        {
            why = "Window with a payload";
            return false;
        }
        break;
    case MsgType::Credit:
    case MsgType::Heartbeat:
    case MsgType::Goodbye:
        if (h.payload_len != 0 || h.value != 0 || h.channel != 0)
        {
            why = "non-zero fields in a control message";
            return false;
        }
        break;
    case MsgType::Abort:
        if (h.payload_len > kMaxAbortText || h.channel != 0)
        {
            why = "malformed Abort";
            return false;
        }
        break;
    case MsgType::LeaseCtl:
        if (h.payload_len == 0 || h.payload_len % kLeaseCtlEntryBytes != 0 || h.payload_len > kMaxLeaseCtlEntries * kLeaseCtlEntryBytes ||
            h.value != 0 || h.channel != 0)
        {
            why = "malformed LeaseCtl";
            return false;
        }
        break;
    }
    return true;
}

void encode_lease_ctl(const LeaseCtlEntry *entries, std::size_t n, std::uint8_t *out) noexcept
{
    for (std::size_t i = 0; i < n; ++i)
    {
        out[4 * i] = static_cast<std::uint8_t>(entries[i].channel >> 8);
        out[4 * i + 1] = static_cast<std::uint8_t>(entries[i].channel);
        out[4 * i + 2] = static_cast<std::uint8_t>(entries[i].kind);
        out[4 * i + 3] = entries[i].code;
    }
}

bool decode_lease_ctl(const std::uint8_t *in, std::size_t bytes, std::vector<LeaseCtlEntry> &out, std::string &why)
{
    out.clear();
    if (bytes == 0 || bytes % kLeaseCtlEntryBytes != 0 || bytes > kMaxLeaseCtlEntries * kLeaseCtlEntryBytes)
    {
        why = "LeaseCtl payload has an invalid length";
        return false;
    }
    for (std::size_t i = 0; i < bytes / kLeaseCtlEntryBytes; ++i)
    {
        LeaseCtlEntry e;
        e.channel = static_cast<std::uint16_t>((in[4 * i] << 8) | in[4 * i + 1]);
        if (in[4 * i + 2] != 1 && in[4 * i + 2] != 2)
        {
            why = "LeaseCtl entry of unknown kind";
            return false;
        }
        e.kind = static_cast<LeaseCtlKind>(in[4 * i + 2]);
        e.code = in[4 * i + 3];
        out.push_back(e);
    }
    return true;
}

} // namespace boltccl::detail::verbs
