#include "hub_wire.hpp"

#include <algorithm>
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
constexpr std::size_t kInstanceOffset = 40, kCreatorOffset = 56, kReasonOffset = 72;
static_assert(kReasonOffset + kHubReasonBytes == kHubRecordBytes, "record layout");
} // namespace

void encode_hub_record(const HubRecord &r, std::uint8_t *out) noexcept
{
    std::memset(out, 0, kHubRecordBytes);
    const std::uint32_t words[] = {kHubMagic, r.version, static_cast<std::uint32_t>(r.kind), r.mode, r.link_version, r.channels,
        static_cast<std::uint32_t>(r.verdict), r.pair, r.ok ? 1u : 0u, 0u};
    for (std::size_t i = 0; i < sizeof words / sizeof words[0]; ++i) put32(out + 4 * i, words[i]);
    std::memcpy(out + kInstanceOffset, r.instance.data(), r.instance.size());
    std::memcpy(out + kCreatorOffset, r.creator.bytes().data(), CommunicatorId::kBytes);
    std::memcpy(out + kReasonOffset, r.reason.data(), std::min(r.reason.size(), kHubReasonBytes - 1));
}

bool decode_hub_record(const std::uint8_t *in, HubRecord &out, std::string &why)
{
    auto bad = [&why](const char *text) {
        why = text;
        return false;
    };
    if (get32(in) != kHubMagic) return bad("not a native hub record");
    HubRecord r;
    r.version = get32(in + 4);
    if (r.version != kHubRecordVersion) return bad("native hub record version differs");
    const std::uint32_t kind = get32(in + 8), verdict = get32(in + 24), ok = get32(in + 32);
    if (kind < 1 || kind > 5) return bad("unknown native hub record kind");
    if (verdict > 3) return bad("invalid native hub verdict");
    if (ok > 1) return bad("invalid native hub status");
    if (get32(in + 36) != 0) return bad("reserved field of a native hub record is not zero");
    r.kind = static_cast<HubRecordKind>(kind);
    r.mode = get32(in + 12);
    r.link_version = get32(in + 16);
    r.channels = get32(in + 20);
    r.verdict = static_cast<HubVerdict>(verdict);
    r.pair = get32(in + 28);
    r.ok = ok == 1;
    std::memcpy(r.instance.data(), in + kInstanceOffset, r.instance.size());
    std::array<std::uint8_t, CommunicatorId::kBytes> id{};
    std::memcpy(id.data(), in + kCreatorOffset, id.size());
    r.creator = CommunicatorId(id);
    const char *text = reinterpret_cast<const char *>(in + kReasonOffset);
    r.reason.assign(text, strnlen(text, kHubReasonBytes));
    // Reasons are shown to people: keep them printable.
    for (char &c : r.reason)
        if (static_cast<unsigned char>(c) < 0x20 || static_cast<unsigned char>(c) > 0x7e) c = '?';
    out = r;
    return true;
}

} // namespace boltccl::detail::verbs
