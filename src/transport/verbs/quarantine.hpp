#pragma once
// The Linux driver's path quarantine, as far as it can be ESTABLISHED. A refusal with EIO from queue-pair creation (or RESET to INIT) means a quarantined path only when the
// driver itself says so: its read-only `isolation` attribute reports a non-zero `uncertain` mask or `tainted`. Any other EIO stays an unexplained failure and is never labelled.
#include <cstdint>
#include <fstream>
#include <cstring>
#include <string>

namespace boltccl::detail::verbs
{

// The text a quarantine reason starts with. It travels in the bootstrap record (87 characters) and the peer's rank recognises it, so it comes FIRST and the whole reason stays short.
inline constexpr const char *kQuarantineReasonPrefix = "path quarantined: ";
inline constexpr const char *kIsolationAttribute = "isolation";

inline bool reason_names_quarantine(const std::string &reason) { return reason.find(kQuarantineReasonPrefix) != std::string::npos; }

struct IsolationState
{
    std::uint32_t uncertain = 0, tainted = 0;
};

// Reads the number that follows `key=` in `text`; false when absent or not a plain decimal.
inline bool isolation_field(const std::string &text, const char *key, std::uint32_t &out)
{
    const std::string k = std::string(key) + "=";
    std::size_t at = 0;
    for (;;)
    {
        at = text.find(k, at);
        if (at == std::string::npos) return false;
        if (at == 0 || text[at - 1] == ' ') break; // a whole key, not the tail of another one
        at += k.size();
    }
    at += k.size();
    std::uint64_t v = 0;
    std::size_t digits = 0;
    while (at < text.size() && text[at] >= '0' && text[at] <= '9' && digits < 10)
    {
        v = v * 10 + static_cast<std::uint64_t>(text[at] - '0');
        ++at;
        ++digits;
    }
    if (digits == 0 || (at < text.size() && text[at] != ' ' && text[at] != '\n')) return false;
    if (v > 0xffffffffu) return false;
    out = static_cast<std::uint32_t>(v);
    return true;
}

// Reads <root>/<device>/isolation (`uncertain=<mask> tainted=<0|1> ...`). False when the attribute is missing (a driver without the isolation policy), unreadable or malformed.
inline bool read_isolation(const std::string &sysfs_root, const std::string &device, IsolationState &out)
{
    if (device.empty() || device.find('/') != std::string::npos || device == "." || device == "..") return false;
    std::ifstream in(sysfs_root + "/" + device + "/" + kIsolationAttribute);
    if (!in) return false;
    std::string text;
    char c;
    while (text.size() < 512 && in.get(c)) text.push_back(c);
    if (in.bad()) return false;
    IsolationState s;
    if (!isolation_field(text, "uncertain", s.uncertain) || !isolation_field(text, "tainted", s.tainted)) return false;
    out = s;
    return true;
}

// Empty unless the driver reports the path quarantined. `step` names the refused call.
inline std::string quarantine_reason(const std::string &sysfs_root, const std::string &device, const char *step)
{
    IsolationState s;
    if (!read_isolation(sysfs_root, device, s) || (s.uncertain == 0 && s.tainted == 0)) return {};
    return std::string(kQuarantineReasonPrefix) + step + " refused (isolation uncertain=" + std::to_string(s.uncertain) + " tainted=" + std::to_string(s.tainted) + ")";
}

// The line a rank prints when it uses TCP although both ranks offered native transport. Shown without BOLTCCL_PROFILE_REPORT. It is a statement about initial selection only: a
// transport is never switched after communication has begun. A quarantine is named only when the reason says so.
// The reason text of an endpoint that found no Verbs device at all (an ordinary TCP-only host: nothing to attempt). The adapter produces it, the fallback decision reads its prefix.
inline constexpr const char *kNoDeviceReason = "no Verbs device";
inline bool reason_is_own_no_device(const std::string &reason) { return reason.compare(0, std::strlen(kNoDeviceReason), kNoDeviceReason) == 0; } // a peer's reason carries "rank N: " first

inline std::string native_fallback_notice(std::size_t rank, std::size_t peer, const std::string &declined)
{
    const std::string head = "boltccl: rank " + std::to_string(rank) + " uses TCP with rank " + std::to_string(peer);
    if (reason_names_quarantine(declined))
        return "boltccl: WARNING: rank " + std::to_string(rank) + " uses TCP with rank " + std::to_string(peer) + " because the Linux Thunderbolt RDMA path is quarantined after an uncertain connection loss (" + declined +
               "). TCP between these ranks works only over a route that does not depend on the Thunderbolt interface (the management LAN) while the DMA transport is armed. Recovery: stop every native application on both hosts, "
               "tear the transport down with confirmation and arm it again (a detach and attach alone does not clear it); see docs/guides/native-verbs.md, section Recovery. Native is not retried for this communicator.";
    return head + " although native transport was available or attempted on this rank, because it could not be selected: " + declined + ". To use native, correct that cause on the rank(s) concerned and create the communicator again; to run on TCP deliberately and without this notice, set BOLTCCL_TRANSPORT=tcp on both ranks. Native is not retried for this communicator.";
}

} // namespace boltccl::detail::verbs
