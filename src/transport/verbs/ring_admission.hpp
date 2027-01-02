#pragma once

// Receive-ring admission for slot sizes above one frame (BCCL-7I). A native message of S bytes arrives as ceil(S / 4096) frames, control messages included,
// and every frame needs a free descriptor in the receive ring of the Linux driver. With a full window of W messages in flight and no software progress
// at all, the ring must hold fpm * W frames; the driver posts one descriptor less than the ring size and the validated geometry keeps a reserve R on top:
//
//     required ring size = fpm * W + R + 1
//
// This is checked once, in negotiate_native, before anything is posted or advertised. A refusal never changes credits or slot size.
//
// Nothing here includes a vendor header: the code is shared by the Linux and the Apple builds, and on Apple endpoints (and the mock fabric) the
// ring is NOT_APPLICABLE and never checked.

#include <cstdint>
#include <fstream>
#include <string>

namespace boltccl::detail::verbs
{

// The ring size of an endpoint is one of three things: not applicable (no Linux receive ring: the Apple provider, the mock fabric), unknown (a Linux
// provider that does not publish it, or whose value cannot be read) or the number of descriptors. Unknown is never zero and never "applicable".
inline constexpr std::uint32_t kRxRingNotApplicable = 0xffffffffu;
inline constexpr std::uint32_t kRxRingUnknown = 0xfffffffeu;
inline constexpr bool rx_ring_is_number(std::uint32_t v) { return v < kRxRingUnknown; }

// Policy constant, in ONE place: the descriptors kept free beyond the frames of a full window. It equals the posted capacity of the original
// 32-descriptor ring (31) and is tied to the driver's validated ring sizes {32, 160} (driver: thunderbolt_dma parameter rx_ring, 16 KiB with a window
// of 32 needs 4 * 32 + 31 + 1 = 160). The driver refuses every other size, so 64 KiB (544) and 128 KiB (1056) are refused at both. The drift test
// (tests/verbs/ring_contract.txt, tools/check_ring_contract.py) pins these values against what the driver documents.
inline constexpr std::uint32_t kRxRingReserveFrames = 31;
inline constexpr std::uint32_t kRxRingFrameBytes = 4096;
inline constexpr std::uint32_t kRxRingValidatedSizes[] = {32, 160};
inline constexpr const char *kRxRingAttribute = "rx_ring_descriptors";
inline constexpr const char *kInfinibandSysfsRoot = "/sys/class/infiniband";

inline constexpr std::uint32_t rx_frames_per_message(std::uint32_t slot_bytes) { return (slot_bytes + kRxRingFrameBytes - 1) / kRxRingFrameBytes; }

// Ring size needed for `window` messages of `slot_bytes` (data plus control receive slots).
inline constexpr std::uint64_t rx_ring_required(std::uint32_t slot_bytes, std::uint32_t window)
{
    return static_cast<std::uint64_t>(rx_frames_per_message(slot_bytes)) * window + kRxRingReserveFrames + 1;
}

// Empty: admitted. Otherwise the reason text. Slots of one frame (4096) are never checked; neither is a ring that is NOT_APPLICABLE.
inline std::string rx_ring_refusal(std::uint32_t slot_bytes, std::uint32_t window, std::uint32_t ring)
{
    if (rx_frames_per_message(slot_bytes) <= 1 || ring == kRxRingNotApplicable) return {};
    const std::uint64_t need = rx_ring_required(slot_bytes, window);
    // The text travels in the bootstrap record, which holds 87 characters: keep it short (a test pins the longest realistic form).
    const std::string head = std::to_string(slot_bytes) + " byte slots need " + std::to_string(need) + " ring descriptors for " + std::to_string(window) + " messages";
    if (!rx_ring_is_number(ring)) return head + "; size not published";
    if (ring < need) return head + "; device has " + std::to_string(ring);
    return {};
}

// Reads <root>/<device>/rx_ring_descriptors: a decimal ring size, optionally followed by white space. Anything else (missing, unreadable, empty, not a
// number, zero, too large) is UNKNOWN.
inline std::uint32_t read_rx_ring_descriptors(const std::string &sysfs_root, const std::string &device)
{
    if (device.empty() || device.find('/') != std::string::npos || device == "." || device == "..") return kRxRingUnknown;
    std::ifstream in(sysfs_root + "/" + device + "/" + kRxRingAttribute);
    if (!in) return kRxRingUnknown;
    std::string text;
    char c;
    while (text.size() < 32 && in.get(c)) text.push_back(c);
    if (in.bad()) return kRxRingUnknown;
    while (!text.empty() && (text.back() == '\n' || text.back() == ' ' || text.back() == '\t' || text.back() == '\r')) text.pop_back();
    if (text.empty() || text.size() > 10) return kRxRingUnknown;
    std::uint64_t value = 0;
    for (char d : text)
    {
        if (d < '0' || d > '9') return kRxRingUnknown;
        value = value * 10 + static_cast<std::uint64_t>(d - '0');
    }
    if (value == 0 || value >= kRxRingUnknown) return kRxRingUnknown;
    return static_cast<std::uint32_t>(value);
}

} // namespace boltccl::detail::verbs
