#include "native_config.hpp"

#include <boltccl/error.hpp>
#include "../../core/legacy_environment.hpp"

#include <cstdlib>
#include <filesystem>
#include <system_error>
#include <string>
#include <vector>

namespace boltccl::detail::verbs
{
namespace
{

bool platform_may_have_rdma_device()
{
#if defined(__linux__)
    // The default profile offers native only for a published Thunderbolt-RDMA device (the driver names it tbrdma<N>): an unrelated RDMA adapter of the host (InfiniBand, RoCE, iWARP)
    // is not a reason to attempt a Thunderbolt connection. A plain sysfs directory read; the RDMA stack is not queried.
    return thunderbolt_rdma_device_published();
#else
    return true;
#endif
}

constexpr std::uint32_t kProfileSlotBytes = 16384; // the qualified 16 KiB profile (ring 160 on the Linux driver)
constexpr std::uint64_t kProfileCoalesceFramedBytes = 256; // the Linux rank of that profile joins framed sends up to this size (K01 mitigation)

std::uint64_t number(const char *name, std::uint64_t fallback, std::uint64_t lowest, std::uint64_t highest)
{
    const char *text = std::getenv(name);
    if (text == nullptr || *text == '\0') return fallback;
    const std::string v(text);
    std::uint64_t n = 0;
    bool ok = v.size() <= 9 && v.find_first_not_of("0123456789") == std::string::npos;
    if (ok) n = std::strtoull(v.c_str(), nullptr, 10);
    if (!ok || n < lowest || n > highest)
        throw boltccl::Error(boltccl::ErrorCode::InvalidArgument, std::string("invalid_argument: ") + name + "='" + v + "' is not a number from " +
                                                                  std::to_string(lowest) + " to " + std::to_string(highest));
    return n;
}

// "16-23" or "0-3,8": CPU numbers and ranges, at most 1024.
std::vector<int> cpu_list(const char *name)
{
    std::vector<int> out;
    const char *text = std::getenv(name);
    if (text == nullptr || *text == '\0') return out;
    const std::string v(text);
    auto bad = [&]() {
        throw boltccl::Error(boltccl::ErrorCode::InvalidArgument, std::string("invalid_argument: ") + name + "='" + v + "' is not a CPU list such as 16-23 or 0-3,8");
    };
    std::size_t i = 0;
    auto num = [&]() -> int {
        std::size_t j = i;
        long n = 0;
        while (j < v.size() && v[j] >= '0' && v[j] <= '9' && j - i < 5) n = n * 10 + (v[j++] - '0');
        if (j == i || n >= 1024) bad();
        i = j;
        return static_cast<int>(n);
    };
    while (true)
    {
        const int first = num();
        int last = first;
        if (i < v.size() && v[i] == '-')
        {
            ++i;
            last = num();
        }
        if (last < first) bad();
        for (int c = first; c <= last; ++c) out.push_back(c);
        if (i == v.size()) break;
        if (v[i] != ',') bad();
        ++i;
    }
    return out;
}

} // namespace

NativeSetup native_setup_from_environment()
{
    reject_legacy_environment();
    if (g_native_setup_override != nullptr) return *g_native_setup_override;
    NativeSetup s;
    const char *mode = std::getenv("BOLTCCL_TRANSPORT");
    const std::string m = mode != nullptr ? mode : "";
    if (m == "tcp") return s;
    // The shipped profile is native-preferred Auto: BOLTCCL_TRANSPORT unset (implicit) or explicitly "auto". An explicit slot size, "native" and "tcp" are never the profile.
    const bool profile = m.empty() || m == "auto";
    if (m.empty())
    {
        // The shipped default (native-preferred Auto): only where this build can offer native at all; otherwise plain TCP as before.
        // On Linux the default profile never queries the RDMA stack of a host that has no RDMA device: enumeration through libibverbs uses netlink, which can load kernel modules, and a user
        // who did not ask for native must not cause that. A plain sysfs directory read decides; an explicit BOLTCCL_TRANSPORT=auto or native is the user's request and is not gated.
        if (!platform_may_have_rdma_device()) return NativeSetup{};
        s.factory = default_native_factory();
        if (!s.factory) return NativeSetup{};
        s.mode = TransportMode::Auto;
        s.profile_default = true;
        s.profile_implicit = true;
    }
    else if (m == "auto")
    {
        // Explicit auto is the user's request: not gated by the sysfs check, and a fallback is reported loudly. Without an explicit slot size it takes the same shipped profile.
        s.mode = TransportMode::Auto;
        s.profile_default = true;
    }
    else if (m == "native")
        s.mode = TransportMode::Native;
    else
        throw boltccl::Error(boltccl::ErrorCode::InvalidArgument, "invalid_argument: BOLTCCL_TRANSPORT='" + m + "' is not tcp, native or auto");
    if (const char *device = std::getenv("BOLTCCL_VERBS_DEVICE")) s.device.device_name = device;
    const std::uint64_t gid = number("BOLTCCL_VERBS_GID_INDEX", 256, 0, 256);
    s.device.gid_index = gid == 256 ? -1 : static_cast<int>(gid);
    s.link.heartbeat_interval_ms = number("BOLTCCL_VERBS_HEARTBEAT_MS", s.link.heartbeat_interval_ms, 10, 60000);
    s.link.failure_threshold_ms = number("BOLTCCL_VERBS_PEER_TIMEOUT_MS", s.link.failure_threshold_ms, 20, 600000);
    s.link.no_progress_timeout_ms = number("BOLTCCL_VERBS_PROGRESS_TIMEOUT_MS", s.link.no_progress_timeout_ms, 20, 600000);
    s.link.poll_timer_slack_ns = static_cast<std::uint32_t>(number("BOLTCCL_VERBS_TIMER_SLACK_NS", 0, 0, 1000000));
    s.link.poll_counters = number("BOLTCCL_VERBS_POLL_COUNTERS", 0, 0, 1) != 0;
    // The qualified profile used completion events on the Linux rank (the Apple rank is timed); explicit BOLTCCL_VERBS_IDLE_POLICY wins. The hub cannot use events.
    std::uint64_t idle_default = 0;
#if defined(__linux__)
    if (profile && number("BOLTCCL_NATIVE_MULTI", 0, 0, 1) == 0) idle_default = 3;
#endif
    s.link.idle_policy = static_cast<LinkConfig::IdlePolicy>(number("BOLTCCL_VERBS_IDLE_POLICY", idle_default, 0, 3));
    s.link.event_timeout_us = static_cast<std::uint32_t>(number("BOLTCCL_VERBS_EVENT_TIMEOUT_US", s.link.event_timeout_us, 100, 100000));
    s.link.spin_budget_us = static_cast<std::uint32_t>(number("BOLTCCL_VERBS_SPIN_US", s.link.spin_budget_us, 1, 100000));
    s.link.poll_cpus = cpu_list("BOLTCCL_VERBS_LINK_CPUS");
    if (const char *report = std::getenv("BOLTCCL_VERBS_LINK_REPORT")) s.link.report_prefix = report;
    s.link.combined_framed_recv = number("BOLTCCL_VERBS_COMBINED_FRAMED_RECV", s.link.combined_framed_recv, 0, 1) != 0;
    const char *slot_env = std::getenv("BOLTCCL_VERBS_SLOT_BYTES");
    const bool slot_unset = slot_env == nullptr || *slot_env == '\0';
    if (profile && slot_unset) s.slot_bytes_defaulted = true;
    const std::uint64_t slot = number("BOLTCCL_VERBS_SLOT_BYTES", profile ? kProfileSlotBytes : s.link.slot_bytes, 4096, 131072);
    // K01 mitigation (local, never sent to the peer; the wire format is unchanged): the Linux rank at 16 KiB slots (the native-preferred Auto profile AND explicit native) joins a framed send of at most
    // 256 bytes into one link send. It is the configuration the calibration evidence covers (Linux sender, 16 KiB, no hub), so it is not defaulted on the Apple rank, at another slot size or with the hub.
    // An explicit BOLTCCL_VERBS_COALESCE_FRAMED_MAX (0 to 256, 0 = off for diagnosis) always wins.
    std::uint64_t coalesce_default = 0;
#if defined(__linux__)
    if (slot == kProfileSlotBytes && number("BOLTCCL_NATIVE_MULTI", 0, 0, 1) == 0) coalesce_default = kProfileCoalesceFramedBytes;
#endif
    s.link.coalesce_framed_max = static_cast<std::uint32_t>(number("BOLTCCL_VERBS_COALESCE_FRAMED_MAX", coalesce_default, 0, 256));
    if (!link_slot_bytes_allowed(slot))
        throw boltccl::Error(boltccl::ErrorCode::InvalidArgument,
            "invalid_argument: BOLTCCL_VERBS_SLOT_BYTES=" + std::to_string(slot) + " is not 4096, 16384, 65536 or 131072");
    s.link.slot_bytes = static_cast<std::uint32_t>(slot);
    s.multi = number("BOLTCCL_NATIVE_MULTI", 0, 0, 1) != 0;
    if (s.multi && s.link.idle_policy == LinkConfig::IdlePolicy::Events)
        throw boltccl::Error(boltccl::ErrorCode::InvalidArgument, "invalid_argument: BOLTCCL_VERBS_IDLE_POLICY=3 (completion events) is not available with BOLTCCL_NATIVE_MULTI=1 (the hub)");
    const std::uint64_t hub_channels = number("BOLTCCL_NATIVE_HUB_CHANNELS", s.hub_channels, 4, 256);
    if (hub_channels % 2 != 0)
        throw boltccl::Error(boltccl::ErrorCode::InvalidArgument,
            "invalid_argument: BOLTCCL_NATIVE_HUB_CHANNELS=" + std::to_string(hub_channels) + " is not an even number (a lease takes two channels)");
    s.hub_channels = static_cast<std::uint16_t>(hub_channels);
    s.hub_grace_ms = number("BOLTCCL_NATIVE_HUB_GRACE_MS", s.hub_grace_ms, 0, 60000);
    if (!m.empty()) s.factory = default_native_factory();
    return s;
}

bool thunderbolt_rdma_device_published()
{
#if defined(__linux__)
    std::error_code ec;
    std::filesystem::directory_iterator it(g_rdma_sysfs_root_override != nullptr ? g_rdma_sysfs_root_override : "/sys/class/infiniband", ec), end;
    for (; !ec && it != end; it.increment(ec))
        if (it->path().filename().string().rfind("tbrdma", 0) == 0) return true;
    return false;
#else
    return false;
#endif
}

} // namespace boltccl::detail::verbs
