#pragma once

// Transport selection and native settings, read from the environment at every Communicator creation.

#include "link.hpp"
#include "native/native_verbs.hpp"

#include <cstdint>
#include <memory>

namespace boltccl::detail::verbs
{

enum class TransportMode : std::uint32_t
{
    Tcp = 0,
    Auto = 1,
    Native = 2,
};

class HubDomain;

struct NativeSetup
{
    TransportMode mode = TransportMode::Tcp;
    // The shipped default profile ("native-preferred Auto", selected when BOLTCCL_TRANSPORT is unset, empty or explicitly "auto" (the implicit form only where an RDMA device exists) and the build has native support): Auto with the qualified 16 KiB
    // slot size, taken from the default and not from the user. A slot size that was DEFAULTED is never a deliberate multi-frame request, so a rank or peer that cannot meet it
    // leaves both ranks on TCP at initial selection; an EXPLICIT slot size (BOLTCCL_VERBS_SLOT_BYTES) or explicit mode stays fail-closed. Default false: every setup built any other
    // way (tests, explicit environment) keeps the explicit semantics.
    bool profile_default = false;
    bool profile_implicit = false; // BOLTCCL_TRANSPORT was unset (not an explicit "auto"): a fallback to TCP is quiet
    bool slot_bytes_defaulted = false;
    NativeDeviceSelector device;
    LinkConfig link;
    std::shared_ptr<NativeFactory> factory; // null: no native support in this build
    bool control_heartbeat = true;          // tests only: false makes this rank look silent to its peer
    // Many native communicators over one queue pair per peer process (the hub). Off unless BOLTCCL_NATIVE_MULTI=1 (read only when the
    // transport is native or auto); it takes effect only with a peer that also asks for it.
    bool multi = false;
    std::uint16_t hub_channels = 32;       // channel pool of a hub, two per lease
    std::uint64_t hub_grace_ms = 2000;     // how long an idle hub is kept before it is closed (by the side with the lower instance id)
    std::shared_ptr<HubDomain> hub_domain; // null: the process-wide registry. Tests give each simulated process its own.
};

// BOLTCCL_TRANSPORT=tcp|native|auto (default: the native-preferred Auto profile where the build has native support, otherwise tcp; tcp is the explicit override), BOLTCCL_VERBS_DEVICE, BOLTCCL_VERBS_GID_INDEX, BOLTCCL_VERBS_HEARTBEAT_MS,
// BOLTCCL_VERBS_PEER_TIMEOUT_MS, BOLTCCL_VERBS_PROGRESS_TIMEOUT_MS, BOLTCCL_VERBS_TIMER_SLACK_NS, and for the hub BOLTCCL_NATIVE_MULTI (0 or 1),
// BOLTCCL_NATIVE_HUB_CHANNELS (an even number from 4 to 256) and BOLTCCL_NATIVE_HUB_GRACE_MS (0 to 60000). Throws "invalid_argument: ..." on a bad value. The other variables
// are not read in tcp mode.
NativeSetup native_setup_from_environment();

// True on Linux when /sys/class/infiniband lists a Thunderbolt-RDMA device (tbrdma<N>), that is, the transport is armed and its device attached. A directory read only.
bool thunderbolt_rdma_device_published();

// Test hook: where the default profile looks for an RDMA device directory (default /sys/class/infiniband).
inline thread_local const char *g_rdma_sysfs_root_override = nullptr;

// Test hook: when set on the thread that calls Communicator::create(), used instead of the environment.
inline thread_local const NativeSetup *g_native_setup_override = nullptr;

} // namespace boltccl::detail::verbs
