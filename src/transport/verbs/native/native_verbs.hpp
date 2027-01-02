#pragma once

// The boundary between the Verbs link and a real device. Nothing here includes a vendor header: the default build compiles against this
// interface and gets no factory; BOLTCCL_ENABLE_NATIVE_VERBS adds the libibverbs (Linux, rdma-core) / RDMA (macOS SDK) adapter behind it.

#include "../verbs_api.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>

namespace boltccl::detail::verbs
{

struct NativeDeviceSelector
{
    std::string device_name; // empty: the only device present
    int gid_index = -1;      // -1: the platform default (Linux 0, macOS 1)
};

struct NativeQueueSizes
{
    std::uint32_t send_wr = 0;
    std::uint32_t recv_wr = 0;
    bool events = false; // BCCL-6D: open the completion queue with a completion channel (the idle policy Events); an endpoint that cannot refuses
    // TN3205 audit: the size of every posted buffer. A platform whose queue depth counts 4 KiB frames (macOS) needs `depth x frames per buffer` entries; the logical depths above
    // stay what the link counts. A platform that counts messages (the Linux provider; its receive ring is a separate admission check) is asked for the logical depth only.
    std::uint32_t slot_bytes = 4096;
};

// What a peer needs to connect its queue pair to this one.
struct NativeConnInfo
{
    std::uint32_t qpn = 0;
    std::uint32_t lid = 0;
    std::uint32_t psn = 0;
    std::array<std::uint8_t, 16> gid{};
};

// One UC queue pair with its completion queue and protection domain, in the INIT state after open(). Destroying it destroys the queue
// pair first and releases the other objects only if every region was unregistered; otherwise they are retained.
class NativeEndpoint
{
public:
    virtual ~NativeEndpoint() = default;
    virtual QueuePair &qp() = 0;
    virtual MemoryRegistry &registry() = 0;
    virtual NativeConnInfo local_info() const = 0;
    // Diagnostics: one line naming the device, addresses and requested/actual capacities. Empty if the implementation has nothing to say.
    virtual std::string describe() const { return {}; }
    // INIT -> RTR -> RTS towards `remote`.
    virtual bool connect(const NativeConnInfo &remote, std::string &error) = 0;
};

class NativeFactory
{
public:
    virtual ~NativeFactory() = default;
    // Null with `error` set on failure; never throws. Nothing stays allocated after a failure.
    virtual std::unique_ptr<NativeEndpoint> open(const NativeDeviceSelector &selector, const NativeQueueSizes &sizes, std::string &error) = 0;
};

// The system Verbs adapter, or null when this build has no native Verbs support.
std::shared_ptr<NativeFactory> default_native_factory();

} // namespace boltccl::detail::verbs
