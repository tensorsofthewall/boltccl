#pragma once

// The native hub: several communicators between the same two processes share ONE native link (one queue pair, one pair of registered slot
// pools, one driving thread). Each communicator holds a lease on two of the link's channels.
//
//   HubDomain  the registry of hubs of one (simulated or real) process, and that process's instance id. One per process by default.
//   NativeHub  one link to one peer process, with its session (endpoint, link, thread) and the leases on it.
//   NativeLease  what a communicator holds: a pair of channels, a failure handler, the right to close them. Owns no registration.
//
// Who decides. The ranks of two communicators exchange their processes' instance ids on the communicator's native-bootstrap connection.
// The side with the lower id ("low") decides, under the registry lock, whether the communicator creates the hub, joins an existing one or
// is refused, and it allocates the channel pair. The other side ("high") follows; it never creates a hub on its own and never closes an
// idle one, so the two sides cannot disagree about which communicator creates (see attach_hub).
//
// Lifetime. A hub lives while it has leases and, on the low side, for a grace period afterwards. A failed hub is never reused; its slot is
// kept (with the reason) until the hub is gone, and a hub that may still own a device slot is refused for the life of the process.
// Lock order: HubDomain::mutex_, then NativeHub::mutex_, then NativeLease::mutex_, then the link lock. No lease handler runs under the link
// lock or the domain lock.

#include "bootstrap.hpp"
#include "hub_wire.hpp"
#include "peer_session.hpp"

#include <boltccl/rank_directory.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace boltccl::detail::verbs
{

class NativeHub;
class NativeLease;

// The part of a lease that outlives its handle for as long as a handler call may be running: the hub finds it by channel pair and
// delivers a failure through it; the lease clears the handler (waiting for a running call) before it goes.
struct LeaseCore
{
    std::uint16_t pair = 0;
    std::uint32_t epoch[2] = {0, 0}; // generations of the pair's two channels when the lease opened; events of other generations are stale
    std::mutex mutex;
    std::function<void(const std::string &)> handler;
    std::string failure;
    // Reports a failure to the handler once. A clean close by the peer and this side's own abort are not failures of the lease.
    void deliver(LinkErr error, const std::string &message);
    void set_handler(std::function<void(const std::string &)> h);
};

using HubClock = std::chrono::steady_clock;

struct HubKey
{
    std::string device;
    InstanceId peer{};
    friend bool operator<(const HubKey &a, const HubKey &b) noexcept
    {
        return a.device != b.device ? a.device < b.device : a.peer < b.peer;
    }
};

class HubDomain
{
public:
    HubDomain();
    ~HubDomain();
    HubDomain(const HubDomain &) = delete;
    HubDomain &operator=(const HubDomain &) = delete;

    static std::shared_ptr<HubDomain> process_default();
    const InstanceId &instance_id() const { return id_; }

    // ----- used by attach_hub -----------------------------------------------------------------------------------------------
    struct Acquired
    {
        enum class Kind { Create, Join, Refuse } kind = Kind::Refuse;
        std::shared_ptr<NativeHub> hub; // Join: the hub, with one pending lease counted on it
        std::string reason;             // Refuse
    };
    // Low side. Waits (until `deadline`) for another communicator's creation or a closing hub to finish. Create: the caller now holds the
    // creation claim for the key and must publish() or abandon() it.
    Acquired acquire(const HubKey &key, HubClock::time_point deadline);
    // High side, Create decision: takes the creation claim, or says why not.
    bool claim(const HubKey &key, HubClock::time_point deadline, std::string &why);
    // High side, Join decision: the hub the low side created as `creator`, with one pending lease counted on it.
    std::shared_ptr<NativeHub> find(const HubKey &key, const CommunicatorId &creator, HubClock::time_point deadline, std::string &why);
    void publish(const HubKey &key, const std::shared_ptr<NativeHub> &hub);
    void abandon(const HubKey &key);

    // ----- called by hubs ---------------------------------------------------------------------------------------------------
    void hub_failed(const HubKey &key, std::uint64_t serial, bool clean_close, const std::string &reason);
    void hub_idle(const HubKey &key, std::uint64_t serial);
    // The hub has no lease and cannot be used again: hands the registry's own reference to the reaper, which destroys it. Never creates a
    // reference, so that a hub's driving thread (which calls this) cannot end up holding the last one.
    void retire(const NativeHub *hub);
    void hub_destroyed(const HubKey &key, std::uint64_t serial, bool reclaimable, const std::string &reason);
    std::uint64_t next_serial() { return ++serial_; }

    // ----- diagnostics and tests --------------------------------------------------------------------------------------------
    struct Counts
    {
        std::size_t active = 0, creating = 0, closing = 0, failed = 0, permanent = 0;
    };
    Counts counts() const;
    std::size_t hubs_created() const { return created_.load(); }

private:
    struct Slot
    {
        enum class State { Creating, Active, Closing, Failed } state = State::Creating;
        std::shared_ptr<NativeHub> hub;
        std::uint64_t serial = 0;
        std::string reason;
        bool permanent = false;
        HubClock::time_point idle_since;
    };
    void reaper_loop();
    void start_reaper_locked();

    const InstanceId id_;
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::map<HubKey, Slot> slots_;
    std::vector<std::shared_ptr<NativeHub>> graveyard_;
    std::thread reaper_;
    bool *reaper_dead_ = nullptr; // set by the reaper around a teardown outside the lock; guarded by mutex_
    bool stop_ = false;
    std::atomic<std::uint64_t> serial_{0};
    std::atomic<std::size_t> created_{0};
};

struct HubOptions
{
    std::uint16_t channels = 32;
    std::uint64_t grace_ms = 2000;
};

class NativeHub : public std::enable_shared_from_this<NativeHub>
{
public:
    NativeHub(std::weak_ptr<HubDomain> domain, HubKey key, CommunicatorId creator, bool low, HubOptions options, std::uint64_t serial);
    ~NativeHub();
    NativeHub(const NativeHub &) = delete;
    NativeHub &operator=(const NativeHub &) = delete;

    // The hooks to give negotiate_native, and the session it returns. The hooks may run before adopt(); they touch nothing it sets.
    SessionHooks hooks();
    void adopt(std::unique_ptr<NativePeerSession> session);

    const std::shared_ptr<VerbsLink> &link() const { return session_->link(); }
    const CommunicatorId &creator() const { return creator_; }
    bool is_low() const { return low_; }
    std::uint64_t serial() const { return serial_; }
    std::uint64_t grace_ms() const { return options_.grace_ms; }
    const HubKey &key() const { return key_; }
    bool failed() const;
    std::string failure() const;

    // Leases are counted from the moment a communicator is promised one (pending) to the moment its lease is released.
    void add_pending();
    void drop_pending();
    bool in_use() const;
    std::size_t lease_count() const;
    std::size_t capacity() const; // leases the channel pool can hold

    // Low side: the lowest free pair. Consumes one pending lease. Null with `why` when the pool is exhausted or the hub failed.
    std::unique_ptr<NativeLease> allocate_lease(std::string &why);
    // High side: the pair the low side chose, once it is free here too (bounded wait). Consumes one pending lease.
    std::unique_ptr<NativeLease> adopt_lease(std::uint16_t pair, std::uint64_t wait_ms, std::string &why);

private:
    friend class NativeLease;
    void on_events(const std::vector<LinkEvent> &events);
    void on_link_failure(LinkErr error, const std::string &message);
    void release(const std::shared_ptr<LeaseCore> &core, bool quarantine);
    std::unique_ptr<NativeLease> make_lease(std::uint16_t pair);
    void after_release();

    const std::weak_ptr<HubDomain> domain_;
    const HubKey key_;
    const CommunicatorId creator_;
    const bool low_;
    const HubOptions options_;
    const std::uint64_t serial_;
    mutable std::mutex mutex_;
    std::vector<std::shared_ptr<LeaseCore>> leases_;
    std::size_t pending_ = 0;
    bool failed_ = false;
    std::string failure_;
    // Last: destroyed first, so its thread is gone before anything the hooks use.
    std::unique_ptr<NativePeerSession> session_;
};

class NativeLease final : public NativeBinding
{
public:
    ~NativeLease() override;
    NativeLease(const NativeLease &) = delete;
    NativeLease &operator=(const NativeLease &) = delete;

    const std::shared_ptr<VerbsLink> &link() const override { return hub_->link(); }
    void set_failure_handler(std::function<void(const std::string &)> handler) override;
    std::uint16_t data_channel() const override { return static_cast<std::uint16_t>(2 * pair_); }
    std::uint16_t coll_channel() const override { return static_cast<std::uint16_t>(2 * pair_ + 1); }
    bool leased() const override { return true; }

    std::uint16_t pair() const { return pair_; }
    const std::shared_ptr<NativeHub> &hub() const { return hub_; }
    // Ends both channels of the lease (the peer's lease fails; no other lease is touched).
    void abort(const std::string &reason);
    // Set-up was not confirmed by the peer: the pair is kept out of use for good when the lease is released.
    void quarantine() { quarantine_ = true; }

private:
    friend class NativeHub;
    NativeLease(std::shared_ptr<NativeHub> hub, std::shared_ptr<LeaseCore> core) : hub_(std::move(hub)), core_(std::move(core)), pair_(core_->pair) {}

    std::shared_ptr<NativeHub> hub_;
    std::shared_ptr<LeaseCore> core_;
    const std::uint16_t pair_;
    bool quarantine_ = false;
};

// The hub path of a communicator's native bootstrap, run on its native-bootstrap connection when both ranks advertised the marker. Returns
// the lease, or null for a coordinated TCP fallback (with `declined`) when both ranks are in auto mode; otherwise it throws boltccl::Error.
std::unique_ptr<NativeLease> attach_hub(Connection &connection, const BootstrapContext &context, const NativeSetup &setup, std::string &declined,
                                        HubClock::time_point deadline);

} // namespace boltccl::detail::verbs
