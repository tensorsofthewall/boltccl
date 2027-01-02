#include "hub.hpp"

#include <boltccl/error.hpp>

#include <algorithm>

namespace boltccl::detail::verbs
{

// ----- LeaseCore ---------------------------------------------------------------------------------------------------------------

void LeaseCore::deliver(LinkErr error, const std::string &message)
{
    if (error == LinkErr::PeerClosed || error == LinkErr::LocalAbort) return;
    std::lock_guard<std::mutex> lock(mutex);
    if (!failure.empty()) return;
    failure = message;
    if (handler) handler(failure);
}

void LeaseCore::set_handler(std::function<void(const std::string &)> h)
{
    std::lock_guard<std::mutex> lock(mutex);
    handler = std::move(h);
    if (handler && !failure.empty()) handler(failure);
}

// ----- HubDomain ---------------------------------------------------------------------------------------------------------------

HubDomain::HubDomain() : id_(CommunicatorId::generate().bytes()) {}

HubDomain::~HubDomain()
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
        // The reaper tears hubs down on its own thread, and a hub's destructor briefly holds a strong reference to this domain. If the owner
        // let go meanwhile, that reference is the last one and this destructor runs ON the reaper thread: it cannot join itself. It tells the
        // loop (which touches nothing of the domain afterwards) and detaches.
        if (reaper_.joinable() && reaper_.get_id() == std::this_thread::get_id())
        {
            if (reaper_dead_) *reaper_dead_ = true;
            reaper_.detach();
        }
    }
    cv_.notify_all();
    if (reaper_.joinable()) reaper_.join();
    // Hubs that leases still hold stay alive with them; the others are torn down here, outside the lock.
    std::vector<std::shared_ptr<NativeHub>> hubs;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto &entry : slots_)
            if (entry.second.hub) hubs.push_back(std::move(entry.second.hub));
        for (auto &hub : graveyard_) hubs.push_back(std::move(hub));
        graveyard_.clear();
        slots_.clear();
    }
}

std::shared_ptr<HubDomain> HubDomain::process_default()
{
    static const std::shared_ptr<HubDomain> domain = std::make_shared<HubDomain>();
    return domain;
}

void HubDomain::start_reaper_locked()
{
    if (!reaper_.joinable()) reaper_ = std::thread([this] { reaper_loop(); });
}

HubDomain::Acquired HubDomain::acquire(const HubKey &key, HubClock::time_point deadline)
{
    std::unique_lock<std::mutex> lock(mutex_);
    for (;;)
    {
        const auto it = slots_.find(key);
        if (it == slots_.end())
        {
            slots_.emplace(key, Slot{});
            Acquired a;
            a.kind = Acquired::Kind::Create;
            return a;
        }
        Slot &slot = it->second;
        switch (slot.state)
        {
        case Slot::State::Active:
            if (!slot.hub->failed())
            {
                slot.hub->add_pending();
                Acquired a;
                a.kind = Acquired::Kind::Join;
                a.hub = slot.hub;
                return a;
            }
            return Acquired{Acquired::Kind::Refuse, nullptr, "the native hub to this peer has failed: " + slot.hub->failure()};
        case Slot::State::Failed:
            return Acquired{Acquired::Kind::Refuse, nullptr,
                std::string(slot.permanent ? "a native hub to this peer failed earlier and cannot be reclaimed in this process: "
                                           : "the native hub to this peer failed and is still in use: ") + slot.reason};
        case Slot::State::Creating:
        case Slot::State::Closing:
            if (cv_.wait_until(lock, deadline) == std::cv_status::timeout)
                return Acquired{Acquired::Kind::Refuse, nullptr,
                    slot.state == Slot::State::Creating ? "timed out waiting for another communicator to finish setting up the native hub"
                                                        : "timed out waiting for the previous native hub to close"};
            break;
        }
    }
}

bool HubDomain::claim(const HubKey &key, HubClock::time_point deadline, std::string &why)
{
    deadline = std::min(deadline, HubClock::now() + std::chrono::seconds(5));
    std::unique_lock<std::mutex> lock(mutex_);
    for (;;)
    {
        const auto it = slots_.find(key);
        if (it == slots_.end())
        {
            slots_.emplace(key, Slot{});
            return true;
        }
        Slot &slot = it->second;
        switch (slot.state)
        {
        case Slot::State::Active:
            why = "this process still holds a native hub that the peer does not";
            return false;
        case Slot::State::Failed:
            why = "a native hub to this peer failed here earlier: " + slot.reason;
            return false;
        case Slot::State::Creating:
        case Slot::State::Closing:
            if (cv_.wait_until(lock, deadline) == std::cv_status::timeout)
            {
                why = slot.state == Slot::State::Creating ? "timed out waiting for another communicator to finish setting up the native hub"
                                                          : "timed out waiting for the previous native hub to close";
                return false;
            }
            break;
        }
    }
}

std::shared_ptr<NativeHub> HubDomain::find(const HubKey &key, const CommunicatorId &creator, HubClock::time_point deadline, std::string &why)
{
    deadline = std::min(deadline, HubClock::now() + std::chrono::seconds(5));
    std::unique_lock<std::mutex> lock(mutex_);
    for (;;)
    {
        const auto it = slots_.find(key);
        if (it != slots_.end())
        {
            Slot &slot = it->second;
            if (slot.state == Slot::State::Active)
            {
                if (slot.hub->failed())
                {
                    why = "the native hub to this peer has failed: " + slot.hub->failure();
                    return nullptr;
                }
                if (slot.hub->creator() != creator)
                {
                    why = "the peer's native hub is not the one this process holds";
                    return nullptr;
                }
                slot.hub->add_pending();
                return slot.hub;
            }
            if (slot.state == Slot::State::Failed)
            {
                why = "the native hub to this peer failed here: " + slot.reason;
                return nullptr;
            }
        }
        if (cv_.wait_until(lock, deadline) == std::cv_status::timeout)
        {
            why = "the native hub the peer chose does not exist here";
            return nullptr;
        }
    }
}

void HubDomain::publish(const HubKey &key, const std::shared_ptr<NativeHub> &hub)
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        Slot &slot = slots_[key];
        slot.state = Slot::State::Active;
        slot.hub = hub;
        slot.serial = hub->serial();
        slot.idle_since = HubClock::now();
        ++created_;
        start_reaper_locked();
        // A hub that failed before it was published never reached a hooks call that could find its slot.
        if (hub->failed())
        {
            slot.state = Slot::State::Failed;
            slot.reason = hub->failure();
        }
    }
    cv_.notify_all();
}

void HubDomain::abandon(const HubKey &key)
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto it = slots_.find(key);
        if (it != slots_.end() && it->second.state == Slot::State::Creating) slots_.erase(it);
    }
    cv_.notify_all();
}

void HubDomain::hub_failed(const HubKey &key, std::uint64_t serial, bool clean_close, const std::string &reason)
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto it = slots_.find(key);
        if (it == slots_.end() || it->second.serial != serial || it->second.state != Slot::State::Active) return;
        it->second.state = clean_close ? Slot::State::Closing : Slot::State::Failed;
        it->second.reason = reason;
    }
    cv_.notify_all();
}

void HubDomain::hub_idle(const HubKey &key, std::uint64_t serial)
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto it = slots_.find(key);
        if (it == slots_.end() || it->second.serial != serial || it->second.state != Slot::State::Active) return;
        it->second.idle_since = HubClock::now();
    }
    cv_.notify_all();
}

void HubDomain::retire(const NativeHub *hub)
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto it = slots_.find(hub->key());
        if (it == slots_.end() || it->second.serial != hub->serial() || !it->second.hub) return;
        graveyard_.push_back(std::move(it->second.hub));
        start_reaper_locked();
    }
    cv_.notify_all();
}

void HubDomain::hub_destroyed(const HubKey &key, std::uint64_t serial, bool reclaimable, const std::string &reason)
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto it = slots_.find(key);
        if (it == slots_.end() || it->second.serial != serial) return;
        if (reclaimable)
            slots_.erase(it);
        else
        {
            it->second.state = Slot::State::Failed;
            it->second.permanent = true;
            it->second.reason = reason;
        }
    }
    cv_.notify_all();
}

HubDomain::Counts HubDomain::counts() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    Counts c;
    for (const auto &entry : slots_)
    {
        switch (entry.second.state)
        {
        case Slot::State::Creating: ++c.creating; break;
        case Slot::State::Active: ++c.active; break;
        case Slot::State::Closing: ++c.closing; break;
        case Slot::State::Failed: ++(entry.second.permanent ? c.permanent : c.failed); break;
        }
    }
    return c;
}

void HubDomain::reaper_loop()
{
    std::unique_lock<std::mutex> lock(mutex_);
    while (!stop_)
    {
        std::vector<std::shared_ptr<NativeHub>> victims;
        victims.swap(graveyard_);
        const auto now = HubClock::now();
        auto next = HubClock::time_point::max();
        for (auto &entry : slots_)
        {
            Slot &slot = entry.second;
            if (slot.state != Slot::State::Active || !slot.hub || !slot.hub->is_low() || slot.hub->in_use()) continue;
            const auto due = slot.idle_since + std::chrono::milliseconds(slot.hub->grace_ms());
            if (now >= due)
            {
                slot.state = Slot::State::Closing; // no new hub is opened until this one has released its queue pair
                victims.push_back(std::move(slot.hub));
            }
            else
                next = std::min(next, due);
        }
        if (!victims.empty())
        {
            bool domain_gone = false;
            reaper_dead_ = &domain_gone;
            lock.unlock();
            victims.clear(); // orderly teardown of each hub, outside the lock
            if (domain_gone) return; // ~HubDomain ran on this thread (see there): nothing of the domain may be touched any more
            lock.lock();
            reaper_dead_ = nullptr;
            continue;
        }
        if (next == HubClock::time_point::max())
            cv_.wait(lock);
        else
            cv_.wait_until(lock, next);
    }
}

// ----- NativeHub ---------------------------------------------------------------------------------------------------------------

NativeHub::NativeHub(std::weak_ptr<HubDomain> domain, HubKey key, CommunicatorId creator, bool low, HubOptions options, std::uint64_t serial)
    : domain_(std::move(domain)), key_(std::move(key)), creator_(creator), low_(low), options_(options), serial_(serial)
{
}

NativeHub::~NativeHub()
{
    bool reclaimable = true;
    std::string reason;
    if (session_)
    {
        reclaimable = session_->shutdown();
        session_.reset();
    }
    if (!reclaimable) reason = "its device resources could not be released" + (failure_.empty() ? std::string() : " (" + failure_ + ")");
    if (const auto domain = domain_.lock()) domain->hub_destroyed(key_, serial_, reclaimable, reason);
}

SessionHooks NativeHub::hooks()
{
    SessionHooks h;
    h.on_link_failure = [this](LinkErr e, const std::string &m) { on_link_failure(e, m); };
    h.on_events = [this](const std::vector<LinkEvent> &events) { on_events(events); };
    return h;
}

void NativeHub::adopt(std::unique_ptr<NativePeerSession> session)
{
    session_ = std::move(session);
}

bool NativeHub::failed() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return failed_;
}

std::string NativeHub::failure() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return failure_;
}

void NativeHub::add_pending()
{
    std::lock_guard<std::mutex> lock(mutex_);
    ++pending_;
}

void NativeHub::drop_pending()
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (pending_ > 0) --pending_;
    }
    after_release();
}

bool NativeHub::in_use() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return pending_ > 0 || !leases_.empty();
}

std::size_t NativeHub::lease_count() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return leases_.size();
}

std::size_t NativeHub::capacity() const
{
    return session_ ? session_->link()->channel_count() / 2 : 0;
}

std::unique_ptr<NativeLease> NativeHub::make_lease(std::uint16_t pair)
{
    auto core = std::make_shared<LeaseCore>();
    core->pair = pair;
    core->epoch[0] = link()->channel_info(static_cast<std::uint16_t>(2 * pair)).epoch; // the channels are ours until released: no retire in between
    core->epoch[1] = link()->channel_info(static_cast<std::uint16_t>(2 * pair + 1)).epoch;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (pending_ > 0) --pending_;
        leases_.push_back(core);
    }
    return std::unique_ptr<NativeLease>(new NativeLease(shared_from_this(), std::move(core)));
}

std::unique_ptr<NativeLease> NativeHub::allocate_lease(std::string &why)
{
    const std::size_t pairs = capacity();
    for (std::size_t k = 0; k < pairs; ++k)
    {
        const LinkErr e = link()->lease_open(static_cast<std::uint16_t>(2 * k), static_cast<std::uint16_t>(2 * k + 1));
        if (e == LinkErr::Ok) return make_lease(static_cast<std::uint16_t>(k));
        if (e == LinkErr::Closed)
        {
            why = "the native hub's link is closed or has failed";
            drop_pending();
            return nullptr;
        }
    }
    why = "the native hub has no free channel pair (capacity " + std::to_string(pairs) + " communicators)";
    drop_pending();
    return nullptr;
}

std::unique_ptr<NativeLease> NativeHub::adopt_lease(std::uint16_t pair, std::uint64_t wait_ms, std::string &why)
{
    if (static_cast<std::size_t>(pair) >= capacity())
    {
        why = "the peer chose channel pair " + std::to_string(pair) + ", beyond this hub's capacity of " + std::to_string(capacity());
        drop_pending();
        return nullptr;
    }
    const std::uint16_t first = static_cast<std::uint16_t>(2 * pair), second = static_cast<std::uint16_t>(2 * pair + 1);
    // The channels may still be retiring here (the peer's close of their previous lease has not arrived yet): wait, bounded.
    if (!link()->wait_channels_free(first, second, wait_ms) || link()->lease_open(first, second) != LinkErr::Ok)
    {
        why = "channel pair " + std::to_string(pair) + " is not free here";
        drop_pending();
        return nullptr;
    }
    return make_lease(pair);
}

void NativeHub::release(const std::shared_ptr<LeaseCore> &core, bool quarantine)
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        leases_.erase(std::remove(leases_.begin(), leases_.end(), core), leases_.end());
    }
    const std::uint16_t first = static_cast<std::uint16_t>(2 * core->pair), second = static_cast<std::uint16_t>(2 * core->pair + 1);
    for (std::uint16_t c : {first, second})
    {
        link()->channel_close(c, /*abort=*/false, LinkErr::Ok, "lease closed");
        link()->channel_release(c, quarantine);
    }
    after_release();
}

void NativeHub::after_release()
{
    bool failed;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (pending_ > 0 || !leases_.empty()) return;
        failed = failed_;
    }
    const auto domain = domain_.lock();
    if (!domain) return;
    if (failed)
        domain->retire(this);
    else
        domain->hub_idle(key_, serial_);
}

void NativeHub::on_events(const std::vector<LinkEvent> &events)
{
    for (const LinkEvent &e : events)
    {
        std::shared_ptr<LeaseCore> core;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            for (const auto &c : leases_)
                if (c->pair == e.channel / 2 && c->epoch[e.channel % 2] == e.epoch) core = c; // a stale event (the pair was released and leased again) matches none
        }
        if (core) core->deliver(e.err, "native lease ended by the peer: " + e.message);
    }
}

void NativeHub::on_link_failure(LinkErr error, const std::string &message)
{
    const std::string text = "native link failed: " + std::string(link_err_name(error)) + ": " + message;
    std::vector<std::shared_ptr<LeaseCore>> cores;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        failed_ = true;
        failure_ = text;
        cores = leases_;
    }
    for (const auto &core : cores) core->deliver(error, text); // in lease order, once each, outside every lock but the lease's own
    if (const auto domain = domain_.lock())
    {
        domain->hub_failed(key_, serial_, error == LinkErr::PeerClosed, text);
        if (!in_use()) domain->retire(this);
    }
}

// ----- NativeLease -------------------------------------------------------------------------------------------------------------

NativeLease::~NativeLease()
{
    core_->set_handler(nullptr); // returns once a running call has finished
    hub_->release(core_, quarantine_);
}

void NativeLease::set_failure_handler(std::function<void(const std::string &)> handler)
{
    core_->set_handler(std::move(handler));
}

void NativeLease::abort(const std::string &reason)
{
    for (std::uint16_t c : {data_channel(), coll_channel()}) hub_->link()->channel_close(c, /*abort=*/true, LinkErr::LocalAbort, reason);
}

// ----- attach_hub --------------------------------------------------------------------------------------------------------------

namespace
{

class PendingGuard
{
public:
    explicit PendingGuard(std::shared_ptr<NativeHub> hub) : hub_(std::move(hub)) {}
    ~PendingGuard()
    {
        if (hub_) hub_->drop_pending();
    }
    // The pending lease was consumed (by allocate_lease or adopt_lease, which count it down themselves).
    void consumed() { hub_.reset(); }
    void set(std::shared_ptr<NativeHub> hub) { hub_ = std::move(hub); }

private:
    std::shared_ptr<NativeHub> hub_;
};

} // namespace

std::unique_ptr<NativeLease> attach_hub(Connection &connection, const BootstrapContext &context, const NativeSetup &setup, std::string &declined,
                                        HubClock::time_point deadline)
{
    const std::string who = "rank " + std::to_string(context.peer);
    const std::shared_ptr<HubDomain> domain = setup.hub_domain ? setup.hub_domain : HubDomain::process_default();
    auto hard = [&who](const std::string &stage, const std::string &why) {
        return boltccl::Error(boltccl::ErrorCode::TransportError, "transport_error: native hub set-up with " + who + " failed at " + stage + ": " + why);
    };
    auto remaining = [&] { return std::max(std::chrono::milliseconds(1), std::chrono::duration_cast<std::chrono::milliseconds>(deadline - HubClock::now())); };
    auto send = [&](const HubRecord &record, const char *stage) {
        std::uint8_t out[kHubRecordBytes];
        encode_hub_record(record, out);
        try
        {
            connection.set_io_timeout(remaining());
            connection.send(out, sizeof out);
        }
        catch (const std::exception &e)
        {
            throw hard(stage, e.what());
        }
    };
    auto receive = [&](HubRecordKind kind, const char *stage) {
        std::uint8_t in[kHubRecordBytes];
        try
        {
            connection.set_io_timeout(remaining());
            connection.recv(in, sizeof in);
        }
        catch (const std::exception &e)
        {
            throw hard(stage, e.what());
        }
        HubRecord record;
        std::string why;
        if (!decode_hub_record(in, record, why)) throw hard(stage, why);
        if (record.kind != kind) throw hard(stage, "record out of sequence");
        return record;
    };

    HubRecord mine;
    mine.kind = HubRecordKind::Hello;
    mine.mode = static_cast<std::uint32_t>(setup.mode);
    mine.link_version = kLinkVersionLeased;
    mine.channels = setup.hub_channels;
    mine.instance = domain->instance_id();
    send(mine, "HELLO");
    const HubRecord theirs = receive(HubRecordKind::Hello, "HELLO");
    const bool both_auto = mine.mode == static_cast<std::uint32_t>(TransportMode::Auto) && theirs.mode == mine.mode;
    auto refuse = [&](const std::string &why) -> std::unique_ptr<NativeLease> {
        if (!both_auto) throw boltccl::Error(boltccl::ErrorCode::Unsupported, "unsupported: native transport with " + who + " is not possible: " + why);
        declined = why;
        return nullptr;
    };
    if (theirs.link_version != mine.link_version) return refuse("the peer's native hub link version differs");
    if (theirs.instance == mine.instance) throw hard("HELLO", "both ranks report the same process instance (a rank talking to itself)");
    const bool low = mine.instance < theirs.instance;
    const HubKey key{setup.device.device_name, theirs.instance};

    // The hub is created by negotiate_native on this connection, with the hub's link parameters. Null: a coordinated fallback.
    auto create_hub = [&]() -> std::shared_ptr<NativeHub> {
        auto hub = std::make_shared<NativeHub>(domain, key, context.communicator_id, low, HubOptions{setup.hub_channels, setup.hub_grace_ms}, domain->next_serial());
        NativeSetup hub_setup = setup;
        hub_setup.link.channels = setup.hub_channels;
        hub_setup.link.link_version = kLinkVersionLeased;
        // The combined framed receive stays as the environment says (default on): a frame header it rejects on a leased channel closes that
        // channel only (VerbsLink, accept_head), so one communicator's mistake does not end the others.
        const SessionHooks hooks = hub->hooks();
        connection.set_io_timeout(remaining());
        std::string why;
        auto session = negotiate_native(connection, context, hub_setup, why, &hooks);
        if (!session)
        {
            declined = why;
            return nullptr;
        }
        hub->adopt(std::move(session));
        return hub;
    };

    if (low)
    {
        const HubDomain::Acquired acquired = domain->acquire(key, deadline);
        PendingGuard pending(acquired.kind == HubDomain::Acquired::Kind::Join ? acquired.hub : nullptr);
        HubRecord decision;
        decision.kind = HubRecordKind::Decision;
        switch (acquired.kind)
        {
        case HubDomain::Acquired::Kind::Create:
            decision.verdict = HubVerdict::Create;
            decision.creator = context.communicator_id;
            break;
        case HubDomain::Acquired::Kind::Join:
            decision.verdict = HubVerdict::Join;
            decision.creator = acquired.hub->creator();
            break;
        case HubDomain::Acquired::Kind::Refuse:
            decision.verdict = HubVerdict::Refuse;
            decision.reason = acquired.reason;
            break;
        }
        try
        {
            send(decision, "DECISION");
        }
        catch (...)
        {
            if (acquired.kind == HubDomain::Acquired::Kind::Create) domain->abandon(key);
            throw;
        }
        if (acquired.kind == HubDomain::Acquired::Kind::Refuse) return refuse(acquired.reason);
        HubRecord ack;
        try
        {
            ack = receive(HubRecordKind::Ack, "ACK");
        }
        catch (...)
        {
            if (acquired.kind == HubDomain::Acquired::Kind::Create) domain->abandon(key);
            throw;
        }
        if (!ack.ok)
        {
            if (acquired.kind == HubDomain::Acquired::Kind::Create) domain->abandon(key);
            return refuse(who + ": " + ack.reason);
        }
        std::shared_ptr<NativeHub> hub = acquired.hub;
        if (acquired.kind == HubDomain::Acquired::Kind::Create)
        {
            try
            {
                hub = create_hub();
            }
            catch (...)
            {
                domain->abandon(key);
                throw;
            }
            if (!hub)
            {
                domain->abandon(key);
                return refuse(declined);
            }
            hub->add_pending(); // before it can be seen: an idle hub is closed
            pending.set(hub);
            domain->publish(key, hub);
        }
        std::string why;
        pending.consumed();
        std::unique_ptr<NativeLease> lease = hub->allocate_lease(why);
        HubRecord lease_record;
        lease_record.kind = HubRecordKind::Lease;
        lease_record.ok = lease != nullptr;
        lease_record.pair = lease ? lease->pair() : 0;
        lease_record.reason = why;
        send(lease_record, "LEASE"); // on failure the lease (if any) is released as unconfirmed below
        if (!lease) return refuse(why);
        HubRecord confirm;
        try
        {
            confirm = receive(HubRecordKind::Confirm, "CONFIRM");
        }
        catch (...)
        {
            lease->quarantine(); // the peer may or may not have opened its end
            throw;
        }
        if (!confirm.ok) return (lease.reset(), refuse(who + ": " + confirm.reason));
        return lease;
    }

    // High side: follows the low side's decision.
    const HubRecord decision = receive(HubRecordKind::Decision, "DECISION");
    if (decision.verdict == HubVerdict::Refuse) return refuse(decision.reason);
    if (decision.verdict != HubVerdict::Create && decision.verdict != HubVerdict::Join) throw hard("DECISION", "no verdict");
    std::shared_ptr<NativeHub> hub;
    std::string why;
    HubRecord ack;
    ack.kind = HubRecordKind::Ack;
    PendingGuard pending(nullptr);
    if (decision.verdict == HubVerdict::Create)
    {
        ack.ok = domain->claim(key, deadline, why);
        ack.reason = why;
        send(ack, "ACK");
        if (!ack.ok) return refuse(why);
        try
        {
            hub = create_hub();
        }
        catch (...)
        {
            domain->abandon(key);
            throw;
        }
        if (!hub)
        {
            domain->abandon(key);
            return refuse(declined);
        }
        hub->add_pending();
        pending.set(hub);
        domain->publish(key, hub);
    }
    else
    {
        hub = domain->find(key, decision.creator, deadline, why);
        pending.set(hub);
        ack.ok = hub != nullptr;
        ack.reason = why;
        send(ack, "ACK");
        if (!hub) return refuse(why);
    }
    const HubRecord lease_record = receive(HubRecordKind::Lease, "LEASE");
    if (!lease_record.ok) return refuse(who + ": " + lease_record.reason);
    pending.consumed();
    std::unique_ptr<NativeLease> lease = hub->adopt_lease(static_cast<std::uint16_t>(lease_record.pair), 3000, why);
    HubRecord confirm;
    confirm.kind = HubRecordKind::Confirm;
    confirm.ok = lease != nullptr;
    confirm.reason = why;
    send(confirm, "CONFIRM");
    if (!lease) return refuse(why);
    return lease;
}

} // namespace boltccl::detail::verbs
