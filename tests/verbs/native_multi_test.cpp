// Many native communicators over one queue pair (the hub), in the real Communicator. Two simulated processes (each with its own hub registry
// and instance id) run as threads of this program, over loopback TCP (control, bootstrap) and the mock Verbs fabric (data). One mock device
// serves both; it counts how often a queue pair is opened, which is what the hardware limit of one queue pair is about. No Verbs stack is used.
#include "mock_native.hpp"

#include "../../src/core/communicator_debug.hpp"
#include "../../src/transport/verbs/hub.hpp"
#include "../../src/transport/verbs/bootstrap.hpp"
#include "../../src/transport/verbs/hub_wire.hpp"

#include <boltccl/communicator.hpp>
#include <boltccl/peer_capabilities.hpp>
#include <boltccl/rank_directory.hpp>

#include <array>
#include <atomic>
#include <random>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <set>
#include <thread>

#include <unistd.h>

#include "../../src/transport/verbs/quarantine.hpp"

using namespace verbs_test;
using boltccl::BufferView;
using boltccl::Communicator;
using boltccl::CommunicatorId;
using boltccl::CommunicatorListeners;
using boltccl::DataType;
using boltccl::MemoryKind;
using boltccl::RankDirectory;
using boltccl::RankEndpoint;
using boltccl::ReduceOp;

namespace
{

// One simulated process: its hub registry and its native settings.
struct Proc
{
    std::shared_ptr<HubDomain> domain = std::make_shared<HubDomain>();
    NativeSetup setup;
};

Proc make_proc(MockDevice &dev, TransportMode mode, bool multi, std::uint64_t grace_ms = 0, std::uint16_t channels = 32)
{
    Proc p;
    dev.max_endpoints = 2; // one queue pair per simulated process: a second open while one is live is refused, as on the device
    p.setup.mode = mode;
    p.setup.factory = std::make_shared<MockFactory>(dev);
    p.setup.multi = multi;
    p.setup.hub_grace_ms = grace_ms;
    p.setup.hub_channels = channels;
    p.setup.hub_domain = p.domain;
    return p;
}

// Two communicators' worth of ranks: process 0 holds one rank, process 1 the other.
struct World
{
    std::unique_ptr<Communicator> comm[2];
    std::string error[2];
    std::size_t rank[2] = {0, 1};
    bool ok() const { return comm[0] && comm[1]; }
    std::size_t peer_rank(int p) const { return rank[1 - p]; }
    std::shared_ptr<VerbsLink> link(int p) const { return comm[p] ? boltccl::detail::debug_native_link(*comm[p], peer_rank(p)) : nullptr; }
    bool native(int p) const { return link(p) != nullptr; }
};

std::unique_ptr<World> make_world(Proc &a, Proc &b, bool flip = false, int timeout_ms = 10000)
{
    auto w = std::make_unique<World>();
    if (flip) std::swap(w->rank[0], w->rank[1]);
    const CommunicatorId id = CommunicatorId::generate();
    // The process that holds rank 0 accepts connections and publishes its ports.
    const int host = flip ? 1 : 0;
    std::shared_ptr<CommunicatorListeners> listeners(CommunicatorListeners::bind("127.0.0.1").release());
    RankDirectory dir;
    for (std::size_t r = 0; r < 2; ++r)
    {
        RankEndpoint e;
        e.rank = r;
        if (r == 0)
        {
            e.control = listeners->control();
            e.data = listeners->data();
        }
        dir.entries.push_back(e);
    }
    Proc *procs[2] = {&a, &b};
    auto make = [&](int p) {
        boltccl::CommunicatorOptions o;
        o.rank = w->rank[p];
        o.world_size = 2;
        o.communicator_id = id;
        o.rank_directory = dir;
        if (p == host) o.listeners = listeners;
        o.bootstrap_timeout = std::chrono::milliseconds(timeout_ms);
        g_native_setup_override = &procs[p]->setup;
        try
        {
            w->comm[p] = Communicator::create(o);
        }
        catch (const std::exception &e)
        {
            w->error[p] = e.what();
        }
        g_native_setup_override = nullptr;
    };
    std::thread t([&] { make(1); });
    make(0);
    t.join();
    return w;
}

bool starts_with(const std::string &s, const char *prefix) { return s.rfind(prefix, 0) == 0; }
bool contains(const std::string &s, const char *part) { return s.find(part) != std::string::npos; }

template <class F>
bool eventually(F f, int ms = 5000)
{
    for (int i = 0; i < ms; ++i)
    {
        if (f()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return f();
}

BufferView view(std::vector<float> &v) { return BufferView{MemoryKind::Host, v.data(), v.size() * sizeof(float), 0}; }

// An all-reduce of a few sizes on both ends, concurrently; true when every result is right.
bool traffic(World &w, int rounds, std::size_t base = 1000, unsigned seed = 0)
{
    std::atomic<bool> good{true};
    auto side = [&](int p) {
        for (int i = 0; i < rounds && good; ++i)
        {
            const std::size_t n = base + 977 * (i % 5) + seed;
            std::vector<float> v(n, static_cast<float>(w.rank[p] + 1));
            auto work = w.comm[p]->all_reduce(view(v), view(v), n, DataType::Float32, ReduceOp::Sum);
            work.wait();
            if (work.has_error())
            {
                good = false;
                return;
            }
            for (float x : v)
                if (x != 3.0f) good = false;
        }
    };
    std::thread t([&] { side(1); });
    side(0);
    t.join();
    return good;
}

bool quiet(MockDevice &dev, int ms = 8000)
{
    return eventually([&] { return dev.fab.region_count() == 0 && dev.endpoints_alive == 0; }, ms);
}


// ----- the hub records -------------------------------------------------------------------------------------------------------

void test_hub_records()
{
    HubRecord r;
    r.kind = HubRecordKind::Decision;
    r.verdict = HubVerdict::Join;
    r.pair = 7;
    r.ok = true;
    r.mode = 2;
    r.link_version = 2;
    r.channels = 32;
    for (std::size_t i = 0; i < r.instance.size(); ++i) r.instance[i] = static_cast<std::uint8_t>(i + 1);
    r.reason = "no free channel pair";
    std::array<std::uint8_t, kHubRecordBytes> wire{};
    encode_hub_record(r, wire.data());
    HubRecord back;
    std::string why;
    INV(decode_hub_record(wire.data(), back, why));
    INV(back.kind == r.kind && back.verdict == r.verdict && back.pair == 7 && back.ok && back.channels == 32 && back.instance == r.instance &&
        back.reason == r.reason);
    // A reason longer than the field is cut; control bytes are not carried.
    HubRecord longer = r;
    longer.reason = std::string(300, 'x') + "\n\x01tail";
    encode_hub_record(longer, wire.data());
    INV(decode_hub_record(wire.data(), back, why) && back.reason.size() <= kHubReasonBytes);
    longer.reason = "a\nb\x01c";
    encode_hub_record(longer, wire.data());
    INV(decode_hub_record(wire.data(), back, why));
    for (char c : back.reason) INV(c >= 0x20 && c < 0x7f);
    // Single-byte changes are refused where the framing is wrong; random garbage never crashes the decoder.
    encode_hub_record(r, wire.data());
    std::size_t refused = 0;
    for (std::size_t i = 0; i < kHubRecordBytes; ++i)
        for (const unsigned v : {0x00u, 0xffu, 0x80u, 0x01u})
        {
            auto m = wire;
            m[i] = static_cast<std::uint8_t>(v);
            HubRecord x;
            if (!decode_hub_record(m.data(), x, why)) ++refused;
        }
    INV(refused >= 20); // the framing fields (magic, version, kind, verdict, status, reserved) are checked; the payload fields are free
    std::mt19937_64 rng(7);
    for (int i = 0; i < 20000; ++i)
    {
        std::array<std::uint8_t, kHubRecordBytes> g{};
        for (auto &b : g) b = static_cast<std::uint8_t>(rng());
        if (i % 2 == 0) { g[0] = 0x54; g[1] = 0x42; g[2] = 0x4d; g[3] = 0x48; }
        HubRecord x;
        (void)decode_hub_record(g.data(), x, why);
    }
    auto bad = wire; // wrong magic and wrong version
    bad[0] ^= 0xff;
    INV(!decode_hub_record(bad.data(), back, why));
    bad = wire;
    bad[7] ^= 0x7f;
    INV(!decode_hub_record(bad.data(), back, why));
}

// ----- compatibility of the bytes --------------------------------------------------------------------------------------------

// What a process without the hub (or with it off) puts into the native bootstrap record is what it always was, byte for byte; the hub changes
// only the link-version and channel words, and only on hub links. The expected bytes are those of 8268613's encoder for the same record.
void test_bootstrap_bytes_unchanged()
{
    BootstrapRecord r;
    r.mode = TransportMode::Native;
    r.ok = true;
    r.rank = 1;
    r.world_size = 2;
    r.link = local_link_params(LinkConfig());
    r.conn.qpn = 0x123456;
    r.conn.lid = 1;
    r.conn.psn = 7;
    r.conn.gid = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    r.heartbeat_ms = 1000;
    r.peer_timeout_ms = 5000;
    std::uint8_t b[kBootstrapRecordBytes];
    encode_bootstrap(r, b);
    static const std::uint8_t golden_head[72] = {
        0x54, 0x42, 0x4e, 0x42, 0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 2, // magic, version 2 (release 16 KiB: the flags word at offset 68 is new), type, mode, ok, rank, world
        0, 0, 0, 1,    // link version 1
        0, 0, 0, 4,    // four channels (the default of 8268613)
        0, 0, 0x10, 0, // slot bytes 4096
        0, 0, 0, 28,   // data slots
        0, 0, 0, 4,    // control slots
        0, 0x12, 0x34, 0x56, 0, 0, 0, 1, 0, 0, 0, 7, // qpn, lid, psn
        0, 0, 3, 0xe8, 0, 0, 0x13, 0x88, 0, 0, 0, 0};
    if (std::memcmp(b, golden_head, sizeof golden_head) != 0) for (std::size_t i = 0; i < sizeof golden_head; ++i) if (b[i] != golden_head[i]) std::fprintf(stderr, "  byte %zu: %02x expected %02x\n", i, b[i], golden_head[i]);
    INV(std::memcmp(b, golden_head, sizeof golden_head) == 0);
    // A hub link says so in exactly the version and channel words.
    LinkConfig hub;
    hub.link_version = kLinkVersionLeased;
    hub.channels = 32;
    r.link = local_link_params(hub);
    std::uint8_t h[kBootstrapRecordBytes];
    encode_bootstrap(r, h);
    for (std::size_t i = 0; i < kBootstrapRecordBytes; ++i)
        if (i < 28 || i >= 36) INV(h[i] == b[i]);
    INV(h[31] == 2 && h[35] == 32);
    // An old peer shows the marker as an unknown transport; the new side removes it before the application sees it.
    INV(boltccl::transport_kind_name(static_cast<boltccl::TransportKind>(0x81)) == "unknown");
}

// The cap on pending operations is per channel and direction, so one communicator's burst cannot fail another's operation: 16 communicators
// each keep eight sends and eight receives in flight at once (256 operations on the link), and every one completes.
void test_many_outstanding_operations()
{
    MockDevice dev;
    Proc a = make_proc(dev, TransportMode::Native, true), b = make_proc(dev, TransportMode::Native, true);
    std::vector<std::unique_ptr<World>> worlds(16);
    std::vector<std::thread> makers;
    for (int k = 0; k < 16; ++k) makers.emplace_back([&, k] { worlds[k] = make_world(a, b, k % 2 == 1, 20000); });
    for (auto &t : makers) t.join();
    for (auto &w : worlds)
    {
        INV(w && w->ok());
        if (!w || !w->ok()) return;
    }
    constexpr int kOps = 8;
    constexpr std::size_t kBytes = 60000;
    std::atomic<int> bad{0};
    std::vector<std::thread> threads;
    for (int k = 0; k < 16; ++k)
        for (int p = 0; p < 2; ++p)
            threads.emplace_back([&, k, p] {
                World &w = *worlds[k];
                std::vector<std::vector<std::uint8_t>> out(kOps), in(kOps, std::vector<std::uint8_t>(kBytes));
                std::vector<boltccl::Work> works;
                for (int i = 0; i < kOps; ++i)
                {
                    out[i].assign(kBytes, static_cast<std::uint8_t>(k * 16 + i + w.rank[p]));
                    works.push_back(w.comm[p]->recv(BufferView{MemoryKind::Host, in[i].data(), kBytes, 0}, kBytes, DataType::UInt8, w.peer_rank(p)));
                }
                for (int i = 0; i < kOps; ++i)
                    works.push_back(w.comm[p]->send(BufferView{MemoryKind::Host, out[i].data(), kBytes, 0}, kBytes, DataType::UInt8, w.peer_rank(p)));
                for (auto &x : works)
                {
                    x.wait();
                    if (x.has_error()) ++bad;
                }
                for (int i = 0; i < kOps; ++i)
                    if (in[i] != std::vector<std::uint8_t>(kBytes, static_cast<std::uint8_t>(k * 16 + i + w.peer_rank(p)))) ++bad;
            });
    for (auto &t : threads) t.join();
    INV(bad == 0);
    INV(dev.open_calls == 2);
    worlds.clear();
    INV(quiet(dev));
}

// The news that the peer ended a lease reaches the lease through the link's events alone: the peer's communicator is not told that its channel
// was closed behind its back, so nothing on the control connection tells this rank.
void test_peer_abort_event_reaches_the_lease()
{
    MockDevice dev;
    Proc a = make_proc(dev, TransportMode::Native, true), b = make_proc(dev, TransportMode::Native, true);
    auto w = make_world(a, b); // the only lease: channel pair 0
    INV(w->ok() && w->native(0) && w->native(1));
    if (!w->ok()) return;
    // No operation is pending here, so only the event can tell the idle communicator.
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    INV(!w->comm[0]->failed());
    // Close the data channel of the lease on the peer process's link, with an abort, bypassing its communicator.
    const auto link_b = w->link(1);
    INV(link_b->channel_info(0).phase == ChannelPhase::Active);
    link_b->channel_close(0, /*abort=*/true, LinkErr::LocalAbort, "closed behind the communicator's back");
    INV(eventually([&] { return w->comm[0]->failed(); }, 5000)); // bounded: the event ended the lease
    INV(!w->link(0)->failed() && !link_b->failed()); // the link itself is fine
}

// The process ends while a hub is idle in its grace period: the registries go away with the hub still open. Nothing hangs and nothing stays registered.
void test_registry_destroyed_while_a_hub_is_in_grace()
{
    MockDevice dev;
    const auto start = std::chrono::steady_clock::now();
    {
        Proc a = make_proc(dev, TransportMode::Native, true, 60000), b = make_proc(dev, TransportMode::Native, true, 60000);
        {
            auto w = make_world(a, b);
            INV(w->ok() && w->native(0) && traffic(*w, 2));
        }
        INV(dev.endpoints_alive == 2); // the hubs are idle in their grace period, not closed
        INV(a.domain->counts().active == 1 && b.domain->counts().active == 1);
    } // both registries are destroyed here
    INV(std::chrono::steady_clock::now() - start < std::chrono::seconds(20));
    INV(quiet(dev));
}

// ----- the five-communicator case --------------------------------------------------------------------------------------------

// BCCL-7I: a hub link negotiates through the same function, so the ring admission applies to it with the same decision and text on both ranks.
void test_ring_admission_on_the_hub_link()
{
    const std::string need = "16384 byte slots need 160 ring descriptors for 32 messages";
    for (std::uint32_t ring : {32u, 159u, kRxRingUnknown})
    {
        // Forced native: the creating communicator fails on both ranks with the explicit error; nothing was posted.
        MockDevice dev;
        Proc a = make_proc(dev, TransportMode::Native, true), b = make_proc(dev, TransportMode::Native, true);
        a.setup.link.slot_bytes = b.setup.link.slot_bytes = 16384;
        a.setup.factory = std::make_shared<MockFactory>(dev, false, ring, true); // process a is the Linux side; b reports "not applicable"
        auto w = make_world(a, b);
        INV(!w->ok());
        for (int p = 0; p < 2; ++p) INV(w->error[p].rfind("unsupported:", 0) == 0 && w->error[p].find(need) != std::string::npos);
        INV(dev.qa != nullptr && dev.qb != nullptr && dev.qa->recv_post_calls() == 0 && dev.qb->recv_post_calls() == 0 && dev.qa->send_post_calls() == 0 &&
            dev.qb->send_post_calls() == 0);
        INV(a.domain->counts().active == 0 && b.domain->counts().active == 0);
    }
    {
        // Auto: the same explicit error on both ranks (BCCL-7R); no communicator is created on TCP.
        MockDevice dev;
        Proc a = make_proc(dev, TransportMode::Auto, true), b = make_proc(dev, TransportMode::Auto, true);
        a.setup.link.slot_bytes = b.setup.link.slot_bytes = 16384;
        a.setup.factory = std::make_shared<MockFactory>(dev, false, 32, true);
        auto w = make_world(a, b);
        INV(!w->ok());
        for (int p = 0; p < 2; ++p) INV(w->error[p].rfind("unsupported:", 0) == 0 && w->error[p].find(need) != std::string::npos);
    }
    {
        // Exactly 160 admits it: one hub link, native on both ranks, 16 KiB slots unchanged.
        MockDevice dev;
        Proc a = make_proc(dev, TransportMode::Native, true), b = make_proc(dev, TransportMode::Native, true);
        a.setup.link.slot_bytes = b.setup.link.slot_bytes = 16384;
        a.setup.factory = std::make_shared<MockFactory>(dev, false, 160, true);
        auto w = make_world(a, b);
        INV(w->ok());
        if (w->ok()) INV(w->native(0) && w->native(1));
        INV(dev.open_calls == 2);
    }
    {
        // 4096-byte hub links are unchanged at any ring.
        MockDevice dev;
        Proc a = make_proc(dev, TransportMode::Native, true), b = make_proc(dev, TransportMode::Native, true);
        a.setup.factory = std::make_shared<MockFactory>(dev, false, kRxRingUnknown, true);
        auto w = make_world(a, b);
        INV(w->ok());
        if (w->ok()) INV(w->native(0) && w->native(1));
    }
}

void test_five_communicators_one_queue_pair()
{
    MockDevice dev;
    Proc a = make_proc(dev, TransportMode::Native, true), b = make_proc(dev, TransportMode::Native, true);
    std::vector<std::unique_ptr<World>> worlds;
    for (int k = 0; k < 5; ++k)
    {
        worlds.push_back(make_world(a, b, k % 2 == 1)); // the ranks swap sides from one communicator to the next
        INV(worlds.back()->ok());
        if (!worlds.back()->ok())
        {
            std::fprintf(stderr, "  create %d: %s | %s\n", k, worlds.back()->error[0].c_str(), worlds.back()->error[1].c_str());
            return;
        }
        INV(worlds.back()->native(0) && worlds.back()->native(1));
    }
    // One queue pair per process and peer, whatever the number of communicators; the registered memory is the two slot pools of that link.
    INV(dev.open_calls == 2);
    INV(dev.endpoints_alive == 2);
    INV(dev.fab.region_count() == 4);
    for (int k = 1; k < 5; ++k)
        for (int p = 0; p < 2; ++p) INV(worlds[k]->link(p) == worlds[0]->link(p));
    INV(a.domain->counts().active == 1 && b.domain->counts().active == 1);
    // Traffic of all five at once, on both ends, with different sizes.
    std::vector<std::thread> threads;
    std::atomic<int> bad{0};
    for (int k = 0; k < 5; ++k)
        threads.emplace_back([&, k] {
            if (!traffic(*worlds[k], 12, 700 + 300 * k, k)) ++bad;
        });
    for (auto &t : threads) t.join();
    INV(bad == 0);
    const auto stats = worlds[0]->link(0)->stats();
    INV(stats.data_bytes_sent > 100000 && stats.discarded_segments == 0);
    // The capability record shows no marker to the application.
    for (int p = 0; p < 2; ++p)
        for (std::size_t r = 0; r < 2; ++r)
            for (auto t : worlds[0]->comm[p]->capabilities().for_rank(r).transports) INV(boltccl::transport_kind_name(t) != "unknown");
    INV(dev.open_calls == 2); // nothing opened another queue pair while they ran
    worlds.clear();
    INV(quiet(dev)); // grace 0: the hub is closed with its last lease, everything released
    INV(a.domain->counts().active == 0 && b.domain->counts().active == 0 && a.domain->counts().failed == 0);
}

void test_sixteen_leases_and_the_seventeenth()
{
    for (const TransportMode mode : {TransportMode::Auto, TransportMode::Native})
    {
        MockDevice dev;
        Proc a = make_proc(dev, mode, true), b = make_proc(dev, mode, true);
        std::vector<std::unique_ptr<World>> worlds(16);
        std::vector<std::thread> threads;
        for (int k = 0; k < 16; ++k)
            threads.emplace_back([&, k] { worlds[k] = make_world(a, b, k % 3 == 0, 20000); }); // created at the same time, ranks on either side
        for (auto &t : threads) t.join();
        int native = 0;
        for (int k = 0; k < 16; ++k)
        {
            INV(worlds[k] && worlds[k]->ok());
            if (worlds[k] && worlds[k]->ok() && worlds[k]->native(0) && worlds[k]->native(1)) ++native;
        }
        INV(native == 16);
        INV(dev.open_calls == 2);
        // The pool is full: the seventeenth is refused with a reason. Native mode fails it; auto mode falls back to TCP on both ranks.
        auto extra = make_world(a, b);
        if (mode == TransportMode::Native)
        {
            INV(!extra->comm[0] && !extra->comm[1]);
            for (const auto &e : extra->error) INV(starts_with(e, "unsupported:") && contains(e, "no free channel pair"));
        }
        else
        {
            INV(extra->ok() && !extra->native(0) && !extra->native(1));
            std::atomic<bool> good{true};
            std::thread t([&] { good = traffic(*extra, 3); });
            t.join();
            INV(good);
        }
        INV(dev.open_calls == 2);
        // The sixteen still work, and one that is destroyed frees its pair for a new communicator.
        std::atomic<int> bad{0};
        std::vector<std::thread> workers;
        for (int k = 0; k < 16; ++k)
            workers.emplace_back([&, k] {
                if (!traffic(*worlds[k], 3, 500 + 50 * k)) ++bad;
            });
        for (auto &t : workers) t.join();
        INV(bad == 0);
        worlds[7].reset();
        auto again = make_world(a, b);
        INV(again->ok() && again->native(0) && again->native(1));
        INV(traffic(*again, 3));
        INV(dev.open_calls == 2);
        again.reset();
        extra.reset();
        worlds.clear();
        INV(quiet(dev));
    }
}

// ----- the default stays what it was ---------------------------------------------------------------------------------------

void test_off_by_default_and_mixed_peers()
{
    // Neither side asks: the first communicator is native, the second finds the queue pair taken (a mock device that has only one).
    MockDevice dev;
    Proc a = make_proc(dev, TransportMode::Auto, false), b = make_proc(dev, TransportMode::Auto, false);
    auto first = make_world(a, b);
    INV(first->ok() && first->native(0) && first->native(1));
    INV(a.domain->counts().active == 0 && a.domain->counts().creating == 0); // no hub code ran
    INV(traffic(*first, 3));
    // The second communicator finds the device's queue pair taken: native mode refuses it, auto mode uses TCP, both with the reason.
    {
        auto second = make_world(a, b);
        INV(second->ok() && !second->native(0) && !second->native(1) && traffic(*second, 2));
        Proc an = make_proc(dev, TransportMode::Native, false), bn = make_proc(dev, TransportMode::Native, false);
        auto refused = make_world(an, bn);
        INV(!refused->comm[0] && !refused->comm[1]);
        for (const auto &e : refused->error) INV(starts_with(e, "unsupported:") && contains(e, "queue pair limit"));
    }
    first.reset();
    INV(quiet(dev));
    // One side asks, the other does not: the old path, nothing sent that an old peer would not understand.
    Proc c = make_proc(dev, TransportMode::Auto, true), d = make_proc(dev, TransportMode::Auto, false);
    auto mixed = make_world(c, d);
    INV(mixed->ok() && mixed->native(0) && mixed->native(1));
    INV(c.domain->counts().active == 0 && d.domain->counts().active == 0);
    INV(!mixed->link(0)->leased() && !mixed->link(1)->leased());
    INV(traffic(*mixed, 3));
    mixed.reset();
    // The other way round.
    auto mixed2 = make_world(d, c);
    INV(mixed2->ok() && mixed2->native(0) && mixed2->native(1) && !mixed2->link(0)->leased());
    mixed2.reset();
    INV(quiet(dev));
    // Both ask, but the transport is TCP: no marker, no hub code, TCP data path.
    Proc e = make_proc(dev, TransportMode::Tcp, true), f = make_proc(dev, TransportMode::Tcp, true);
    auto tcp = make_world(e, f);
    INV(tcp->ok() && !tcp->native(0) && !tcp->native(1));
    INV(traffic(*tcp, 3));
    INV(dev.endpoints_alive == 0 && dev.fab.region_count() == 0); // TCP: no queue pair was opened for it
}

void test_environment_switches()
{
    auto set = [](const char *name, const char *value) { setenv(name, value, 1); };
    set("BOLTCCL_TRANSPORT", "auto");
    INV(!native_setup_from_environment().multi);
    set("BOLTCCL_NATIVE_MULTI", "1");
    NativeSetup s = native_setup_from_environment();
    INV(s.multi && s.hub_channels == 32 && s.hub_grace_ms == 2000);
    set("BOLTCCL_NATIVE_HUB_CHANNELS", "10");
    set("BOLTCCL_NATIVE_HUB_GRACE_MS", "0");
    s = native_setup_from_environment();
    INV(s.hub_channels == 10 && s.hub_grace_ms == 0);
    for (const auto &bad : std::vector<std::pair<const char *, const char *>>{{"BOLTCCL_NATIVE_MULTI", "2"},
                                                                              {"BOLTCCL_NATIVE_MULTI", "yes"},
                                                                              {"BOLTCCL_NATIVE_HUB_CHANNELS", "3"},
                                                                              {"BOLTCCL_NATIVE_HUB_CHANNELS", "9"},
                                                                              {"BOLTCCL_NATIVE_HUB_CHANNELS", "300"},
                                                                              {"BOLTCCL_NATIVE_HUB_GRACE_MS", "60001"},
                                                                              {"BOLTCCL_NATIVE_HUB_GRACE_MS", "-1"}})
    {
        const std::string saved_multi = "1";
        set("BOLTCCL_NATIVE_MULTI", saved_multi.c_str());
        set("BOLTCCL_NATIVE_HUB_CHANNELS", "10");
        set("BOLTCCL_NATIVE_HUB_GRACE_MS", "5");
        set(bad.first, bad.second);
        bool threw = false;
        try
        {
            (void)native_setup_from_environment();
        }
        catch (const boltccl::Error &e)
        {
            threw = e.code() == boltccl::ErrorCode::InvalidArgument;
        }
        INV(threw);
    }
    // In TCP mode none of it is read, so a bad value cannot break a TCP-only process.
    set("BOLTCCL_TRANSPORT", "tcp");
    set("BOLTCCL_NATIVE_MULTI", "banana");
    INV(!native_setup_from_environment().multi);
    unsetenv("BOLTCCL_TRANSPORT");
    INV(!native_setup_from_environment().multi);
    unsetenv("BOLTCCL_NATIVE_MULTI");
    unsetenv("BOLTCCL_NATIVE_HUB_CHANNELS");
    unsetenv("BOLTCCL_NATIVE_HUB_GRACE_MS");
}

// ----- isolation -------------------------------------------------------------------------------------------------------------

void test_abort_of_one_communicator_leaves_the_others()
{
    MockDevice dev;
    Proc a = make_proc(dev, TransportMode::Native, true), b = make_proc(dev, TransportMode::Native, true);
    std::vector<std::unique_ptr<World>> worlds;
    for (int k = 0; k < 5; ++k) worlds.push_back(make_world(a, b, k % 2 == 1));
    for (auto &w : worlds)
    {
        INV(w->ok());
        if (!w->ok()) return;
    }
    // Communicator 2 is aborted from one side while the others keep working.
    std::atomic<bool> stop{false}, others_good{true};
    std::vector<std::thread> threads;
    for (int k : {0, 1, 3, 4})
        threads.emplace_back([&, k] {
            while (!stop && others_good)
                if (!traffic(*worlds[k], 2, 800 + k)) others_good = false;
        });
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    // Large collectives in flight on both ranks of the doomed communicator at the moment of the abort. (That the data still on its way is
    // consumed and dropped, the discard rule, is asserted at the link level, where the latency is controlled; the mock fabric here has none.)
    std::vector<float> v(6000000, 1.0f), u(6000000, 1.0f);
    auto pending = worlds[2]->comm[0]->all_reduce(view(v), view(v), v.size(), DataType::Float32, ReduceOp::Sum);
    auto pending1 = worlds[2]->comm[1]->all_reduce(view(u), view(u), u.size(), DataType::Float32, ReduceOp::Sum);
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    INV(!pending.is_completed() && !pending1.is_completed());
    worlds[2]->comm[1]->abort("test abort");
    pending.wait();
    pending1.wait();
    INV(pending.has_error() && pending1.has_error());
    INV(eventually([&] { return worlds[2]->comm[0]->failed() && worlds[2]->comm[1]->failed(); }));
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    stop = true;
    for (auto &t : threads) t.join();
    INV(others_good);
    for (int k : {0, 1, 3, 4}) INV(!worlds[k]->comm[0]->failed() && !worlds[k]->comm[1]->failed());
    INV(!worlds[0]->link(0)->failed() && !worlds[0]->link(1)->failed()); // the link itself never noticed
    INV(a.domain->counts().active == 1 && a.domain->counts().failed == 0);
    // Destroying the aborted communicator frees its pair, and a new one uses it.
    worlds[2].reset();
    auto fresh = make_world(a, b);
    INV(fresh->ok() && fresh->native(0) && fresh->native(1) && traffic(*fresh, 3));
    INV(dev.open_calls == 2);
    INV(traffic(*worlds[0], 3));
}

void test_communicator_destroyed_on_one_side_only()
{
    MockDevice dev;
    Proc a = make_proc(dev, TransportMode::Native, true), b = make_proc(dev, TransportMode::Native, true);
    auto w1 = make_world(a, b), w2 = make_world(a, b);
    INV(w1->ok() && w2->ok());
    if (!w1->ok() || !w2->ok()) return;
    std::vector<float> v(3000, 1.0f);
    auto pending = w1->comm[1]->all_reduce(view(v), view(v), v.size(), DataType::Float32, ReduceOp::Sum);
    w1->comm[0].reset(); // one process drops its end while the other waits on a collective
    pending.wait();
    INV(pending.has_error());
    INV(traffic(*w2, 5));
    INV(!w2->link(0)->failed());
    w1.reset();
    INV(traffic(*w2, 3));
}

void test_receive_size_mismatch_stays_with_its_communicator()
{
    // At world 2 the core has no descriptor, so a size mismatch is found at the frame header. On a hub that is one communicator's abort,
    // with the combined framed receive (the default; the rejection closes the channel, counted by the link) and with the plain receive.
    for (const bool combined : {true, false})
    {
        g_current = combined ? "receive_size_mismatch_stays_with_its_communicator (combined)" : "receive_size_mismatch_stays_with_its_communicator (plain)";
        MockDevice dev;
        Proc a = make_proc(dev, TransportMode::Native, true), b = make_proc(dev, TransportMode::Native, true);
        a.setup.link.combined_framed_recv = combined;
        b.setup.link.combined_framed_recv = combined;
        auto bad = make_world(a, b), good = make_world(a, b);
        INV(bad->ok() && good->ok());
        if (!bad->ok() || !good->ok()) return;
        std::vector<std::uint8_t> out(100000, 1), in(50000, 0xa5);
        auto ws = bad->comm[0]->send(BufferView{MemoryKind::Host, out.data(), out.size(), 0}, out.size(), DataType::UInt8, bad->peer_rank(0));
        auto wr = bad->comm[1]->recv(BufferView{MemoryKind::Host, in.data(), in.size(), 0}, in.size(), DataType::UInt8, bad->peer_rank(1));
        wr.wait();
        ws.wait();
        INV(wr.has_error());
        INV(eventually([&] { return bad->comm[0]->failed() && bad->comm[1]->failed(); }));
        INV(in == std::vector<std::uint8_t>(50000, 0xa5));
        INV(traffic(*good, 5));
        INV(!good->link(0)->failed() && !good->link(1)->failed());
        INV(bad->link(1)->stats().head_rejections_leased == (combined ? 1u : 0u));
    }
}

// The hub's link inherits the report prefix, is destroyed with its last communicator, and writes what it ran: hub flag, receive path, and the rejection it counted (the record the hardware
// gate's rejection step is judged by).
void test_hub_link_report_records_a_rejection()
{
    const std::string prefix = (std::filesystem::temp_directory_path() / ("boltccl-hub-report-test-" + std::to_string(static_cast<long>(::getpid())))).string();
    const std::string path = prefix + "." + std::to_string(static_cast<long>(::getpid()));
    std::filesystem::remove(path);
    for (const bool combined : {true, false})
    {
        g_current = combined ? "hub_link_report_records_a_rejection (combined)" : "hub_link_report_records_a_rejection (plain)";
        {
            MockDevice dev;
            Proc a = make_proc(dev, TransportMode::Native, true), b = make_proc(dev, TransportMode::Native, true);
            for (Proc *p : {&a, &b})
            {
                p->setup.link.combined_framed_recv = combined;
                p->setup.link.report_prefix = prefix;
            }
            auto bad = make_world(a, b), good = make_world(a, b);
            INV(bad->ok() && good->ok());
            if (!bad->ok() || !good->ok()) return;
            std::vector<std::uint8_t> out(100000, 1), in(50000, 0xa5);
            auto ws = bad->comm[0]->send(BufferView{MemoryKind::Host, out.data(), out.size(), 0}, out.size(), DataType::UInt8, bad->peer_rank(0));
            auto wr = bad->comm[1]->recv(BufferView{MemoryKind::Host, in.data(), in.size(), 0}, in.size(), DataType::UInt8, bad->peer_rank(1));
            wr.wait();
            ws.wait();
            INV(eventually([&] { return bad->comm[0]->failed() && bad->comm[1]->failed(); }));
            INV(traffic(*good, 3));
            bad.reset();
            good.reset();
            INV(eventually([&] { return a.domain->counts().active == 0 && b.domain->counts().active == 0; }));
        }
        std::ifstream in(path);
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        INV(contains(text, combined ? "{\"event\":\"open\",\"leased\":1,\"combined_framed_recv\":1" : "{\"event\":\"open\",\"leased\":1,\"combined_framed_recv\":0"));
        INV(contains(text, "{\"event\":\"close\",\"leased\":1"));
        INV(!contains(text, "\"leased\":0"));
        // the rejections counted by the closing links: one with the combined receive (at the receiving end), none with the plain receive
        std::size_t total = 0, at = 0;
        while ((at = text.find("\"head_rejections_leased\":", at)) != std::string::npos)
        {
            at += 25; // the length of the key and its colon
            total += static_cast<std::size_t>(std::strtoul(text.c_str() + at, nullptr, 10));
        }
        INV(total == (combined ? 1u : 0u));
        INV(contains(text, "\"event\":\"first_framed_recv\"") == combined);
        std::filesystem::remove(path);
    }
}

// ----- failure of the link ---------------------------------------------------------------------------------------------------

void test_link_failure_reaches_every_communicator_then_recovers()
{
    MockDevice dev;
    Proc a = make_proc(dev, TransportMode::Native, true), b = make_proc(dev, TransportMode::Native, true);
    for (Proc *p : {&a, &b})
    {
        p->setup.link.heartbeat_interval_ms = 50;
        p->setup.link.failure_threshold_ms = 400;
        p->setup.link.no_progress_timeout_ms = 400;
    }
    std::vector<std::unique_ptr<World>> worlds;
    for (int k = 0; k < 4; ++k) worlds.push_back(make_world(a, b, k % 2 == 1));
    for (auto &w : worlds)
    {
        INV(w->ok());
        if (!w->ok()) return;
    }
    INV(traffic(*worlds[0], 2));
    dev.qa->kill_peer_silently(); // the data path goes quiet; the IP control paths stay up
    std::vector<std::vector<float>> v(4, std::vector<float>(4000, 1.0f));
    std::vector<boltccl::Work> works;
    for (int k = 0; k < 4; ++k) works.push_back(worlds[k]->comm[0]->all_reduce(view(v[k]), view(v[k]), v[k].size(), DataType::Float32, ReduceOp::Sum));
    for (auto &w : works)
    {
        w.wait();
        INV(w.has_error());
    }
    for (auto &w : worlds) INV(eventually([&] { return w->comm[0]->failed() && w->comm[1]->failed(); }));
    // The hub is failed and in use: a new communicator is refused with the reason (auto mode would use TCP).
    {
        auto refused = make_world(a, b);
        INV(!refused->ok());
        for (const auto &e : refused->error) INV(starts_with(e, "unsupported:") && contains(e, "failed"));
    }
    INV(a.domain->counts().failed + b.domain->counts().failed >= 1);
    // Once every communicator on it is gone the hub is released (it left no quarantined slot), and a new hub can be opened.
    worlds.clear();
    INV(eventually([&] { return a.domain->counts().failed == 0 && b.domain->counts().failed == 0 && a.domain->counts().permanent == 0; }));
    auto next = make_world(a, b);
    INV(next->ok() && next->native(0) && next->native(1));
    if (next->ok()) INV(traffic(*next, 2));
}

// A hub whose link failed with a send slot the device may still own can never release its pools: the slot is permanent for the process. The
// next communicator is refused with the reason (auto mode uses TCP) and the device is not opened again for that peer.
// The pools of such a hub are never freed, on purpose: LeakSanitizer reports them for this test alone (run it with detect_leaks=0).
void test_permanent_failed_hub()
{
    for (const TransportMode mode : {TransportMode::Native, TransportMode::Auto})
    {
        // How many send slots are in flight when the link gives up depends on timing; the scenario is repeated (on a fresh device) until at
        // least one side was left with one, and what each side does is checked against its own count.
        bool reached = false;
        for (int attempt = 0; attempt < 8 && !reached; ++attempt)
        {
            MockDevice dev;
            Proc a = make_proc(dev, mode, true), b = make_proc(dev, mode, true);
            for (Proc *p : {&a, &b})
            {
                p->setup.link.heartbeat_interval_ms = 50;
                p->setup.link.failure_threshold_ms = 300;
                p->setup.link.no_progress_timeout_ms = 300;
            }
            auto w = make_world(a, b);
            INV(w->ok() && w->native(0));
            if (!w->ok()) return;
            // Large sends are in flight when the device stops completing them: their send slots stay with the device.
            dev.qa->hold_completions(true);
            dev.qb->hold_completions(true);
            std::vector<float> v(2000000, 1.0f), u(2000000, 1.0f);
            auto w0 = w->comm[0]->all_reduce(view(v), view(v), v.size(), DataType::Float32, ReduceOp::Sum);
            auto w1 = w->comm[1]->all_reduce(view(u), view(u), u.size(), DataType::Float32, ReduceOp::Sum);
            w0.wait();
            w1.wait();
            INV(w0.has_error() && w1.has_error());
            w.reset();
            // Once the hubs have been torn down each side either holds a permanent tombstone (a slot was left with the device) or nothing.
            const auto settled = [](const Proc &p) {
                const auto c = p.domain->counts();
                return c.active == 0 && c.closing == 0 && c.creating == 0 && c.failed == 0;
            };
            INV(eventually([&] { return settled(a) && settled(b); }));
            INV(a.domain->counts().permanent <= 1 && b.domain->counts().permanent <= 1);
            if (a.domain->counts().permanent + b.domain->counts().permanent == 0) continue;
            reached = true;
            const int opens = dev.open_calls;
            auto next = make_world(a, b);
            if (mode == TransportMode::Native)
            {
                INV(!next->comm[0] && !next->comm[1]);
                for (const auto &e : next->error) INV(starts_with(e, "unsupported:") && contains(e, "cannot be reclaimed"));
            }
            else
            {
                INV(next->ok() && !next->native(0) && !next->native(1) && traffic(*next, 2));
            }
            INV(dev.open_calls == opens); // the device was not opened again
        }
        INV(reached);
    }
}

void test_auto_mode_falls_back_to_tcp_when_the_hub_is_failed()
{
    MockDevice dev;
    Proc a = make_proc(dev, TransportMode::Auto, true), b = make_proc(dev, TransportMode::Auto, true);
    for (Proc *p : {&a, &b})
    {
        p->setup.link.heartbeat_interval_ms = 50;
        p->setup.link.failure_threshold_ms = 400;
        p->setup.link.no_progress_timeout_ms = 400;
    }
    auto w = make_world(a, b);
    INV(w->ok() && w->native(0));
    if (!w->ok()) return;
    dev.qa->kill_peer_silently();
    std::vector<float> v(2000, 1.0f);
    auto work = w->comm[0]->all_reduce(view(v), view(v), v.size(), DataType::Float32, ReduceOp::Sum);
    work.wait();
    INV(work.has_error());
    INV(eventually([&] { return w->comm[0]->failed() && w->comm[1]->failed(); }));
    auto next = make_world(a, b); // the hub is still in use by `w`
    INV(next->ok() && !next->native(0) && !next->native(1));
    INV(traffic(*next, 3));
}

void test_peer_process_restart_gets_a_new_hub()
{
    MockDevice dev;
    Proc a = make_proc(dev, TransportMode::Native, true);
    {
        Proc b = make_proc(dev, TransportMode::Native, true);
        auto w = make_world(a, b);
        INV(w->ok() && w->native(0) && traffic(*w, 2));
    }
    INV(quiet(dev));
    // The peer process comes back with a new instance id (and a new registry): a new hub, not the old key.
    Proc b2 = make_proc(dev, TransportMode::Native, true);
    auto w2 = make_world(a, b2);
    INV(w2->ok() && w2->native(0) && w2->native(1) && traffic(*w2, 2));
    INV(a.domain->hubs_created() == 2);
}

// ----- creation ----------------------------------------------------------------------------------------------------------------

void test_concurrent_creation_in_opposite_orders()
{
    for (int round = 0; round < 25; ++round)
    {
        MockDevice dev;
        Proc a = make_proc(dev, TransportMode::Native, true), b = make_proc(dev, TransportMode::Native, true);
        std::unique_ptr<World> x, y, z;
        // Three communicators, started together; their ranks sit on opposite sides, so the two processes see the creation requests in
        // different orders.
        std::thread tx([&] { x = make_world(a, b, false, 15000); });
        std::thread ty([&] { y = make_world(a, b, true, 15000); });
        z = make_world(a, b, round % 2 == 0, 15000);
        tx.join();
        ty.join();
        INV(x->ok() && y->ok() && z->ok());
        if (!(x->ok() && y->ok() && z->ok()))
        {
            for (auto *w : {x.get(), y.get(), z.get()}) std::fprintf(stderr, "  round %d: %s | %s\n", round, w->error[0].c_str(), w->error[1].c_str());
            return;
        }
        INV(x->native(0) && y->native(1) && z->native(0));
        INV(dev.open_calls == 2); // never a second device open
        INV(traffic(*x, 2) && traffic(*y, 2) && traffic(*z, 2));
    }
}

void test_failed_creation_is_abandoned_cleanly()
{
    MockDevice dev;
    Proc a = make_proc(dev, TransportMode::Auto, true), b = make_proc(dev, TransportMode::Auto, true);
    dev.fail_open = true; // the device cannot be opened: both ranks fall back to TCP together
    auto tcp = make_world(a, b);
    INV(tcp->ok() && !tcp->native(0) && !tcp->native(1) && traffic(*tcp, 2));
    INV(a.domain->counts().creating == 0 && b.domain->counts().creating == 0 && a.domain->counts().active == 0);
    dev.fail_open = false; // the claim was released: the next communicator creates the hub
    auto native = make_world(a, b);
    INV(native->ok() && native->native(0) && native->native(1) && traffic(*native, 2));
    dev.fail_connect = true; // a second hub is not needed: the existing one is joined
    auto joined = make_world(a, b);
    INV(joined->ok() && joined->native(0) && joined->native(1));
    dev.fail_connect = false;
    // In native mode the same failure fails both ranks with a reason.
    MockDevice dev2;
    Proc c = make_proc(dev2, TransportMode::Native, true), d = make_proc(dev2, TransportMode::Native, true);
    dev2.fail_open = true;
    auto failed = make_world(c, d);
    INV(!failed->comm[0] && !failed->comm[1]);
    for (const auto &e : failed->error) INV(starts_with(e, "unsupported:"));
    INV(c.domain->counts().creating == 0 && d.domain->counts().creating == 0);
    dev2.fail_open = false;
    auto ok = make_world(c, d);
    INV(ok->ok() && ok->native(0));
}


int count_of_text(const std::string &hay, const std::string &needle)
{
    int n = 0;
    for (std::size_t at = hay.find(needle); at != std::string::npos; at = hay.find(needle, at + 1)) ++n;
    return n;
}

// BoltCCL lifecycle candidate: a fallback to TCP is visible in the shipped default profile without BOLTCCL_PROFILE_REPORT, on both ranks and for the hub as well as a session of its own.
// A quarantined Linux path is named only when the reason says so, never for another failure. The decision is made once, at initial selection: nothing here switches a communicator.
void test_fallback_is_visible_without_the_report_switch()
{
    ::unsetenv("BOLTCCL_PROFILE_REPORT");
    for (const bool hub : {false, true})
    {
        MockDevice dev;
        Proc a = make_proc(dev, TransportMode::Auto, hub), b = make_proc(dev, TransportMode::Auto, hub);
        a.setup.profile_implicit = b.setup.profile_implicit = true; // BOLTCCL_TRANSPORT unset: the shipped default profile
        dev.fail_open = true;
        // a failure that is not established as a quarantine: the plain notice, once per rank, with the reason, and no quarantine claim
        dev.open_failure_reason = "ibv_create_qp failed: Input/output error";
        StderrCapture plain;
        auto tcp = make_world(a, b);
        const std::string text = plain.finish();
        INV(tcp->ok() && !tcp->native(0) && !tcp->native(1) && traffic(*tcp, 2));
        INV(text.find("boltccl: rank 0 uses TCP with rank 1") != std::string::npos && text.find("boltccl: rank 1 uses TCP with rank 0") != std::string::npos);
        INV(text.find("Input/output error") != std::string::npos && text.find("quarantine") == std::string::npos && text.find("WARNING") == std::string::npos);
        // a reason that names the quarantine: the specific warning on both ranks, with the recovery and the second-route requirement
        dev.open_failure_reason = std::string(kQuarantineReasonPrefix) + "ibv_create_qp refused (isolation uncertain=1 tainted=0)";
        StderrCapture quarantine;
        auto tcp2 = make_world(a, b);
        const std::string q = quarantine.finish();
        INV(tcp2->ok() && !tcp2->native(0) && !tcp2->native(1) && traffic(*tcp2, 2));
        INV(count_of_text(q, "WARNING: rank 0 uses TCP with rank 1") == 1 && count_of_text(q, "WARNING: rank 1 uses TCP with rank 0") == 1);
        INV(q.find("management LAN") != std::string::npos && q.find("native-verbs.md") != std::string::npos);
        // only ONE rank's device is quarantined: the other rank, whose own device is fine, names the quarantine from the peer's reason in the record
        {
            MockDevice dev1;
            Proc c = make_proc(dev1, TransportMode::Auto, hub), d = make_proc(dev1, TransportMode::Auto, hub);
            c.setup.profile_implicit = d.setup.profile_implicit = true;
            c.setup.factory = std::make_shared<MockFactory>(dev1, /*fail=*/true); // only this rank's open fails
            dev1.open_failure_reason = std::string(kQuarantineReasonPrefix) + "ibv_create_qp refused (isolation uncertain=1 tainted=0)";
            StderrCapture one;
            auto w = make_world(c, d);
            const std::string t = one.finish();
            INV(w->ok() && !w->native(0) && !w->native(1) && traffic(*w, 2));
            INV(count_of_text(t, "WARNING: rank 0 uses TCP with rank 1") == 1 && count_of_text(t, "WARNING: rank 1 uses TCP with rank 0") == 1); // rank 1 learns it from the record
            INV(count_of_text(t, "rank 0: path quarantined") == 1 && count_of_text(t, "ibv_create_qp refused") == 2);
        }
        dev.fail_open = false;
        // no failure: no notice at all, and the communicators are native
        StderrCapture quiet;
        auto native = make_world(a, b);
        const std::string none = quiet.finish();
        INV(native->ok() && native->native(0) && native->native(1) && none.find("uses TCP") == std::string::npos);
        // a link that fails after communication began fails the communicator: it is not switched to TCP, and nothing is printed as a fallback
        StderrCapture later;
        native->comm[0]->abort("test: failure after communication began");
        native->comm[1]->abort("test: failure after communication began");
        const std::string after = later.finish();
        INV(after.find("uses TCP") == std::string::npos);
        INV(native->native(0) && native->native(1)); // still the native link: a communicator is never moved to another transport
    }
}

// Ordinary TCP-only configurations are silent: BOLTCCL_TRANSPORT=tcp on both ranks, a build or host that offers no native (no factory), and a native-capable rank paired with a TCP-only
// peer that the user chose deliberately is NOT silent (native was available on one rank): covered by the previous test.
void test_ordinary_tcp_only_configurations_are_silent()
{
    ::unsetenv("BOLTCCL_PROFILE_REPORT");
    for (bool hub : {false, true})
    {
        MockDevice dev;
        {
            Proc a = make_proc(dev, TransportMode::Tcp, hub), b = make_proc(dev, TransportMode::Tcp, hub);
            StderrCapture cap;
            auto w = make_world(a, b);
            const std::string t = cap.finish();
            INV(w->ok() && !w->native(0) && !w->native(1) && traffic(*w, 2));
            INV(t.find("uses TCP") == std::string::npos && t.find("WARNING") == std::string::npos);
        }
        {
            Proc a = make_proc(dev, TransportMode::Auto, hub), b = make_proc(dev, TransportMode::Auto, hub);
            a.setup.factory.reset(); b.setup.factory.reset(); // no native support in the build, or no RDMA device in the implicit default profile
            a.setup.profile_implicit = b.setup.profile_implicit = true;
            StderrCapture cap;
            auto w = make_world(a, b);
            const std::string t = cap.finish();
            INV(w->ok() && !w->native(0) && !w->native(1) && traffic(*w, 2));
            INV(t.find("uses TCP") == std::string::npos && t.find("WARNING") == std::string::npos);
        }
    }
}

// This rank offers native and the peer does not: TCP is used and the offering rank says so; the rank that offers nothing prints nothing.
void test_fallback_notice_when_the_peer_does_not_offer_native()
{
    ::unsetenv("BOLTCCL_PROFILE_REPORT");
    MockDevice dev;
    Proc a = make_proc(dev, TransportMode::Auto, false), b = make_proc(dev, TransportMode::Tcp, false);
    a.setup.profile_implicit = false; // an explicit BOLTCCL_TRANSPORT=auto: the rank that asked for native says that the peer does not offer it
    StderrCapture cap;
    auto w = make_world(a, b);
    const std::string t = cap.finish();
    INV(w->ok() && !w->native(0) && !w->native(1) && traffic(*w, 2));
    INV(count_of_text(t, "boltccl: rank 0 uses TCP with rank 1") == 1 && t.find("does not offer native transport") != std::string::npos);
    INV(t.find("boltccl: rank 1 uses TCP") == std::string::npos);
}

// The implicit default profile stays silent when this rank's own host has no Verbs device (a Mac without the Thunderbolt RDMA device) and when the peer offers nothing; an explicit auto does not.
void test_no_device_and_non_offering_peer_are_silent_in_the_implicit_profile()
{
    ::unsetenv("BOLTCCL_PROFILE_REPORT");
    const std::string none = std::string(kNoDeviceReason) + " (the administrator must arm the Thunderbolt path and attach the device; BoltCCL never does that)";
    for (bool hub : {false, true})
    {
        {   // both ranks without a device, implicit: silent
            MockDevice dev;
            Proc a = make_proc(dev, TransportMode::Auto, hub), b = make_proc(dev, TransportMode::Auto, hub);
            a.setup.profile_implicit = b.setup.profile_implicit = true;
            dev.fail_open = true; dev.open_failure_reason = none;
            StderrCapture cap;
            auto w = make_world(a, b);
            const std::string t = cap.finish();
            INV(w->ok() && !w->native(0) && !w->native(1) && traffic(*w, 2));
            INV(t.find("uses TCP") == std::string::npos && t.find("WARNING") == std::string::npos);
        }
        {   // the same, explicit auto: said on both ranks
            MockDevice dev;
            Proc a = make_proc(dev, TransportMode::Auto, hub), b = make_proc(dev, TransportMode::Auto, hub);
            a.setup.profile_implicit = b.setup.profile_implicit = false;
            dev.fail_open = true; dev.open_failure_reason = none;
            StderrCapture cap;
            auto w = make_world(a, b);
            const std::string t = cap.finish();
            INV(w->ok() && !w->native(0) && !w->native(1));
            INV(count_of_text(t, "boltccl: rank 0 uses TCP with rank 1") == 1 && count_of_text(t, "boltccl: rank 1 uses TCP with rank 0") == 1);
        }
        {   // only rank 0 has no device: rank 0 (its own host has none) is silent, rank 1 (native was available here) says why
            MockDevice dev0, dev1;
            Proc a = make_proc(dev0, TransportMode::Auto, hub), b = make_proc(dev1, TransportMode::Auto, hub);
            a.setup.profile_implicit = b.setup.profile_implicit = true;
            dev0.fail_open = true; dev0.open_failure_reason = none;
            StderrCapture cap;
            auto w = make_world(a, b);
            const std::string t = cap.finish();
            INV(w->ok() && !w->native(0) && !w->native(1) && traffic(*w, 2));
            INV(t.find("boltccl: rank 0 uses TCP") == std::string::npos && count_of_text(t, "boltccl: rank 1 uses TCP with rank 0") == 1 && t.find("no Verbs device") != std::string::npos);
        }
        {   // implicit, this rank has native, the peer offers nothing: an ordinary TCP-only pair, silent
            MockDevice dev;
            Proc a = make_proc(dev, TransportMode::Auto, hub), b = make_proc(dev, TransportMode::Tcp, hub);
            a.setup.profile_implicit = true;
            StderrCapture cap;
            auto w = make_world(a, b);
            const std::string t = cap.finish();
            INV(w->ok() && !w->native(0) && !w->native(1) && traffic(*w, 2));
            INV(t.find("uses TCP") == std::string::npos);
        }
    }
}

void test_slow_set_up_is_bounded()
{
    MockDevice dev;
    Proc a = make_proc(dev, TransportMode::Native, true), b = make_proc(dev, TransportMode::Native, true);
    dev.second_open_delay_ms = 2500;
    const auto start = std::chrono::steady_clock::now();
    auto w = make_world(a, b, false, 1000);
    INV(!w->comm[0] && !w->comm[1]);
    INV(std::chrono::steady_clock::now() - start < std::chrono::milliseconds(8000));
    INV(a.domain->counts().creating == 0 && b.domain->counts().creating == 0);
    INV(eventually([&] { return dev.fab.region_count() == 0 && dev.endpoints_alive == 0; }));
}

void test_idle_hub_is_kept_for_the_grace_period_then_closed()
{
    MockDevice dev;
    Proc a = make_proc(dev, TransportMode::Native, true, 400), b = make_proc(dev, TransportMode::Native, true, 400);
    {
        auto w = make_world(a, b);
        INV(w->ok() && traffic(*w, 2));
    }
    INV(dev.open_calls == 2 && dev.endpoints_alive == 2); // idle, still there
    {
        auto w = make_world(a, b); // sequential creation reuses it
        INV(w->ok() && w->native(0) && traffic(*w, 2));
    }
    INV(dev.open_calls == 2);
    INV(eventually([&] { return dev.endpoints_alive == 0 && dev.fab.region_count() == 0; }, 6000)); // after the grace period it is closed
    INV(a.domain->counts().active == 0 && b.domain->counts().active == 0 && b.domain->counts().closing == 0);
    auto w = make_world(a, b); // and a later communicator makes a new one
    INV(w->ok() && w->native(0) && traffic(*w, 2));
    INV(dev.open_calls == 4);
}

void test_new_communicator_right_after_the_last_one_closed()
{
    // With no grace the hub closes with its last lease; the next creation must wait for the queue pair to be released, not open a second.
    MockDevice dev;
    Proc a = make_proc(dev, TransportMode::Native, true), b = make_proc(dev, TransportMode::Native, true);
    for (int i = 0; i < 6; ++i)
    {
        auto w = make_world(a, b, i % 2 == 1);
        INV(w->ok() && w->native(0) && w->native(1));
        if (!w->ok())
        {
            std::fprintf(stderr, "  round %d: %s | %s\n", i, w->error[0].c_str(), w->error[1].c_str());
            return;
        }
        INV(traffic(*w, 1));
        INV(dev.endpoints_alive <= 2);
    }
    INV(dev.open_calls == 12);
    INV(quiet(dev));
}

// ----- shape of the resources --------------------------------------------------------------------------------------------------

void test_resource_ownership()
{
    MockDevice dev;
    Proc a = make_proc(dev, TransportMode::Native, true), b = make_proc(dev, TransportMode::Native, true, 0, 8);
    std::vector<std::unique_ptr<World>> worlds;
    for (int k = 0; k < 4; ++k) worlds.push_back(make_world(a, b)); // the smaller pool of the two sides (8 channels, 4 leases) wins
    for (auto &w : worlds) INV(w->ok());
    INV(worlds[0]->link(0)->channel_count() == 8 && worlds[0]->link(1)->channel_count() == 8);
    INV(dev.fab.region_count() == 4 && dev.open_calls == 2);
    auto full = make_world(a, b);
    INV(!full->comm[0] && !full->comm[1]); // pool exhausted: refused, nothing else opened
    INV(dev.fab.region_count() == 4 && dev.open_calls == 2);
    worlds.clear();
    INV(quiet(dev));
}

} // namespace

int main(int argc, char **argv)
{
    static const Test tests[] = {
        {"hub_records", test_hub_records},
        {"bootstrap_bytes_unchanged", test_bootstrap_bytes_unchanged},
        {"ring_admission_on_the_hub_link", test_ring_admission_on_the_hub_link},
        {"five_communicators_one_queue_pair", test_five_communicators_one_queue_pair},
        {"peer_abort_event_reaches_the_lease", test_peer_abort_event_reaches_the_lease},
        {"many_outstanding_operations", test_many_outstanding_operations},
        {"sixteen_leases_and_the_seventeenth", test_sixteen_leases_and_the_seventeenth},
        {"off_by_default_and_mixed_peers", test_off_by_default_and_mixed_peers},
        {"environment_switches", test_environment_switches},
        {"abort_of_one_communicator_leaves_the_others", test_abort_of_one_communicator_leaves_the_others},
        {"communicator_destroyed_on_one_side_only", test_communicator_destroyed_on_one_side_only},
        {"receive_size_mismatch_stays_with_its_communicator", test_receive_size_mismatch_stays_with_its_communicator},
        {"hub_link_report_records_a_rejection", test_hub_link_report_records_a_rejection},
        {"link_failure_reaches_every_communicator_then_recovers", test_link_failure_reaches_every_communicator_then_recovers},
        {"permanent_failed_hub", test_permanent_failed_hub},
        {"auto_mode_falls_back_to_tcp_when_the_hub_is_failed", test_auto_mode_falls_back_to_tcp_when_the_hub_is_failed},
        {"peer_process_restart_gets_a_new_hub", test_peer_process_restart_gets_a_new_hub},
        {"concurrent_creation_in_opposite_orders", test_concurrent_creation_in_opposite_orders},
        {"failed_creation_is_abandoned_cleanly", test_failed_creation_is_abandoned_cleanly},
        {"fallback_is_visible_without_the_report_switch", test_fallback_is_visible_without_the_report_switch},
        {"ordinary_tcp_only_configurations_are_silent", test_ordinary_tcp_only_configurations_are_silent},
        {"fallback_notice_when_the_peer_does_not_offer_native", test_fallback_notice_when_the_peer_does_not_offer_native},
        {"no_device_and_non_offering_peer_are_silent_in_the_implicit_profile", test_no_device_and_non_offering_peer_are_silent_in_the_implicit_profile},
        {"slow_set_up_is_bounded", test_slow_set_up_is_bounded},
        {"registry_destroyed_while_a_hub_is_in_grace", test_registry_destroyed_while_a_hub_is_in_grace},
        {"idle_hub_is_kept_for_the_grace_period_then_closed", test_idle_hub_is_kept_for_the_grace_period_then_closed},
        {"new_communicator_right_after_the_last_one_closed", test_new_communicator_right_after_the_last_one_closed},
        {"resource_ownership", test_resource_ownership},
    };
    return run_tests(tests, sizeof tests / sizeof tests[0], argc, argv);
}
