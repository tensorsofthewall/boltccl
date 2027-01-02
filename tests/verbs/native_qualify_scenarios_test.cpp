// The hardware qualification scenarios, run offline: two ranks as threads over the mock Verbs fabric.
#include "mock_native.hpp"
#include "qual_scenarios.hpp"

using namespace verbs_test;

namespace
{

class Factory final : public NativeFactory
{
public:
    explicit Factory(MockDevice &d) : dev_(d) {}
    std::unique_ptr<NativeEndpoint> open(const NativeDeviceSelector &, const NativeQueueSizes &, std::string &) override
    {
        std::lock_guard<std::mutex> lock(dev_.mutex);
        if (dev_.opened % 2 == 0)
        {
            auto p = dev_.fab.make_pair();
            dev_.qa = p.first;
            dev_.qb = p.second;
        }
        TestQp *qp = dev_.opened % 2 == 0 ? dev_.qa : dev_.qb;
        ++dev_.opened;
        return std::make_unique<MockEndpoint>(dev_, qp, static_cast<std::uint32_t>(dev_.opened));
    }

private:
    MockDevice &dev_;
};

void run(const std::vector<std::string> &names, bool corrupt, int expected_failing_ranks, std::uint16_t port)
{
    MockDevice dev;
    NativeSetup setup;
    setup.mode = TransportMode::Native;
    setup.factory = std::make_shared<Factory>(dev);
    std::atomic<int> failing{0};
    auto rank = [&](int me) {
        boltccl::CommunicatorOptions o;
        o.rank = static_cast<std::size_t>(me);
        o.peers = {{"127.0.0.1", port}, {"127.0.0.1", static_cast<std::uint16_t>(port + 1)}};
        g_native_setup_override = &setup;
        auto com = boltccl::Communicator::create(o);
        g_native_setup_override = nullptr;
        qual::Options opt;
        opt.big = 2u << 20;
        opt.seconds = 1;
        opt.corrupt = corrupt;
        qual::Run r{*com, me, opt};
        for (const auto &n : names) qual::run_scenario(n, r);
        qual::print_link(r);
        INV(r.checks > 0);
        if (r.failures != 0) ++failing;
    };
    std::thread t([&] { rank(1); });
    rank(0);
    t.join();
    INV(failing == expected_failing_ranks);
    const FabricStats fs = dev.fab.stats();
    INV(fs.len_errors == 0);
}

// The ports (control P, data P+1000) lie BELOW the kernel's ephemeral range (32768 and up): inside it, a socket of any other test or process can hold them (BCCL-7R finding).
void test_traffic() { run({"barrier", "p2p", "split", "coll", "mixed", "idle"}, false, 0, 24100); }
void test_abort() { run({"abort"}, false, 0, 24104); }
void test_corruption_is_seen() { run({"p2p"}, true, 1, 24108); }

} // namespace

int main(int argc, char **argv)
{
    const Test tests[] = {{"traffic", test_traffic}, {"abort", test_abort}, {"corruption_is_seen", test_corruption_is_seen}};
    return run_tests(tests, sizeof tests / sizeof tests[0], argc, argv);
}
