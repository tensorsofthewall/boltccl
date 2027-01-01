#pragma once

// The mock Verbs fabric behind the injectable NativeFactory: one device whose queue pairs are handed out in connected pairs.
#include "test_support.hpp"

#include "../../src/transport/verbs/native_config.hpp"

#include <atomic>
#include <chrono>
#include <thread>

namespace verbs_test
{

// The mock device: one fabric with a pair of connected queue pairs per communicator, stepped by its own thread.
struct MockDevice
{
    TestFabric fab{1, 64};
    std::mutex mutex;
    TestQp *qa = nullptr, *qb = nullptr;
    int opened = 0;
    std::atomic<int> endpoints_alive{0};
    std::atomic<bool> fail_open{false}, fail_connect{false};
    std::string open_failure_reason = "injected open failure"; // the reason a failing open reports (set while no communicator is being created)
    std::atomic<std::size_t> most_sends_outstanding{0};
    std::atomic<int> second_open_delay_ms{0};
    // BCCL-7I: the receive ring a Linux endpoint of this device reports (QueuePairCaps::rx_ring_descriptors); the default is not applicable (Apple provider, mock).
    std::uint32_t ring = kRxRingNotApplicable;
    bool frame_depth_evidence = false; // the mock reports a frame-counting platform's raw depths (requested = depth x frames per buffer, granted 8 more), as the Verbs adapter does
    std::atomic<int> open_calls{0};
    // The device's queue pair limit as seen by the two simulated processes together (the hardware shows `qp 1/1` per process): 0 means
    // unlimited, otherwise an open that would make more endpoints live than this is refused.
    std::atomic<int> max_endpoints{0};
    std::atomic<bool> stop{false};
    std::thread pump;

    MockDevice()
    {
        pump = std::thread([this] {
            while (!stop)
            {
                fab.step();
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    if (qa != nullptr) most_sends_outstanding = std::max(most_sends_outstanding.load(), qa->outstanding_sends());
                }
                std::this_thread::sleep_for(std::chrono::microseconds(30));
            }
        });
    }
    ~MockDevice()
    {
        stop = true;
        pump.join();
    }
};

class MockEndpoint final : public NativeEndpoint
{
public:
    MockEndpoint(MockDevice &d, TestQp *qp, std::uint32_t qpn) : dev_(d), qp_(qp), qpn_(qpn) { ++dev_.endpoints_alive; }
    ~MockEndpoint() override { --dev_.endpoints_alive; }
    QueuePair &qp() override { return *qp_; }
    MemoryRegistry &registry() override { return dev_.fab; }
    NativeConnInfo local_info() const override
    {
        NativeConnInfo i;
        i.qpn = qpn_;
        return i;
    }
    bool connect(const NativeConnInfo &, std::string &error) override
    {
        if (!dev_.fail_connect) return true;
        error = "injected connect failure";
        return false;
    }

private:
    MockDevice &dev_;
    TestQp *qp_;
    std::uint32_t qpn_;
};

class MockFactory final : public NativeFactory
{
public:
    // ring: the ring this factory's endpoints report; the device's own value when left at the default.
    MockFactory(MockDevice &d, bool fail = false, std::uint32_t ring = kRxRingNotApplicable, bool own_ring = false) : dev_(d), fail_(fail), own_ring_(own_ring), ring_(ring) {}
    std::unique_ptr<NativeEndpoint> open(const NativeDeviceSelector &, const NativeQueueSizes &sizes, std::string &error) override
    {
        if (fail_ || dev_.fail_open)
        {
            error = dev_.open_failure_reason;
            return nullptr;
        }
        if (dev_.open_calls++ % 2 == 1) std::this_thread::sleep_for(std::chrono::milliseconds(dev_.second_open_delay_ms));
        std::lock_guard<std::mutex> lock(dev_.mutex);
        if (dev_.max_endpoints > 0 && dev_.endpoints_alive >= dev_.max_endpoints)
        {
            error = "queue pair limit of the device reached";
            return nullptr;
        }
        if (dev_.opened % 2 == 0)
        {
            auto p = dev_.fab.make_pair();
            dev_.qa = p.first;
            dev_.qb = p.second;
        }
        TestQp *qp = dev_.opened % 2 == 0 ? dev_.qa : dev_.qb;
        qp->set_rx_ring(own_ring_ ? ring_ : dev_.ring);
        if (dev_.frame_depth_evidence)
        {
            const std::uint32_t fpm = (sizes.slot_bytes + 4095u) / 4096u;
            qp->set_depth_evidence(1, sizes.send_wr * fpm, sizes.recv_wr * fpm, sizes.send_wr * fpm + 8, sizes.recv_wr * fpm + 8);
        }
        ++dev_.opened;
        return std::make_unique<MockEndpoint>(dev_, qp, static_cast<std::uint32_t>(dev_.opened));
    }

private:
    MockDevice &dev_;
    bool fail_;
    bool own_ring_;
    std::uint32_t ring_;
};

} // namespace verbs_test
