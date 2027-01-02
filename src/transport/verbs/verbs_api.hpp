#pragma once

// The asynchronous Verbs surface the VerbsLink core is written against: the qualified common subset only (UC SEND/RECV, one SGE, polled
// CQ, registered host memory). A real libibverbs / Apple RDMA wrapper and the test fabric both implement it. Nothing here includes a
// vendor header, so the link core builds and is tested without any Verbs stack.

#include "ring_admission.hpp"

#include <cerrno>
#include <cstddef>
#include <cstdint>

namespace boltccl::detail::verbs
{

// Frame size of the UC provider: a receive buffer only accepts messages of the same ceil(len / kFrameBytes) bucket.
constexpr std::size_t kFrameBytes = 4096;

enum class WcStatus
{
    Success,
    LocLenErr,
    WrFlushErr,
    GeneralErr,
};

enum class WcOpcode
{
    Send,
    Recv,
};

struct WorkCompletion
{
    std::uint64_t wr_id = 0;
    WcStatus status = WcStatus::Success;
    WcOpcode opcode = WcOpcode::Send;
    std::uint32_t byte_len = 0; // receives only
};

struct QueuePairCaps
{
    std::uint32_t max_send_wr = 256;
    std::uint32_t max_recv_wr = 256;
    std::uint32_t max_msg_bytes = 1u << 20;
    // The armed receive ring of the local driver, in descriptors, for the admission of multi-frame slots (ring_admission.hpp). kRxRingNotApplicable (the
    // default: Apple provider, mock fabric) is never checked; kRxRingUnknown is a Linux provider that did not publish the size.
    std::uint32_t rx_ring_descriptors = kRxRingNotApplicable;
    // Raw queue depths in the PROVIDER's unit (TN3205): depth_unit_frames 1 means they count 4 KiB frames (macOS: a buffer of N frames needs N entries), 0 messages (the Linux provider). requested_* is what was asked
    // of the provider, granted_* what it granted (max_send_wr and max_recv_wr above are the granted values converted back to messages). All zero: not recorded (the mock fabric). Evidence, never a decision input.
    std::uint32_t depth_unit_frames = 0;
    std::uint32_t requested_send_depth = 0, requested_recv_depth = 0, granted_send_depth = 0, granted_recv_depth = 0;
};

// A successful send completion means only that the local buffer may be reused; never that the peer received anything.
class QueuePair
{
public:
    virtual ~QueuePair() = default;
    // 0 on success, otherwise a positive errno-style value.
    virtual int post_send(std::uint64_t wr_id, const void *data, std::size_t bytes) = 0;
    virtual int post_recv(std::uint64_t wr_id, void *data, std::size_t bytes) = 0;
    virtual int poll(WorkCompletion *out, int max) = 0; // non-blocking
    virtual bool in_error() const = 0;
    virtual void move_to_error() = 0;
    // The outcome of the ERROR transition, for the close report and the destructor. attempted: a transition was issued at least once; rc: 0 when the last attempt succeeded (or none was
    // made), otherwise a positive errno-style value. A queue pair that is already in ERROR is not transitioned again. Defaults suit a queue pair without a provider (the test fabric).
    virtual bool error_attempted() const { return false; }
    virtual int error_rc() const { return 0; }
    virtual QueuePairCaps caps() const = 0;
    // Completion events (BCCL-6D, opt-in; the idle policy Events). An endpoint that was opened with events has a descriptor that becomes readable when the armed completion queue
    // gets an entry. Defaults: no events. arm_events(): 0 on success; the arm is one-shot (an event is generated for the next entry added). take_event(): consumes and acknowledges
    // one event without blocking: 0 = one was consumed, EAGAIN = none, anything else is an error.
    virtual int event_fd() const { return -1; }
    virtual int arm_events() { return ENOTSUP; }
    virtual int take_event() { return ENOTSUP; }
};

class MemoryRegistry
{
public:
    virtual ~MemoryRegistry() = default;
    virtual bool register_region(void *base, std::size_t bytes) = 0;
    // 0 when the region is no longer registered; otherwise the error number, and the registration is STILL ACTIVE: the caller must then keep the backing memory allocated
    // (the device may still write to it) and report that it did.
    virtual int unregister_region(void *base) = 0;
};

} // namespace boltccl::detail::verbs
