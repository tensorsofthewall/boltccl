#pragma once

// Experimental (BCCL-1): the minimal asynchronous Verbs-like surface the protocol prototype is written against. It models only the
// qualified common subset (UC SEND/RECV, single SGE, registered host memory, polled CQ). It is NOT part of libtbccl, is not installed and
// is not reachable from any production transport selection. A real libibverbs wrapper would implement VerbsQp/MrRegistry later.

#include <cstddef>
#include <cstdint>

namespace tbccl::experimental::vproto
{

// Link frame size of the BoltDMA UC provider: a receive buffer is only valid for messages of the same ceil(len/frame) bucket.
constexpr std::size_t kFrameBytes = 4096;

enum class WcStatus
{
    Success,
    LocLenErr,  // posted receive buffer smaller than the incoming message
    WrFlushErr, // work request flushed because the QP entered the error state
    GeneralErr,
};

enum class WcOpcode
{
    Send,
    Recv,
};

struct Wc
{
    std::uint64_t wr_id = 0;
    WcStatus status = WcStatus::Success;
    WcOpcode opcode = WcOpcode::Send;
    std::uint32_t byte_len = 0; // receives only
};

enum class QpState
{
    Reset,
    Init,
    Rtr,
    Rts,
    Err,
};

struct QpCaps
{
    std::uint32_t max_send_wr = 16;
    std::uint32_t max_recv_wr = 64;
    std::uint32_t max_msg_bytes = 1u << 20; // largest single SEND
};

// A completion says only what happened locally. A successful Send completion means the buffer may be reused; it never means the peer
// received or consumed the message.
class VerbsQp
{
public:
    virtual ~VerbsQp() = default;
    // Return 0 on success or a positive errno-style value (ENOMEM: queue full, EINVAL: buffer not registered, EMSGSIZE, EIO: QP in error).
    virtual int post_send(std::uint64_t wr_id, const void *data, std::size_t bytes) = 0;
    virtual int post_recv(std::uint64_t wr_id, void *data, std::size_t bytes) = 0;
    // Non-blocking. Returns the number of completions written (at most `max`).
    virtual int poll_cq(Wc *out, int max) = 0;
    virtual QpState state() const = 0;
    virtual void modify_to_error() = 0;
    virtual QpCaps caps() const = 0;
};

class MrRegistry
{
public:
    virtual ~MrRegistry() = default;
    virtual bool register_region(void *base, std::size_t bytes) = 0; // false when a registration limit is exhausted
    virtual void unregister_region(void *base) = 0;
};

} // namespace tbccl::experimental::vproto
