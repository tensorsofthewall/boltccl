#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace boltccl
{

// Characteristics a Transport actually has, so higher layers (the async
// tensor-transfer substrate) can make staging/chunking decisions from
// *capabilities*, never from a transport's concrete type (see
// transport_capabilities() below and the explicit "if transport == TCP"
// anti-pattern). A future RDMA/native-Thunderbolt transport reports
// different values here; nothing above this struct should need to
// change.
struct TransportCapabilities
{
    // No silent drops/reordering/duplication at this layer.
    bool reliable = true;
    bool ordered = true;

    // Whether the transport can move data without an intermediate
    // host-visible staging copy (false for TCP -- every byte crosses a
    // socket send/recv buffer).
    bool supports_zero_copy = false;

    // Whether the transport can operate directly on caller-registered
    // memory regions (RDMA memory registration, GPUDirect-style APIs).
    bool supports_registered_memory = false;

    // Whether the transport can read/write device memory directly
    // without host staging (false for TCP; a future GPUDirect-capable
    // RDMA transport would report true).
    bool supports_direct_device_memory = false;

    // A hint, not a hard requirement -- chunk planning should prefer
    // offsets/sizes aligned to this where it costs nothing to do so.
    std::size_t preferred_chunk_alignment = 1;

    // Upper bound on how many transfers this transport can usefully
    // have simultaneously in flight; 1 for a single blocking
    // send()/recv() stream like TCP.
    std::size_t max_in_flight = 1;
};

class Connection
{
public:
    virtual ~Connection() = default;

    Connection(const Connection &) = delete;
    Connection &operator=(const Connection &) = delete;

    // Sends exactly `bytes` bytes, or throws.
    virtual void send(
        const void *data,
        std::size_t bytes) = 0;

    // Receives exactly `bytes` bytes, or throws.
    virtual void recv(
        void *data,
        std::size_t bytes) = 0;

    // Human-readable "address:port" of the remote peer, for logging.
    virtual std::string peer_name() const = 0;

    // A small header followed by the payload as ONE exchange. A byte-stream implementation can put both in a single syscall
    // (sendmsg / recvmsg with two iovecs), so framing a message costs no extra system call. The default simply calls
    // send()/recv() twice. recv_framed() fills `header`, calls `validate(header)` as soon as the header is complete and BEFORE
    // waiting for any more payload (a payload shorter than expected would otherwise block forever), then fills `data`. If
    // `validate` throws, the exception propagates and no further bytes are read. A read never exceeds `bytes` of payload.
    // `validate` may run on a thread of the implementation, with that implementation's internal locks held: it must return
    // quickly, must not block and must not call the transport. An implementation that has already announced room for the
    // payload may fail as a whole when `validate` throws; nothing is written to `data` either way.
    virtual void send_framed(const void *header, std::size_t header_bytes, const void *data, std::size_t bytes)
    {
        send(header, header_bytes);
        send(data, bytes);
    }
    virtual void recv_framed(
        void *header, std::size_t header_bytes, void *data, std::size_t bytes, const std::function<void(const void *)> &validate)
    {
        recv(header, header_bytes);
        validate(header);
        recv(data, bytes);
    }

    // Destructive interrupt. Safe to call from any thread, any number of times, while other threads are blocked inside
    // send()/recv(): those calls must wake and throw ("aborted: ..."), as must any later call. Does not release the
    // underlying resource (the destructor does, once). Default: no-op (a Connection that cannot be interrupted keeps
    // the old behavior).
    virtual void abort(const std::string & /*reason*/) {}

    // Bounds every later send()/recv() on this connection (0 = no bound, the default). A bounded call that expires throws
    // a std::runtime_error whose message starts with "timeout:". Used only while bootstrapping, so a silent stranger on a
    // listening port cannot stall a handshake past the bootstrap deadline; established data connections are never given a
    // bound. Default: no-op.
    virtual void set_io_timeout(std::chrono::milliseconds /*timeout*/) {}

protected:
    Connection() = default;
};

class Listener
{
public:
    virtual ~Listener() = default;

    Listener(const Listener &) = delete;
    Listener &operator=(const Listener &) = delete;

    // Blocks until a client connects; the listener remains usable for
    // further sequential accepts afterward.
    virtual std::unique_ptr<Connection> accept() = 0;

    // Waits up to `timeout` for a client to connect. Returns nullptr
    // if no connection arrives within `timeout`; throws on a genuine
    // socket error. Never blocks longer than `timeout`.
    virtual std::unique_ptr<Connection> accept_for(
        std::chrono::milliseconds timeout) = 0;

    // The port this listener is actually bound to (it differs from the requested one when port 0 was asked for). Default 0
    // for a listener that has no port.
    virtual std::uint16_t local_port() const { return 0; }

protected:
    Listener() = default;
};

// The transport-abstraction boundary a future
// TcpTransport/RdmaTransport/NativeTbTransport family lives behind, so
// the async tensor-transfer substrate (TransferRequest/TransferWork/
// TensorCommWorker/StagingPool/ChunkPlan, async_transfer.hpp) can move
// bytes without knowing which concrete transport is underneath. This is
// deliberately NOT just "Connection with a different name": it is the seam a data-plane implementation with genuinely
// different semantics (registered memory, zero-copy, direct device
// access) can occupy later, by implementing this same interface and
// reporting different capabilities() -- no caller above this class
// needs to change.
//
// The library ships exactly one implementation: TcpTransport, adapting the
// existing Connection this header already defines. No other transport
// is implemented (see docs/concepts/transports.md).
// A receive that was posted and is waited for separately (Transport::post_recv). The transport may write into the buffer from the post until the receive is terminal, so the buffer
// must stay valid until wait() returned or threw, or wait_terminal() returned; destroying the object does not end the receive. Receives posted on one transport complete in post
// order (the stream's byte order), and a blocking recv() issued after a post receives the bytes after it.
class PostedRecv
{
public:
    virtual ~PostedRecv() = default;
    // Blocks until the receive is terminal. Throws like Transport::recv() on failure, and only once the receive is terminal.
    virtual void wait() = 0;
    // Blocks until the receive is terminal and never throws. A receive becomes terminal on completion, on failure, or on the transport's abort; a transport does not promise to end one
    // whose peer is alive and silent by itself, so a caller that gives up on a receive aborts the transport first.
    virtual void wait_terminal() noexcept = 0;
};

class Transport
{
public:
    virtual ~Transport() = default;

    Transport(const Transport &) = delete;
    Transport &operator=(const Transport &) = delete;

    // Same exact-byte-count contract as Connection::send/recv. A
    // reliable/ordered transport (capabilities().reliable/ordered) may
    // implement this as a direct pass-through; a transport that isn't
    // both would need to add its own framing/retry beneath this same
    // signature -- callers above never see the difference.
    virtual void send(const void *data, std::size_t bytes) = 0;
    virtual void recv(void *data, std::size_t bytes) = 0;

    // See Connection::send_framed(). Same exact-byte-count contract for header and payload.
    virtual void send_framed(const void *header, std::size_t header_bytes, const void *data, std::size_t bytes)
    {
        send(header, header_bytes);
        send(data, bytes);
    }
    virtual void recv_framed(
        void *header, std::size_t header_bytes, void *data, std::size_t bytes, const std::function<void(const void *)> &validate)
    {
        recv(header, header_bytes);
        validate(header);
        recv(data, bytes);
    }

    // Optional capability (default: none, returns null and posts nothing): post a receive without waiting, so that a caller can keep the next receive posted (and its window granted)
    // while the previous one completes. See PostedRecv. A transport without it keeps the blocking recv(); callers fall back to that.
    virtual std::unique_ptr<PostedRecv> post_recv(void * /*data*/, std::size_t /*bytes*/) { return nullptr; }
    // True when post_recv() will post (so a caller can size its buffers for it before the first call).
    virtual bool can_post_recv() const noexcept { return false; }

    virtual TransportCapabilities capabilities() const noexcept = 0;

    virtual std::string peer_name() const = 0;

    // See Connection::abort(). Never depends on peer cooperation.
    virtual void abort(const std::string & /*reason*/) {}

protected:
    Transport() = default;
};

// Adapts an existing Connection (TCP today; any future Connection
// implementation) to the Transport interface. Takes ownership of the
// Connection. This is intentionally a thin pass-through -- the async
// tensor-transfer work does not reimplement socket I/O, framing, or
// retry logic that Connection/TcpConnection already provide correctly.
class TcpTransport final : public Transport
{
public:
    explicit TcpTransport(std::unique_ptr<Connection> connection);

    void send(const void *data, std::size_t bytes) override;
    void recv(void *data, std::size_t bytes) override;
    void send_framed(const void *header, std::size_t header_bytes, const void *data, std::size_t bytes) override;
    void recv_framed(
        void *header, std::size_t header_bytes, void *data, std::size_t bytes, const std::function<void(const void *)> &validate) override;
    TransportCapabilities capabilities() const noexcept override;
    std::string peer_name() const override;
    void abort(const std::string &reason) override;

private:
    std::unique_ptr<Connection> connection_;
};

} // namespace boltccl
