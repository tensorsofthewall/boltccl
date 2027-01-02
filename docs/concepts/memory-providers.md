# Memory providers and buffers

BoltCCL moves bytes that live in memory it does not own. A **memory provider** knows how to make a particular kind of memory readable and writable by the transport.

## Memory kinds

```cpp
enum class boltccl::MemoryKind { Host, Cuda, MetalShared };
```

| Kind | What it is | Requirements |
|---|---|---|
| `Host` | an ordinary CPU pointer from `malloc`, `new` or `std::vector` | none |
| `MetalShared` | the CPU-visible `contents` pointer of an `MTLBuffer` created with `MTLResourceStorageModeShared` | none; once `contents` is taken it is ordinary CPU-visible memory for the transport. `MTLResourceStorageModePrivate` buffers are not supported (not CPU-addressable) |
| `Cuda` | a `cudaMalloc` device pointer | the optional CUDA component (`-DBOLTCCL_ENABLE_CUDA=ON`, `BoltCCL::boltccl_cuda`) and one call to `boltccl::register_cuda_support()` per process (`boltcclRegisterCudaSupport()` in C) |

An unregistered kind is an `Unsupported` error, as for any other unsupported kind.

## BufferView

```cpp
boltccl::BufferView view{boltccl::MemoryKind::Host, ptr, bytes, /*device_ordinal=*/0};
```

A `BufferView` **never owns memory**. The caller keeps the allocation valid, and unmodified for sends, until the returned `Work` is terminal; BoltCCL never frees, reallocates or copies it to relax this contract. The byte count is explicit and is checked against `count * datatype_size` with overflow-safe arithmetic. `device_ordinal` only matters for `Cuda`. See {doc}`../adr/0002-non-owning-buffer-view`.

## CUDA buffers

Device memory (`cudaMalloc`) and managed memory (`cudaMallocManaged`) are supported. The provider takes the device from the pointer and makes it current for its own copies and kernels. A pointer CUDA does not know, or a `device_ordinal` that names another device (pass `-1` to skip that check), is rejected with `invalid_argument` before anything is accepted. Selection among several GPUs is untested.

Device memory is never registered with a transport. Data moves through a pinned host block and ordinary host staging buffers, over TCP and over the native Verbs transport alike.

**Producer dependency.** If a buffer is being written asynchronously, pass the stream that writes it as the `ExecutionContext` of the call. BoltCCL records an event on it during the call and makes its copy stream (and, on the root of an `all_reduce`, the reduction) wait for that event. Work enqueued on the stream *before* the call is waited for; work enqueued afterwards is not. This applies to a destination buffer too: a pending write or read of it on that stream finishes before received bytes are written. One call takes one context, so producers on several streams must be joined into one first. Without a context the buffer must already be synchronized; a null stream handle relies on CUDA's implicit ordering of the legacy default stream.

**Completion.** A `Work` succeeds only after every copy into the destination has completed, so kernels on any stream issued afterwards see the data. There is no stream-level completion: the consumer waits for the `Work` on the host.

**Ownership.** The buffer must stay valid (and unmodified for sends) until the `Work` is terminal. After a failure or `abort()`, a terminal `Work` means BoltCCL will not touch the buffer again. Abort does not preempt producer work that a copy is waiting for; the `Work` ends after it. The contents of a destination buffer whose `Work` failed are unspecified: a staged transfer of more than one chunk may have written part of it.

**Staging memory.** A staged transfer of up to 32 MiB is one chunk; a larger one is cut into 32 MiB chunks (`BOLTCCL_STAGED_CHUNK_BYTES` overrides the size). With two ranks, each peer has a point-to-point and a collective worker with a send and a receive lane, and a lane holds at most two chunk-sized staging buffers, which it keeps for reuse; the pinned block holds one chunk per communicator. The `all_reduce` root also keeps a device buffer the size of the largest reduced payload. With more than two ranks, collective transfers are not chunked.

Out-of-place `all_reduce` (`send` buffer different from `recv` buffer) is not supported for `Cuda`; pass the same view for both.

## Metal buffers

`MetalShared` is the `contents` pointer of a buffer with `MTLResourceStorageModeShared`, and BoltCCL treats it as host memory: there is no staging buffer, and reductions run on the CPU. BoltCCL knows nothing about command buffers, so the caller provides the ordering:

- every command buffer that writes the bytes being sent, or reads or writes a destination, has completed before the call (`waitUntilCompleted`, or submit from a completion handler);
- no command buffer that writes them, or reads a destination, is committed until the `Work` is terminal.

Private and managed storage are not supported, and there is no Metal `ExecutionContext`.

## Provider interface

Providers implement a small internal interface (`ExternalMemoryProvider`): staging a chunk in and out, optional direct transport access, and an optional `reduce_backend_range` that reduces a received sub-range into a buffer. A provider without it makes the ring all-reduce unavailable and the planner falls back to another algorithm. Host and CUDA providers implement the reduction.

Which reduction types each memory kind supports is listed in [Platform capabilities](../reference/platform-capabilities.md).
