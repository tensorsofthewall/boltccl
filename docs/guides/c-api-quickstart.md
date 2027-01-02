# C API quickstart

A complete, compiled and tested program is `examples/c_quickstart.c` (CTest `c_quickstart`); the code below is that program. Specification: [C ABI v2](../reference/c-abi.md). Bootstrap model: [C API bootstrap](../reference/c-abi-bootstrap.md). Threading rules: [C API thread safety](../reference/c-abi-thread-safety.md).

```cmake
find_package(BoltCCL CONFIG REQUIRED)               # a C-only project is fine: no C++ compiler, no -lstdc++/-lc++
add_executable(app app.c)
target_link_libraries(app PRIVATE BoltCCL::boltccl_c)
```

## The two rules that bite

> **Destroying a Work handle does NOT cancel the operation.** It only drops your handle.
>
> **Destroying a Work handle is NOT permission to free or modify the buffer.** `boltcclBuffer` does not own memory: the host, CUDA or MetalShared allocation must stay valid, and (for sends and collective inputs) unmodified, **until the operation is terminal**: until a Work reports done, or until the communicator is aborted and the Work is done. If you drop handles early, use another way to know the operation finished (for P2P: a later operation on the same peer and direction completing, since the order per peer and direction is FIFO).

Posting never waits: `boltcclSend`/`boltcclRecv`/collectives return a Work immediately (or fail immediately), so "post a hundred sends, then a hundred receives, then wait" is fine. There are no tags: the application matches the logical order of P2P operations per peer pair, and all ranks must submit collectives in the same order.

`boltcclWorkWait*`'s return value is the status of the **query**; the operation's own result is the out-parameter. `boltcclWorkWaitFor` expiring returns `BOLTCCL_SUCCESS` with `done == 0` and changes nothing (it never reports `BOLTCCL_TIMEOUT`).

## The program

```{literalinclude} ../../examples/c_quickstart.c
:language: c
```

## What each step needs from you

1. **Unique id**: generate it once (`boltcclGetUniqueId`) and give the same 16 bytes to every rank (environment variable, launcher argument, MPI broadcast...). It contains no address.
2. **Endpoint blobs**: each rank calls `boltcclBootstrapGetEndpoint` and the application all-gathers the fixed-size 256-byte blobs in rank order. For several machines pass `bind_host`/`advertise_host` in `boltcclBootstrapOptions` (the advertised address must be reachable by the peers; never a wildcard).
3. **Complete**: all ranks call `boltcclBootstrapComplete` concurrently (it connects them); a rank that never arrives makes the others fail with `BOLTCCL_TIMEOUT`.
4. **CUDA**: call `boltcclRegisterCudaSupport()` once (it returns `BOLTCCL_UNSUPPORTED` in a host-only build), describe device memory with `memory_kind = BOLTCCL_MEMORY_CUDA`, and pass your `cudaStream_t` as `{struct_size, BOLTCCL_EXEC_CUDA_STREAM, (void *)stream}` when the operand's producer runs on a non-default stream. `boltccl.h` includes no CUDA header.
