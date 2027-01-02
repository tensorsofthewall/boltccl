# BoltCCL C ABI v2 (authoritative)

`include/boltccl/boltccl.h` and the symbols of `BoltCCL::boltccl_c` are the stable ABI. They wrap the final asynchronous C++ runtime (`BoltCCL::boltccl`); they do not reimplement it. The C++ API and its mangled symbols are **not** an ABI promise merely because a C API exists.

```
C / Rust / Swift / future bindings -> libboltccl_c (stable C ABI shim) -> libboltccl (C++ runtime)
```

## 1. Versions (independent of each other)

| what | value | meaning |
|---|---|---|
| `BOLTCCL_C_ABI_VERSION` | **1** | this document; changes only if the ABI is broken (never planned) |
| package version | 0.9.0 | `boltcclGetPackageVersion`; informational |
| wire protocol | 4 | rank-to-rank, internal; never visible through the C API |
| endpoint blob format | **1** | `boltcclEndpointBlob.format_version`; independent of the three above |

## 2. Rules that never change in v1

Never renumber a constant, reorder or remove a field, remove an exported function, change a signature, or reinterpret a field incompatibly. Compatible growth only: append struct fields (guarded by `struct_size`), add constants, add functions, add new struct types.

* **No C `enum` as ABI storage** (C does not fix its width). Enumerations are `int32_t` typedefs with `#define` constants.
* **`struct_size` first.** Every extensible struct starts with `uint32_t struct_size`. The caller zero-initializes the struct and sets `struct_size = sizeof(struct)`. The library validates it against the minimum supported prefix (`>=` the v1 size; smaller is `BOLTCCL_INVALID_ARGUMENT`), reads no field beyond `struct_size`, treats absent appended fields as zero/NULL, and **writes no field beyond the caller's `struct_size`** (output structs). There is no per-struct `abi_version`.
* **Reserved input fields must be zero** (nonzero is `BOLTCCL_INVALID_ARGUMENT`). Output reserved fields are written as zero.
* Strings passed in are NUL-terminated UTF-8 and are **copied** during the call; no pointer passed in is retained (except buffers, section 6). Strings returned are written into caller buffers (`char *buf, size_t capacity, size_t *required`): `required` is the length including the terminating NUL; at most `capacity - 1` characters plus a NUL are written (nothing if `capacity == 0`, where `buf` may be NULL); the call returns `BOLTCCL_SUCCESS` and truncation is visible as `required > capacity`.
* No exception crosses the C boundary. A failed call leaves out-parameters set to NULL/0/zero.
* `<stdint.h>` and `<stddef.h>` only; the header compiles as C11 and as C++, includes no CUDA or Metal header, and has an `extern "C"` guard. `BOLTCCL_API` (visibility/dllexport) and `BOLTCCL_CALL` (calling convention) decorate every function and are empty on the current static Linux/macOS build.

## 3. Constants

`boltcclResult_t` (`int32_t`):

| name | value | produced for |
|---|---|---|
| `BOLTCCL_SUCCESS` | 0 | |
| `BOLTCCL_INVALID_ARGUMENT` | 1 | NULL required pointer, bad `struct_size`, invalid enum value, peer/rank/root out of range or == self, size overflow, buffer too small, malformed endpoint blob, wrong id/world/duplicate rank |
| `BOLTCCL_UNSUPPORTED` | 2 | unsupported dtype/op/memory kind, N>2 FP16/BF16 reduction, CUDA not built in |
| `BOLTCCL_RESOURCE_EXHAUSTED` | 3 | allocation failed while admitting an operation (never reported by waiting) |
| `BOLTCCL_ABORTED` | 4 | the communicator is aborted (explicitly, by a peer, or after a fatal failure) |
| `BOLTCCL_TIMEOUT` | 5 | a runtime/bootstrap timeout (never a caller's `WaitFor` timeout) |
| `BOLTCCL_PROTOCOL_MISMATCH` | 6 | ranks disagree (communicator id, world size, wire version, collective descriptor) |
| `BOLTCCL_TRANSPORT_ERROR` | 7 | socket failure, peer failure |
| `BOLTCCL_INTERNAL_ERROR` | 8 | unexpected exception, invariant violation |
| `BOLTCCL_DEVICE_ERROR` | 9 | CUDA/device failure (kept separate: clearly useful to callers) |

Mapping from the C++ `ErrorCode` is one function (`PeerFailure` maps to `TRANSPORT_ERROR`). `boltcclGetResultString` returns static generic text.

`boltcclDataType_t`: `BOLTCCL_INT32 = 0`, `BOLTCCL_INT64 = 1`, `BOLTCCL_FLOAT32 = 2`, `BOLTCCL_FLOAT64 = 3`, `BOLTCCL_INT8 = 4`, `BOLTCCL_UINT8 = 5`, `BOLTCCL_FLOAT16 = 6`, `BOLTCCL_BFLOAT16 = 7`. No FP8, no INT4: those are opaque bytes through the byte-generic calls.

`boltcclReduceOp_t`: `BOLTCCL_SUM = 0`, `BOLTCCL_PRODUCT = 1`, `BOLTCCL_MIN = 2`, `BOLTCCL_MAX = 3`. `boltcclAllReduce` accepts only the valid (dtype, op) matrix of the runtime; the rest is `BOLTCCL_UNSUPPORTED`.

`boltcclMemoryKind_t`: `BOLTCCL_MEMORY_HOST = 0`, `BOLTCCL_MEMORY_CUDA = 1`, `BOLTCCL_MEMORY_METAL_SHARED = 2`.

`boltcclExecKind_t`: `BOLTCCL_EXEC_DEFAULT = 0` (the provider's default context), `BOLTCCL_EXEC_CUDA_STREAM = 1` (`native_handle` is a `cudaStream_t`).

## 4. Types

```c
typedef int32_t boltcclResult_t;   typedef int32_t boltcclDataType_t;  typedef int32_t boltcclReduceOp_t;
typedef int32_t boltcclMemoryKind_t; typedef int32_t boltcclExecKind_t;
typedef struct boltcclComm_st      *boltcclComm_t;       /* a communicator */
typedef struct boltcclWork_st      *boltcclWork_t;       /* shared operation state */
typedef struct boltcclBootstrap_st *boltcclBootstrap_t;  /* owns pre-bound listeners until Complete */

typedef struct boltcclUniqueId_st { uint8_t bytes[16]; } boltcclUniqueId;    /* fixed identity token, no addresses */

typedef struct boltcclBuffer_st {            /* sizeof 48 on LP64 */
    uint32_t struct_size;
    boltcclMemoryKind_t memory_kind;
    int32_t  device_ordinal;               /* CUDA device; -1 for host */
    uint32_t reserved0;                    /* must be 0 */
    void    *data;                         /* sends promise not to modify it */
    uint64_t bytes;
    uint64_t reserved1[2];                 /* must be 0 */
} boltcclBuffer;

typedef struct boltcclExecContext_st {       /* sizeof 24 on LP64 */
    uint32_t struct_size;
    boltcclExecKind_t kind;
    void    *native_handle;
    uint64_t reserved[1];                  /* must be 0 */
} boltcclExecContext;

typedef struct boltcclBootstrapOptions_st {  /* sizeof 56 on LP64 */
    uint32_t struct_size;
    uint32_t reserved0;                    /* must be 0 */
    const char *bind_host;                 /* NULL -> "127.0.0.1" */
    const char *advertise_host;            /* NULL -> bind_host (an error if that is a wildcard) */
    uint32_t timeout_ms;                   /* 0 -> 10000; bounds the whole bootstrap */
    uint32_t reserved1;                    /* must be 0 */
    uint64_t reserved2[3];                 /* must be 0 */
} boltcclBootstrapOptions;

typedef struct boltcclEndpointBlob_st {      /* sizeof 256, forever */
    uint32_t struct_size;                  /* 256, written by boltcclBootstrapGetEndpoint */
    uint32_t format_version;               /* 1 */
    uint32_t used_bytes;                   /* meaningful bytes of payload[] */
    uint32_t reserved;                     /* 0 */
    uint8_t  payload[240];                 /* OPAQUE: callers never parse it */
} boltcclEndpointBlob;

typedef struct boltcclCapabilities_st {      /* sizeof 48 */
    uint32_t struct_size;
    uint32_t memory_kind_mask;             /* bit (1 << boltcclMemoryKind_t) set when every rank can use that kind */
    uint64_t effective_max_chunk;          /* bytes, 0 = no limit */
    uint64_t effective_alignment;          /* bytes */
    uint64_t reserved[3];                  /* output: 0 */
} boltcclCapabilities;
```

Layouts are pinned by `sizeof`/`offsetof` static assertions on every supported ABI platform (LP64 Linux and macOS arm64/x86-64) and by `tests/c_abi_layout_test`.

## 5. Functions

```c
/* version / strings */
boltcclResult_t boltcclGetAbiVersion(uint32_t *abi_version);
boltcclResult_t boltcclGetPackageVersion(uint32_t *major, uint32_t *minor, uint32_t *patch);
const char   *boltcclGetResultString(boltcclResult_t result);              /* static text, never NULL */

/* bootstrap: caller-supplied exchange of opaque endpoint blobs (see the C API bootstrap page) */
boltcclResult_t boltcclGetUniqueId(boltcclUniqueId *id);
boltcclResult_t boltcclBootstrapBegin(uint32_t rank, uint32_t world_size, const boltcclUniqueId *id,
                                  const boltcclBootstrapOptions *options /* nullable */, boltcclBootstrap_t *bootstrap);
boltcclResult_t boltcclBootstrapGetEndpoint(boltcclBootstrap_t bootstrap, boltcclEndpointBlob *blob);
boltcclResult_t boltcclBootstrapComplete(boltcclBootstrap_t bootstrap, const boltcclEndpointBlob *blobs /* world_size, in rank order */,
                                     uint32_t blob_count, boltcclComm_t *comm);
boltcclResult_t boltcclBootstrapDestroy(boltcclBootstrap_t bootstrap);        /* NULL -> SUCCESS */

/* communicator */
boltcclResult_t boltcclCommDestroy(boltcclComm_t comm);                       /* NULL -> SUCCESS */
boltcclResult_t boltcclCommGetRank(boltcclComm_t comm, uint32_t *rank);
boltcclResult_t boltcclCommGetSize(boltcclComm_t comm, uint32_t *world_size);
boltcclResult_t boltcclCommAbort(boltcclComm_t comm, const char *reason /* nullable */);
boltcclResult_t boltcclCommIsAborted(boltcclComm_t comm, int32_t *aborted);
boltcclResult_t boltcclCommGetAbortReason(boltcclComm_t comm, char *buf, size_t capacity, size_t *required);
boltcclResult_t boltcclCommGetCapabilities(boltcclComm_t comm, boltcclCapabilities *capabilities);
boltcclResult_t boltcclCommSupportsAllReduce(boltcclComm_t comm, uint32_t rank, boltcclMemoryKind_t kind,
                                         boltcclDataType_t dtype, boltcclReduceOp_t op, int32_t *supported);

/* operations: every call returns a Work immediately and never waits for progress */
boltcclResult_t boltcclSend(boltcclComm_t comm, const boltcclBuffer *buffer, uint32_t peer, const boltcclExecContext *ctx, boltcclWork_t *work);
boltcclResult_t boltcclRecv(boltcclComm_t comm, const boltcclBuffer *buffer, uint32_t peer, const boltcclExecContext *ctx, boltcclWork_t *work);
boltcclResult_t boltcclBarrier(boltcclComm_t comm, boltcclWork_t *work);
boltcclResult_t boltcclBroadcast(boltcclComm_t comm, const boltcclBuffer *buffer, uint32_t root, const boltcclExecContext *ctx, boltcclWork_t *work);
boltcclResult_t boltcclAllGather(boltcclComm_t comm, const boltcclBuffer *send, const boltcclBuffer *recv, const boltcclExecContext *ctx, boltcclWork_t *work);
boltcclResult_t boltcclAllReduce(boltcclComm_t comm, const boltcclBuffer *send, const boltcclBuffer *recv, uint64_t count,
                             boltcclDataType_t dtype, boltcclReduceOp_t op, const boltcclExecContext *ctx, boltcclWork_t *work);

/* work: the API return is the status of the QUERY; the operation's own result is an out-parameter */
boltcclResult_t boltcclWorkTest(boltcclWork_t work, int32_t *done, boltcclResult_t *operation_result);
boltcclResult_t boltcclWorkWait(boltcclWork_t work, boltcclResult_t *operation_result);
boltcclResult_t boltcclWorkWaitFor(boltcclWork_t work, uint64_t timeout_ms, int32_t *done, boltcclResult_t *operation_result);
boltcclResult_t boltcclWorkGetErrorString(boltcclWork_t work, char *buf, size_t capacity, size_t *required);
boltcclResult_t boltcclWorkDestroy(boltcclWork_t work);                       /* NULL -> SUCCESS */

/* CUDA: the same symbol exists in host-only builds, where it returns BOLTCCL_UNSUPPORTED */
boltcclResult_t boltcclRegisterCudaSupport(void);                           /* idempotent, process-wide */
```

## 6. Semantics

**Buffers.** `boltcclBuffer` does not own memory. The application must keep the host, CUDA or MetalShared allocation valid and unmodified (sends) / untouched (receives) **until the operation is terminal**: until `Work` reports done, or the communicator is terminal (aborted) and the Work is done. Destroying the `Work` handle does **not** cancel the operation and does **not** release this obligation. Collective in-place buffers (broadcast, all_reduce with `send == recv`) follow the same rule.

**Submission never waits.** A successful call means BoltCCL accepted responsibility and returned a `Work`. It does not mean a lane became available, a socket progressed, a peer posted a matching operation, or staging was acquired. A call either accepts immediately or fails immediately (`INVALID_ARGUMENT`, `UNSUPPORTED`, `RESOURCE_EXHAUSTED`, `ABORTED`). FIFO per (peer, direction) is the runtime's local linearization order. There are no tags: the application matches the logical P2P order between sender and receiver.

**A refused collective aborts.** If `boltcclAllReduce`, `boltcclBroadcast`, `boltcclAllGather` or `boltcclBarrier` returns anything but `SUCCESS` on a communicator of two or more ranks, including for an argument error, the communicator is aborted on every rank ([failure handling](../concepts/failure-handling.md)). No handle or structure changes.

**P2P is byte-based.** `buffer->bytes` is the payload size; a send and its receive must use the same byte count (a different size fails with `PROTOCOL_MISMATCH`). `peer` must be in range and not the caller. **Zero bytes** is a legal asynchronous no-op: it completes successfully without communicating and does not synchronize (`data` may be NULL).

**Collectives.** `boltcclBarrier` has no payload. `boltcclBroadcast` is byte-generic and in place on every rank (same `bytes` everywhere). `boltcclAllGather` is byte-generic: `recv->bytes` must equal `send->bytes * world_size` (overflow-checked); rank r's contribution lands at byte offset `r * send->bytes`. `boltcclAllReduce` is typed: `count` elements of `dtype`, `send->bytes` and `recv->bytes` at least `count * sizeof(dtype)` (overflow-checked); FP16/BF16 only at world size 2; float N>2 results follow [Numerical semantics](numerical-semantics.md). Algorithm selection is internal and not exposed. All ranks must submit collectives in the same logical order ([C API thread safety](c-abi-thread-safety.md)).

**Execution context.** `ctx == NULL` is the default context for the buffer's memory provider. For a non-default CUDA stream pass `{struct_size, BOLTCCL_EXEC_CUDA_STREAM, (void *)cudaStream}`; the stream must stay valid until the Work is done.

**Work.** `Test`: non-blocking; `*done` = 0 or 1; `*operation_result` is meaningful only if `*done == 1` (it is initialized to SUCCESS). `Wait`: blocks until the Work is terminal; API return SUCCESS and `*operation_result` the final result, unless the handle is invalid. `WaitFor`: waits at most `timeout_ms`; on expiry the API returns SUCCESS with `*done == 0`, and the Work is neither cancelled, poisoned nor made terminal; **a caller timeout is never reported as `BOLTCCL_TIMEOUT`**. `GetErrorString` returns the detailed terminal text (empty for a successful or not-yet-terminal Work). Repeated queries are stable. `WorkDestroy` drops only the caller's handle. Test/Wait/WaitFor may race with one another; `WorkDestroy` must not race with another call using the same handle.

**Abort and destruction.** `boltcclCommAbort` is communicator-wide, idempotent, safe from any thread; every queued operation becomes terminal with `ABORTED` without touching its buffer, the active one after the transport is interrupted. The abort reason is queryable. `boltcclCommDestroy` with outstanding operations is safe and bounded (existing C++ abort/destruction semantics) but must not race with new calls on the same handle: the caller quiesces API entry first.

**Capabilities.** `boltcclCommSupportsAllReduce` answers per (rank, kind, dtype, op), avoiding a giant matrix in a struct.

**CUDA.** `boltcclRegisterCudaSupport` registers the CUDA memory provider process-wide (idempotent); host-only builds return `UNSUPPORTED`. `boltccl.h` never includes CUDA; the application passes its `cudaStream_t` through `native_handle`.

## 7. Handle rules

`NULL` is accepted by `WorkDestroy`, `CommDestroy`, `BootstrapDestroy` (SUCCESS) and is `INVALID_ARGUMENT` for every other function. Only `NULL` and currently valid handles are validated; use of a stale (already destroyed) pointer is application undefined behaviour and is not promised to be detected.

## 8. Not in v1

Hidden rendezvous bootstrap, `GroupStart`/`GroupEnd` ([ADR 0008](../adr/0008-nonblocking-submission-without-group-calls.md)), algorithm or topology controls, user tags, communicator split/shrink/grow, fault recovery, FP8/INT4 reductions, FP16/BF16 reduction at N>2, custom provider callbacks, Python/Rust/Swift bindings, and any non-IPv4 endpoint (the transport is IPv4 numeric in this release).
