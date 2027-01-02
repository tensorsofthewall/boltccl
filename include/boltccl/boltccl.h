/*
 * BoltCCL C ABI v2 (docs/reference/c-abi.md is authoritative).
 *
 * Plain C11, also valid C++. Only <stdint.h> and <stddef.h>; no CUDA, Metal or C++ header. The symbols live in the dedicated BoltCCL::boltccl_c target;
 * the C++ runtime (BoltCCL::boltccl) is not an ABI promise. Never renumber a constant, reorder or remove a field, remove a function or change a
 * signature in v1; growth is by appended struct fields (struct_size), new constants, new functions and new structs.
 */
#ifndef BOLTCCL_BOLTCCL_H
#define BOLTCCL_BOLTCCL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Decoration for exported functions. Empty on the static Linux/macOS build; a future Windows DLL defines BOLTCCL_SHARED / BOLTCCL_BUILDING_SHARED without
 * changing any signature. */
#ifndef BOLTCCL_API
#  if defined(_WIN32) && defined(BOLTCCL_SHARED)
#    ifdef BOLTCCL_BUILDING_SHARED
#      define BOLTCCL_API __declspec(dllexport)
#    else
#      define BOLTCCL_API __declspec(dllimport)
#    endif
#  else
#    define BOLTCCL_API
#  endif
#endif
#ifndef BOLTCCL_CALL
#  if defined(_WIN32) && !defined(_WIN64)
#    define BOLTCCL_CALL __cdecl
#  else
#    define BOLTCCL_CALL
#  endif
#endif

#define BOLTCCL_C_ABI_VERSION 2u

/* ---- fixed-width ABI storage (never a C enum) ------------------------------------------------------------------------------------------ */
typedef int32_t boltcclResult_t;
typedef int32_t boltcclDataType_t;
typedef int32_t boltcclReduceOp_t;
typedef int32_t boltcclMemoryKind_t;
typedef int32_t boltcclExecKind_t;

#define BOLTCCL_SUCCESS             0
#define BOLTCCL_INVALID_ARGUMENT    1
#define BOLTCCL_UNSUPPORTED         2
#define BOLTCCL_RESOURCE_EXHAUSTED  3
#define BOLTCCL_ABORTED             4
#define BOLTCCL_TIMEOUT             5
#define BOLTCCL_PROTOCOL_MISMATCH   6
#define BOLTCCL_TRANSPORT_ERROR     7
#define BOLTCCL_INTERNAL_ERROR      8
#define BOLTCCL_DEVICE_ERROR        9

#define BOLTCCL_INT32     0
#define BOLTCCL_INT64     1
#define BOLTCCL_FLOAT32   2
#define BOLTCCL_FLOAT64   3
#define BOLTCCL_INT8      4
#define BOLTCCL_UINT8     5
#define BOLTCCL_FLOAT16   6
#define BOLTCCL_BFLOAT16  7

#define BOLTCCL_SUM      0
#define BOLTCCL_PRODUCT  1
#define BOLTCCL_MIN      2
#define BOLTCCL_MAX      3

#define BOLTCCL_MEMORY_HOST          0
#define BOLTCCL_MEMORY_CUDA          1
#define BOLTCCL_MEMORY_METAL_SHARED  2

#define BOLTCCL_EXEC_DEFAULT      0
#define BOLTCCL_EXEC_CUDA_STREAM  1

#define BOLTCCL_ENDPOINT_BLOB_SIZE 256u

/* ---- opaque handles ---------------------------------------------------------------------------------------------------------------------- */
typedef struct boltcclComm_st      *boltcclComm_t;
typedef struct boltcclWork_st      *boltcclWork_t;
typedef struct boltcclBootstrap_st *boltcclBootstrap_t;

/* ---- structs. Every extensible struct starts with struct_size (zero-initialize, then set it to sizeof). Reserved fields must be zero. ----- */

/* The session identity: 16 random bytes, no addresses. One process generates it, the application distributes it to every rank. */
typedef struct boltcclUniqueId_st {
    uint8_t bytes[16];
} boltcclUniqueId;

/* A region of memory. Does not own it: the application keeps it valid (and unmodified for sends) until the operation is terminal, even if the Work
 * handle is destroyed first. */
typedef struct boltcclBuffer_st {
    uint32_t          struct_size;
    boltcclMemoryKind_t memory_kind;
    int32_t           device_ordinal; /* CUDA: the pointer's device, or -1 to take it from the pointer; -1 for host memory */
    uint32_t          reserved0;      /* must be 0 */
    void             *data;
    uint64_t          bytes;
    uint64_t          reserved1[2];   /* must be 0 */
} boltcclBuffer;

/* NULL means "the default context of the buffer's memory provider". */
typedef struct boltcclExecContext_st {
    uint32_t        struct_size;
    boltcclExecKind_t kind;
    void           *native_handle;    /* kind == BOLTCCL_EXEC_CUDA_STREAM: a cudaStream_t */
    uint64_t        reserved[1];      /* must be 0 */
} boltcclExecContext;

typedef struct boltcclBootstrapOptions_st {
    uint32_t    struct_size;
    uint32_t    reserved0;            /* must be 0 */
    const char *bind_host;            /* NULL -> "127.0.0.1"; dotted-quad IPv4 */
    const char *advertise_host;       /* NULL -> bind_host; must be reachable by the peers and must not be a wildcard */
    uint32_t    timeout_ms;           /* 0 -> 10000; bounds the whole bootstrap */
    uint32_t    reserved1;            /* must be 0 */
    uint64_t    reserved2[3];         /* must be 0 */
} boltcclBootstrapOptions;

/* One rank's published endpoints. Fixed size so an all-gather needs no length exchange. The payload is opaque: callers never parse it. */
typedef struct boltcclEndpointBlob_st {
    uint32_t struct_size;             /* BOLTCCL_ENDPOINT_BLOB_SIZE, written by boltcclBootstrapGetEndpoint */
    uint32_t format_version;          /* 1 */
    uint32_t used_bytes;
    uint32_t reserved;
    uint8_t  payload[240];
} boltcclEndpointBlob;

typedef struct boltcclCapabilities_st {
    uint32_t struct_size;
    uint32_t memory_kind_mask;        /* bit (1 << boltcclMemoryKind_t): every rank can use that kind */
    uint64_t effective_max_chunk;     /* bytes; 0 = no limit */
    uint64_t effective_alignment;     /* bytes */
    uint64_t reserved[3];             /* output: 0 */
} boltcclCapabilities;

/* Layout pins (64-bit pointers): a wrong size or offset is a compile error for every consumer. */
#if defined(UINTPTR_MAX) && UINTPTR_MAX == 0xffffffffffffffffu
#  define BOLTCCL_ASSERT_LAYOUT(cond, name) typedef char boltccl_layout_assert_##name[(cond) ? 1 : -1]
BOLTCCL_ASSERT_LAYOUT(sizeof(boltcclUniqueId) == 16, unique_id);
BOLTCCL_ASSERT_LAYOUT(sizeof(boltcclBuffer) == 48, buffer);
BOLTCCL_ASSERT_LAYOUT(offsetof(boltcclBuffer, data) == 16 && offsetof(boltcclBuffer, bytes) == 24, buffer_offsets);
BOLTCCL_ASSERT_LAYOUT(sizeof(boltcclExecContext) == 24, exec_context);
BOLTCCL_ASSERT_LAYOUT(offsetof(boltcclExecContext, native_handle) == 8, exec_context_offsets);
BOLTCCL_ASSERT_LAYOUT(sizeof(boltcclBootstrapOptions) == 56, bootstrap_options);
BOLTCCL_ASSERT_LAYOUT(offsetof(boltcclBootstrapOptions, bind_host) == 8 && offsetof(boltcclBootstrapOptions, timeout_ms) == 24, bootstrap_options_offsets);
BOLTCCL_ASSERT_LAYOUT(sizeof(boltcclEndpointBlob) == BOLTCCL_ENDPOINT_BLOB_SIZE, endpoint_blob);
BOLTCCL_ASSERT_LAYOUT(offsetof(boltcclEndpointBlob, payload) == 16, endpoint_blob_offsets);
BOLTCCL_ASSERT_LAYOUT(sizeof(boltcclCapabilities) == 48, capabilities);
#endif

/* ---- version and strings ---------------------------------------------------------------------------------------------------------------- */
BOLTCCL_API boltcclResult_t BOLTCCL_CALL boltcclGetAbiVersion(uint32_t *abi_version);
BOLTCCL_API boltcclResult_t BOLTCCL_CALL boltcclGetPackageVersion(uint32_t *major, uint32_t *minor, uint32_t *patch);
/* Static generic text for a result value; never NULL. */
BOLTCCL_API const char *BOLTCCL_CALL boltcclGetResultString(boltcclResult_t result);

/* ---- bootstrap: the application exchanges opaque endpoint blobs (docs/reference/c-abi-bootstrap.md) --------------------------------------------- */
BOLTCCL_API boltcclResult_t BOLTCCL_CALL boltcclGetUniqueId(boltcclUniqueId *id);
/* Binds this rank's listeners (ports chosen by the kernel) and owns them. `options` may be NULL. */
BOLTCCL_API boltcclResult_t BOLTCCL_CALL boltcclBootstrapBegin(uint32_t rank, uint32_t world_size, const boltcclUniqueId *id,
                                                       const boltcclBootstrapOptions *options, boltcclBootstrap_t *bootstrap);
/* Fills `blob` (set blob->struct_size to sizeof(boltcclEndpointBlob) first) with this rank's endpoints for the application to all-gather. */
BOLTCCL_API boltcclResult_t BOLTCCL_CALL boltcclBootstrapGetEndpoint(boltcclBootstrap_t bootstrap, boltcclEndpointBlob *blob);
/* `blobs` holds world_size blobs in rank order (index i is rank i). May be called once; afterwards the bootstrap can only be destroyed. */
BOLTCCL_API boltcclResult_t BOLTCCL_CALL boltcclBootstrapComplete(boltcclBootstrap_t bootstrap, const boltcclEndpointBlob *blobs, uint32_t blob_count,
                                                          boltcclComm_t *comm);
BOLTCCL_API boltcclResult_t BOLTCCL_CALL boltcclBootstrapDestroy(boltcclBootstrap_t bootstrap); /* NULL -> SUCCESS */

/* ---- communicator ----------------------------------------------------------------------------------------------------------------------- */
BOLTCCL_API boltcclResult_t BOLTCCL_CALL boltcclCommDestroy(boltcclComm_t comm); /* NULL -> SUCCESS; must not race with other calls on this handle */
BOLTCCL_API boltcclResult_t BOLTCCL_CALL boltcclCommGetRank(boltcclComm_t comm, uint32_t *rank);
BOLTCCL_API boltcclResult_t BOLTCCL_CALL boltcclCommGetSize(boltcclComm_t comm, uint32_t *world_size);
BOLTCCL_API boltcclResult_t BOLTCCL_CALL boltcclCommAbort(boltcclComm_t comm, const char *reason);
BOLTCCL_API boltcclResult_t BOLTCCL_CALL boltcclCommIsAborted(boltcclComm_t comm, int32_t *aborted);
/* Copies the abort reason (empty if none) into buf: at most capacity-1 characters plus a NUL; *required is the full length including the NUL. */
BOLTCCL_API boltcclResult_t BOLTCCL_CALL boltcclCommGetAbortReason(boltcclComm_t comm, char *buf, size_t capacity, size_t *required);
BOLTCCL_API boltcclResult_t BOLTCCL_CALL boltcclCommGetCapabilities(boltcclComm_t comm, boltcclCapabilities *capabilities);
BOLTCCL_API boltcclResult_t BOLTCCL_CALL boltcclCommSupportsAllReduce(boltcclComm_t comm, uint32_t rank, boltcclMemoryKind_t kind, boltcclDataType_t dtype,
                                                              boltcclReduceOp_t op, int32_t *supported);

/* ---- operations: every call returns a Work immediately and never waits for socket, peer, lane or staging progress ----------------------- */
BOLTCCL_API boltcclResult_t BOLTCCL_CALL boltcclSend(boltcclComm_t comm, const boltcclBuffer *buffer, uint32_t peer, const boltcclExecContext *ctx,
                                             boltcclWork_t *work);
BOLTCCL_API boltcclResult_t BOLTCCL_CALL boltcclRecv(boltcclComm_t comm, const boltcclBuffer *buffer, uint32_t peer, const boltcclExecContext *ctx,
                                             boltcclWork_t *work);
BOLTCCL_API boltcclResult_t BOLTCCL_CALL boltcclBarrier(boltcclComm_t comm, boltcclWork_t *work);
BOLTCCL_API boltcclResult_t BOLTCCL_CALL boltcclBroadcast(boltcclComm_t comm, const boltcclBuffer *buffer, uint32_t root, const boltcclExecContext *ctx,
                                                  boltcclWork_t *work);
/* recv->bytes must equal send->bytes * world_size; rank r's contribution lands at byte offset r * send->bytes. */
BOLTCCL_API boltcclResult_t BOLTCCL_CALL boltcclAllGather(boltcclComm_t comm, const boltcclBuffer *send, const boltcclBuffer *recv, const boltcclExecContext *ctx,
                                                  boltcclWork_t *work);
BOLTCCL_API boltcclResult_t BOLTCCL_CALL boltcclAllReduce(boltcclComm_t comm, const boltcclBuffer *send, const boltcclBuffer *recv, uint64_t count,
                                                  boltcclDataType_t dtype, boltcclReduceOp_t op, const boltcclExecContext *ctx, boltcclWork_t *work);

/* ---- work: the API return is the status of the QUERY; *operation_result is the terminal result of the asynchronous operation ------------ */
/* *done is 0 or 1; *operation_result is meaningful only if *done == 1 (it is initialized to BOLTCCL_SUCCESS). */
BOLTCCL_API boltcclResult_t BOLTCCL_CALL boltcclWorkTest(boltcclWork_t work, int32_t *done, boltcclResult_t *operation_result);
BOLTCCL_API boltcclResult_t BOLTCCL_CALL boltcclWorkWait(boltcclWork_t work, boltcclResult_t *operation_result);
/* Waits at most timeout_ms. Expiry returns BOLTCCL_SUCCESS with *done == 0 and changes nothing: it does not cancel, poison or complete the Work. */
BOLTCCL_API boltcclResult_t BOLTCCL_CALL boltcclWorkWaitFor(boltcclWork_t work, uint64_t timeout_ms, int32_t *done, boltcclResult_t *operation_result);
BOLTCCL_API boltcclResult_t BOLTCCL_CALL boltcclWorkGetErrorString(boltcclWork_t work, char *buf, size_t capacity, size_t *required);
/* Drops only the caller's handle: does NOT cancel the operation and does NOT permit freeing or modifying its buffer. NULL -> SUCCESS. */
BOLTCCL_API boltcclResult_t BOLTCCL_CALL boltcclWorkDestroy(boltcclWork_t work);

/* ---- CUDA: present in every build; host-only builds return BOLTCCL_UNSUPPORTED. Idempotent, process-wide. ---------------------------------- */
BOLTCCL_API boltcclResult_t BOLTCCL_CALL boltcclRegisterCudaSupport(void);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* BOLTCCL_BOLTCCL_H */
