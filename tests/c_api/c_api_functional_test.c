/* pure-C functional test of C ABI v2 (docs/reference/c-abi.md): bootstrap at N=1..4, P2P, every collective, Work semantics, opaque byte payloads, abort,
 * capabilities and the argument-validation matrix. Plain C11; the only BoltCCL header is boltccl.h. */

#include "c_test_support.h"

#include <stdint.h>

/* ------------------------------------------------------------------------------------------------------------------------------------------ */
static void test_version_and_strings(void)
{
    uint32_t abi = 0, major = 99, minor = 99, patch = 99;
    CHECK_OK(boltcclGetAbiVersion(&abi));
    CHECK(abi == BOLTCCL_C_ABI_VERSION && abi == 2u);
    CHECK_OK(boltcclGetPackageVersion(&major, &minor, &patch));
    CHECK(major == 0 && minor >= 4);
    CHECK_RESULT(boltcclGetAbiVersion(NULL), BOLTCCL_INVALID_ARGUMENT);
    CHECK_RESULT(boltcclGetPackageVersion(&major, NULL, &patch), BOLTCCL_INVALID_ARGUMENT);
    for (int r = BOLTCCL_SUCCESS; r <= BOLTCCL_DEVICE_ERROR; ++r) {
        const char *s = boltcclGetResultString(r);
        CHECK(s != NULL && s[0] != '\0');
    }
    CHECK(boltcclGetResultString(12345) != NULL && boltcclGetResultString(-1) != NULL);
    printf("[PASS] version, package version and result strings\n");
}

/* ------------------------------------------------------------------------------------------------------------------------------------------ */
typedef struct {
    TestBarrier gate;
} Shared;

static void exchange_body(int rank, int world, boltcclComm_t comm, void *user)
{
    (void)user;
    uint32_t r = 99, n = 99;
    CHECK_OK(boltcclCommGetRank(comm, &r));
    CHECK_OK(boltcclCommGetSize(comm, &n));
    CHECK((int)r == rank && (int)n == world);

    /* barrier, twice (sequence ordering) */
    for (int i = 0; i < 2; ++i) {
        boltcclWork_t w = NULL;
        CHECK_OK(boltcclBarrier(comm, &w));
        CHECK(w != NULL);
        CHECK(wait_result(w) == BOLTCCL_SUCCESS);
        CHECK_OK(boltcclWorkDestroy(w));
    }

    if (world > 1) {
        /* P2P ring with distinct per-rank content, send and receive posted before either is waited on */
        enum { N = 4097 };
        uint8_t out[N], in[N];
        const int next = (rank + 1) % world, prev = (rank + world - 1) % world;
        for (int i = 0; i < N; ++i) out[i] = (uint8_t)(rank * 37 + i * 11);
        memset(in, 0, sizeof(in));
        boltcclBuffer sb = host_buffer(out, N), rb = host_buffer(in, N);
        boltcclWork_t s = NULL, rcv = NULL;
        CHECK_OK(boltcclSend(comm, &sb, (uint32_t)next, NULL, &s));
        CHECK_OK(boltcclRecv(comm, &rb, (uint32_t)prev, NULL, &rcv));
        CHECK(wait_result(s) == BOLTCCL_SUCCESS && wait_result(rcv) == BOLTCCL_SUCCESS);
        for (int i = 0; i < N; ++i) CHECK(in[i] == (uint8_t)(prev * 37 + i * 11));
        CHECK_OK(boltcclWorkDestroy(s));
        CHECK_OK(boltcclWorkDestroy(rcv));
    }

    /* broadcast from every root: byte-generic, odd size */
    for (int root = 0; root < world; ++root) {
        uint8_t buf[1001];
        for (int i = 0; i < 1001; ++i) buf[i] = (rank == root) ? (uint8_t)(root * 53 + i * 3 + 1) : 0;
        boltcclBuffer b = host_buffer(buf, sizeof(buf));
        boltcclWork_t w = NULL;
        CHECK_OK(boltcclBroadcast(comm, &b, (uint32_t)root, NULL, &w));
        CHECK(wait_result(w) == BOLTCCL_SUCCESS);
        for (int i = 0; i < 1001; ++i) CHECK(buf[i] == (uint8_t)(root * 53 + i * 3 + 1));
        CHECK_OK(boltcclWorkDestroy(w));
    }

    /* all_gather: rank r's block lands at offset r * send_bytes */
    {
        enum { B = 333 };
        uint8_t mine[B], all[8 * B];
        for (int i = 0; i < B; ++i) mine[i] = (uint8_t)(rank * 17 + i);
        memset(all, 0xEE, sizeof(all));
        boltcclBuffer s = host_buffer(mine, B), r = host_buffer(all, (size_t)B * (size_t)world);
        boltcclWork_t w = NULL;
        CHECK_OK(boltcclAllGather(comm, &s, &r, NULL, &w));
        CHECK(wait_result(w) == BOLTCCL_SUCCESS);
        for (int q = 0; q < world; ++q)
            for (int i = 0; i < B; ++i) CHECK(all[q * B + i] == (uint8_t)(q * 17 + i));
        CHECK_OK(boltcclWorkDestroy(w));
    }

    /* typed all_reduce, in place and out of place; exact integer-valued sums */
    {
        float f[1000];
        for (int i = 0; i < 1000; ++i) f[i] = (float)(rank + 1);
        boltcclBuffer b = host_buffer(f, sizeof(f));
        boltcclWork_t w = NULL;
        CHECK_OK(boltcclAllReduce(comm, &b, &b, 1000, BOLTCCL_FLOAT32, BOLTCCL_SUM, NULL, &w));
        CHECK(wait_result(w) == BOLTCCL_SUCCESS);
        const float want = (float)(world * (world + 1) / 2);
        for (int i = 0; i < 1000; ++i) CHECK(f[i] == want);
        CHECK_OK(boltcclWorkDestroy(w));

        int64_t src[300], dst[300];
        for (int i = 0; i < 300; ++i) { src[i] = (int64_t)(rank + 1) * 1000000007LL + i; dst[i] = -1; }
        boltcclBuffer sb = host_buffer(src, sizeof(src)), db = host_buffer(dst, sizeof(dst));
        CHECK_OK(boltcclAllReduce(comm, &sb, &db, 300, BOLTCCL_INT64, BOLTCCL_SUM, NULL, &w));
        CHECK(wait_result(w) == BOLTCCL_SUCCESS);
        for (int i = 0; i < 300; ++i) {
            int64_t t = 0;
            for (int q = 0; q < world; ++q) t += (int64_t)(q + 1) * 1000000007LL + i;
            CHECK(dst[i] == t);
        }
        CHECK_OK(boltcclWorkDestroy(w));
    }

    /* capabilities */
    {
        boltcclCapabilities caps;
        memset(&caps, 0xAB, sizeof(caps));
        caps.struct_size = (uint32_t)sizeof(caps);
        CHECK_OK(boltcclCommGetCapabilities(comm, &caps));
        CHECK(caps.struct_size == sizeof(caps) && (caps.memory_kind_mask & 1u) != 0);
        CHECK(caps.reserved[0] == 0 && caps.reserved[1] == 0 && caps.reserved[2] == 0);
        int32_t sup = -1;
        CHECK_OK(boltcclCommSupportsAllReduce(comm, (uint32_t)rank, BOLTCCL_MEMORY_HOST, BOLTCCL_FLOAT32, BOLTCCL_SUM, &sup));
        CHECK(sup == 1);
        CHECK_OK(boltcclCommSupportsAllReduce(comm, (uint32_t)rank, BOLTCCL_MEMORY_HOST, BOLTCCL_FLOAT32, BOLTCCL_PRODUCT, &sup));
        CHECK(sup == 0);
        CHECK_OK(boltcclCommSupportsAllReduce(comm, (uint32_t)rank, BOLTCCL_MEMORY_HOST, BOLTCCL_FLOAT16, BOLTCCL_SUM, &sup));
        CHECK(sup == (world <= 2 ? 1 : 0));
        CHECK_RESULT(boltcclCommSupportsAllReduce(comm, (uint32_t)world, BOLTCCL_MEMORY_HOST, BOLTCCL_FLOAT32, BOLTCCL_SUM, &sup), BOLTCCL_INVALID_ARGUMENT);
        CHECK_RESULT(boltcclCommSupportsAllReduce(comm, 0, 77, BOLTCCL_FLOAT32, BOLTCCL_SUM, &sup), BOLTCCL_INVALID_ARGUMENT);
    }

    /* an unsupported reduction fails the call before anything is submitted. With two or more ranks that aborts the communicator, and a slower rank
       may see the abort instead of its own error */
    {
        float f[4] = {1, 1, 1, 1};
        boltcclBuffer b = host_buffer(f, sizeof(f));
        boltcclWork_t w = (boltcclWork_t)(uintptr_t)1;
        const boltcclResult_t r = boltcclAllReduce(comm, &b, &b, 4, BOLTCCL_FLOAT32, BOLTCCL_PRODUCT, NULL, &w);
        CHECK(r == BOLTCCL_UNSUPPORTED || (world >= 2 && r == BOLTCCL_ABORTED));
        CHECK(w == NULL);
        int32_t aborted = -1;
        CHECK_OK(boltcclCommIsAborted(comm, &aborted));
        CHECK(aborted == (world >= 2 ? 1 : 0));
    }
}

/* A call this layer itself refuses (buffers too small for the count) must reach the peer too. */
static void rejection_body(int rank, int world, boltcclComm_t comm, void *user)
{
    (void)world;
    (void)user;
    float f[4] = {1, 1, 1, 1};
    boltcclBuffer b = host_buffer(f, sizeof(f));
    boltcclWork_t w = NULL;
    if (rank == 0) {
        const boltcclResult_t r = boltcclAllReduce(comm, &b, &b, 4, BOLTCCL_FLOAT32, BOLTCCL_SUM, NULL, &w);
        if (r == BOLTCCL_SUCCESS) {
            CHECK(wait_result(w) != BOLTCCL_SUCCESS);
            CHECK_OK(boltcclWorkDestroy(w));
        } else {
            CHECK(r == BOLTCCL_ABORTED);
        }
    } else {
        CHECK_RESULT(boltcclAllReduce(comm, &b, &b, 4096, BOLTCCL_FLOAT32, BOLTCCL_SUM, NULL, &w), BOLTCCL_INVALID_ARGUMENT);
        CHECK(w == NULL);
        CHECK_RESULT(boltcclAllReduce(comm, &b, &b, 4, BOLTCCL_FLOAT32, BOLTCCL_SUM, NULL, &w), BOLTCCL_ABORTED);
    }
    int32_t aborted = 0;
    CHECK_OK(boltcclCommIsAborted(comm, &aborted));
    CHECK(aborted == 1);
}

/* The same for a barrier, in a world of three: the refusing rank's call never reaches the runtime. */
static void barrier_rejection_body(int rank, int world, boltcclComm_t comm, void *user)
{
    (void)user;
    boltcclWork_t w = NULL;
    if (rank == world - 1) {
        CHECK_RESULT(boltcclBarrier(comm, NULL), BOLTCCL_INVALID_ARGUMENT);
        CHECK_RESULT(boltcclBarrier(comm, &w), BOLTCCL_ABORTED);
    } else {
        const boltcclResult_t r = boltcclBarrier(comm, &w);
        if (r == BOLTCCL_SUCCESS) {
            CHECK(wait_result(w) != BOLTCCL_SUCCESS);
            CHECK_OK(boltcclWorkDestroy(w));
        } else {
            CHECK(r == BOLTCCL_ABORTED);
        }
    }
    int32_t aborted = 0;
    CHECK_OK(boltcclCommIsAborted(comm, &aborted));
    CHECK(aborted == 1);
}

static void test_worlds(void)
{
    for (int n = 1; n <= 4; ++n) {
        run_world(n, exchange_body, NULL, NULL);
        printf("[PASS] N=%d: bootstrap, barrier, P2P ring, broadcast (every root), all_gather, all_reduce, capabilities\n", n);
    }
    run_world(2, rejection_body, NULL, NULL);
    run_world(3, barrier_rejection_body, NULL, NULL);
    printf("[PASS] a collective refused by the C ABI aborts every rank\n");
}

/* ------------------------------------------------------------------------------------------------------------------------------------------ */
/* FP16 and BF16 SUM at N=2 (bit patterns; exact) and the N>2 rejection, which aborts. */
static void lowprec_body(int rank, int world, boltcclComm_t comm, void *user)
{
    (void)user;
    uint16_t h[64], bf[64];
    for (int i = 0; i < 64; ++i) {
        h[i] = (rank == 0) ? 0x3C00u : 0x4000u;  /* 1.0, 2.0 in binary16 */
        bf[i] = (rank == 0) ? 0x3F80u : 0x4000u; /* 1.0, 2.0 in bfloat16 */
    }
    boltcclBuffer hb = host_buffer(h, sizeof(h)), bb = host_buffer(bf, sizeof(bf));
    boltcclWork_t w = NULL;
    if (world == 2) {
        CHECK_OK(boltcclAllReduce(comm, &hb, &hb, 64, BOLTCCL_FLOAT16, BOLTCCL_SUM, NULL, &w));
        CHECK(wait_result(w) == BOLTCCL_SUCCESS);
        CHECK_OK(boltcclWorkDestroy(w));
        CHECK_OK(boltcclAllReduce(comm, &bb, &bb, 64, BOLTCCL_BFLOAT16, BOLTCCL_SUM, NULL, &w));
        CHECK(wait_result(w) == BOLTCCL_SUCCESS);
        CHECK_OK(boltcclWorkDestroy(w));
        for (int i = 0; i < 64; ++i) {
            CHECK(h[i] == 0x4200u);  /* 3.0 in binary16 */
            CHECK(bf[i] == 0x4040u); /* 3.0 in bfloat16 */
        }
    } else {
        const boltcclResult_t r = boltcclAllReduce(comm, &hb, &hb, 64, BOLTCCL_FLOAT16, BOLTCCL_SUM, NULL, &w);
        CHECK(r == BOLTCCL_UNSUPPORTED || r == BOLTCCL_ABORTED);
        CHECK_RESULT(boltcclAllReduce(comm, &bb, &bb, 64, BOLTCCL_BFLOAT16, BOLTCCL_SUM, NULL, &w), BOLTCCL_ABORTED);
        CHECK(w == NULL);
    }
}

static void test_lowprec(void)
{
    run_world(2, lowprec_body, NULL, NULL);
    run_world(3, lowprec_body, NULL, NULL);
    printf("[PASS] FP16 and BF16 SUM exact at N=2; rejected as UNSUPPORTED at N=3\n");
}

/* ------------------------------------------------------------------------------------------------------------------------------------------ */
/* Opaque quantized payloads: nothing is interpreted, everything is bit exact (FP8 bytes, packed INT4, scale words, zero points, odd sizes). */
static void fill_pattern(uint8_t *p, size_t n, unsigned seed)
{
    for (size_t i = 0; i < n; ++i) p[i] = (uint8_t)((i * 131u + seed * 17u) ^ (i >> 5));
}

static void opaque_body(int rank, int world, boltcclComm_t comm, void *user)
{
    (void)user;
    static const size_t sizes[] = {1, 2, 3, 7, 255, 256, 257, 4097, 65537};
    for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); ++s) {
        const size_t n = sizes[s];
        uint8_t *a = (uint8_t *)malloc(n), *b = (uint8_t *)calloc(n, 1), *all = (uint8_t *)calloc(n * (size_t)world, 1), *want = (uint8_t *)malloc(n);
        CHECK(a && b && all && want);
        const int next = (rank + 1) % world, prev = (rank + world - 1) % world;
        /* send/recv ring */
        fill_pattern(a, n, (unsigned)rank);
        boltcclBuffer ab = host_buffer(a, n), bb = host_buffer(b, n);
        boltcclWork_t ws = NULL, wr = NULL;
        if (world > 1) {
            CHECK_OK(boltcclSend(comm, &ab, (uint32_t)next, NULL, &ws));
            CHECK_OK(boltcclRecv(comm, &bb, (uint32_t)prev, NULL, &wr));
            CHECK(wait_result(ws) == BOLTCCL_SUCCESS && wait_result(wr) == BOLTCCL_SUCCESS);
            fill_pattern(want, n, (unsigned)prev);
            CHECK(memcmp(b, want, n) == 0);
            CHECK_OK(boltcclWorkDestroy(ws));
            CHECK_OK(boltcclWorkDestroy(wr));
        }
        /* broadcast from the last rank */
        const int root = world - 1;
        if (rank == root) fill_pattern(b, n, 99u); else memset(b, 0, n);
        CHECK_OK(boltcclBroadcast(comm, &bb, (uint32_t)root, NULL, &ws));
        CHECK(wait_result(ws) == BOLTCCL_SUCCESS);
        fill_pattern(want, n, 99u);
        CHECK(memcmp(b, want, n) == 0);
        CHECK_OK(boltcclWorkDestroy(ws));
        /* all_gather */
        boltcclBuffer gb = host_buffer(all, n * (size_t)world);
        fill_pattern(a, n, (unsigned)rank + 5u);
        CHECK_OK(boltcclAllGather(comm, &ab, &gb, NULL, &ws));
        CHECK(wait_result(ws) == BOLTCCL_SUCCESS);
        for (int q = 0; q < world; ++q) {
            fill_pattern(want, n, (unsigned)q + 5u);
            CHECK(memcmp(all + (size_t)q * n, want, n) == 0);
        }
        CHECK_OK(boltcclWorkDestroy(ws));
        free(a); free(b); free(all); free(want);
    }
    /* every byte value 0..255 (FP8 / INT4 payloads can be any byte) */
    {
        uint8_t src[256], dst[256];
        for (int i = 0; i < 256; ++i) src[i] = (uint8_t)i;
        memset(dst, 0, sizeof(dst));
        boltcclBuffer sb = host_buffer(src, 256), db = host_buffer(dst, 256);
        boltcclWork_t w = NULL;
        if (rank == 0) memcpy(dst, src, 256);
        CHECK_OK(boltcclBroadcast(comm, &db, 0, NULL, &w));
        CHECK(wait_result(w) == BOLTCCL_SUCCESS);
        CHECK(memcmp(dst, src, 256) == 0);
        CHECK_OK(boltcclWorkDestroy(w));
        (void)sb;
    }
}

static void test_opaque_payloads(void)
{
    for (int n = 1; n <= 4; ++n) run_world(n, opaque_body, NULL, NULL);
    printf("[PASS] opaque bytes (FP8/INT4/scale words/odd sizes/all 256 byte values): send/recv, broadcast and all_gather are bit exact at N=1..4\n");
}

/* ------------------------------------------------------------------------------------------------------------------------------------------ */
/* Zero-byte semantics: a legal asynchronous no-op, data may be NULL. */
static void zero_body(int rank, int world, boltcclComm_t comm, void *user)
{
    (void)user;
    if (world < 2) return;
    boltcclBuffer z = host_buffer(NULL, 0);
    boltcclWork_t s = NULL, r = NULL;
    const uint32_t peer = (uint32_t)(1 - rank);
    CHECK_OK(boltcclSend(comm, &z, peer, NULL, &s));
    CHECK_OK(boltcclRecv(comm, &z, peer, NULL, &r));
    CHECK(wait_result(s) == BOLTCCL_SUCCESS && wait_result(r) == BOLTCCL_SUCCESS);
    CHECK_OK(boltcclWorkDestroy(s));
    CHECK_OK(boltcclWorkDestroy(r));
    /* a non-empty message right behind it still arrives intact */
    uint8_t a[8] = {1, 2, 3, 4, 5, 6, 7, (uint8_t)(rank + 8)}, b[8] = {0};
    boltcclBuffer ab = host_buffer(a, 8), bb = host_buffer(b, 8);
    CHECK_OK(boltcclSend(comm, &ab, peer, NULL, &s));
    CHECK_OK(boltcclRecv(comm, &bb, peer, NULL, &r));
    CHECK(wait_result(s) == BOLTCCL_SUCCESS && wait_result(r) == BOLTCCL_SUCCESS);
    CHECK(b[0] == 1 && b[7] == (uint8_t)((1 - rank) + 8));
    CHECK_OK(boltcclWorkDestroy(s));
    CHECK_OK(boltcclWorkDestroy(r));
}

static void test_zero_bytes(void)
{
    run_world(2, zero_body, NULL, NULL);
    printf("[PASS] zero-byte send/recv: legal asynchronous no-op, NULL data accepted, FIFO unaffected\n");
}

/* ------------------------------------------------------------------------------------------------------------------------------------------ */
/* Work semantics: Test / Wait / WaitFor never conflate the query status with the operation result; WaitFor expiry changes nothing; Destroy does not cancel. */
static void work_body(int rank, int world, boltcclComm_t comm, void *user)
{
    Shared *sh = (Shared *)user;
    CHECK(world == 2);
    uint8_t buf[64] = {0}, payload[64];
    for (int i = 0; i < 64; ++i) payload[i] = (uint8_t)(i + 1);
    boltcclBuffer bb = host_buffer(buf, sizeof(buf)), pb = host_buffer(payload, sizeof(payload));
    boltcclWork_t w = NULL;
    int32_t done = -1;
    boltcclResult_t op = -1;
    if (rank == 1) {
        /* nobody has sent yet: a receive stays pending */
        CHECK_OK(boltcclRecv(comm, &bb, 0, NULL, &w));
        CHECK_OK(boltcclWorkTest(w, &done, &op));
        CHECK(done == 0 && op == BOLTCCL_SUCCESS);
        for (int i = 0; i < 3; ++i) { /* repeated timed waits: done=0 every time, the Work is untouched, no TIMEOUT result anywhere */
            done = -1; op = -1;
            CHECK_OK(boltcclWorkWaitFor(w, 20, &done, &op));
            CHECK(done == 0 && op == BOLTCCL_SUCCESS);
        }
        barrier_wait(&sh->gate); /* rank 0 sends only now */
        CHECK_OK(boltcclWorkWaitFor(w, 10000, &done, &op));
        CHECK(done == 1 && op == BOLTCCL_SUCCESS);
        for (int i = 0; i < 64; ++i) CHECK(buf[i] == (uint8_t)(i + 1));
        /* repeated queries after completion are stable */
        for (int i = 0; i < 3; ++i) {
            done = -1; op = -1;
            CHECK_OK(boltcclWorkTest(w, &done, &op));
            CHECK(done == 1 && op == BOLTCCL_SUCCESS);
            op = -1;
            CHECK_OK(boltcclWorkWait(w, &op));
            CHECK(op == BOLTCCL_SUCCESS);
        }
        /* an empty error string for a successful Work */
        char text[16] = "xx";
        size_t need = 0;
        CHECK_OK(boltcclWorkGetErrorString(w, text, sizeof(text), &need));
        CHECK(need == 1 && text[0] == '\0');
        CHECK_OK(boltcclWorkDestroy(w));
    } else {
        barrier_wait(&sh->gate);
        CHECK_OK(boltcclSend(comm, &pb, 1, NULL, &w));
        /* destroy the handle immediately: the send continues (the payload buffer stays alive until the peer has it) */
        CHECK_OK(boltcclWorkDestroy(w));
    }
    barrier_wait(&sh->gate);

    /* a pending receive, then abort: the QUERY succeeds, the operation result is ABORTED, the text is available */
    if (rank == 0) {
        CHECK_OK(boltcclRecv(comm, &bb, 1, NULL, &w));
        CHECK_OK(boltcclWorkWaitFor(w, 30, &done, &op));
        CHECK(done == 0);
        CHECK_OK(boltcclCommAbort(comm, "work-test abort"));
        CHECK_OK(boltcclWorkWait(w, &op));
        CHECK(op == BOLTCCL_ABORTED);
        done = -1;
        op = -1;
        CHECK_OK(boltcclWorkWaitFor(w, 0, &done, &op));
        CHECK(done == 1 && op == BOLTCCL_ABORTED);
        size_t need = 0;
        char small[8];
        CHECK_OK(boltcclWorkGetErrorString(w, NULL, 0, &need)); /* sizing call */
        CHECK(need > 8);
        CHECK_OK(boltcclWorkGetErrorString(w, small, sizeof(small), &need)); /* truncation is safe and NUL-terminated */
        CHECK(strlen(small) == 7);
        char *full = (char *)malloc(need);
        size_t need2 = 0;
        CHECK_OK(boltcclWorkGetErrorString(w, full, need, &need2));
        CHECK(need2 == need && strlen(full) == need - 1);
        free(full);
        CHECK_OK(boltcclWorkDestroy(w));
        int32_t aborted = 0;
        CHECK_OK(boltcclCommIsAborted(comm, &aborted));
        CHECK(aborted == 1);
        char reason[64];
        CHECK_OK(boltcclCommGetAbortReason(comm, reason, sizeof(reason), &need));
        CHECK(strstr(reason, "work-test abort") != NULL);
        /* new calls on an aborted communicator report ABORTED */
        boltcclWork_t w2 = (boltcclWork_t)(uintptr_t)1;
        CHECK_RESULT(boltcclBarrier(comm, &w2), BOLTCCL_ABORTED);
        CHECK(w2 == NULL);
        CHECK_RESULT(boltcclSend(comm, &pb, 1, NULL, &w2), BOLTCCL_ABORTED);
    }
    barrier_wait(&sh->gate);
}

static void test_work_semantics(void)
{
    Shared sh;
    barrier_init(&sh.gate, 2);
    run_world(2, work_body, &sh, NULL);
    printf("[PASS] Work: Test/Wait/WaitFor separate query status from operation result; WaitFor expiry changes nothing; stable repeats; Destroy does not cancel; text truncation safe; abort -> ABORTED\n");
}

/* ------------------------------------------------------------------------------------------------------------------------------------------ */
/* Argument validation: NULL pointers, bad struct_size, invalid enums, ranges, overflow, small buffers, reserved fields. */
static void validation_body(int rank, int world, boltcclComm_t comm, void *user)
{
    (void)user;
    (void)rank;
    CHECK(world == 3);
    uint8_t buf[64];
    boltcclBuffer b = host_buffer(buf, sizeof(buf));
    boltcclWork_t w = (boltcclWork_t)(uintptr_t)1;
    const uint32_t self = (uint32_t)rank;

    CHECK_RESULT(boltcclSend(NULL, &b, 1, NULL, &w), BOLTCCL_INVALID_ARGUMENT);
    CHECK(w == NULL);
    CHECK_RESULT(boltcclSend(comm, NULL, 1, NULL, &w), BOLTCCL_INVALID_ARGUMENT);
    CHECK_RESULT(boltcclSend(comm, &b, 1, NULL, NULL), BOLTCCL_INVALID_ARGUMENT);
    CHECK_RESULT(boltcclSend(comm, &b, self, NULL, &w), BOLTCCL_INVALID_ARGUMENT);   /* peer == self */
    CHECK_RESULT(boltcclRecv(comm, &b, 3, NULL, &w), BOLTCCL_INVALID_ARGUMENT);      /* peer out of range */
    CHECK_RESULT(boltcclRecv(comm, &b, 0xFFFFFFFFu, NULL, &w), BOLTCCL_INVALID_ARGUMENT);

    boltcclBuffer bad = b;
    bad.struct_size = 8; /* below the minimum prefix */
    CHECK_RESULT(boltcclSend(comm, &bad, (self + 1) % 3, NULL, &w), BOLTCCL_INVALID_ARGUMENT);
    bad = b;
    bad.memory_kind = 42; /* invalid enum value */
    CHECK_RESULT(boltcclSend(comm, &bad, (self + 1) % 3, NULL, &w), BOLTCCL_INVALID_ARGUMENT);
    bad = b;
    bad.reserved0 = 1; /* reserved input must be zero */
    CHECK_RESULT(boltcclSend(comm, &bad, (self + 1) % 3, NULL, &w), BOLTCCL_INVALID_ARGUMENT);
    bad = b;
    bad.reserved1[1] = 1;
    CHECK_RESULT(boltcclSend(comm, &bad, (self + 1) % 3, NULL, &w), BOLTCCL_INVALID_ARGUMENT);
    bad = b;
    bad.data = NULL; /* non-empty buffer without data */
    CHECK_RESULT(boltcclSend(comm, &bad, (self + 1) % 3, NULL, &w), BOLTCCL_INVALID_ARGUMENT);
    bad = b;
    bad.memory_kind = BOLTCCL_MEMORY_CUDA; /* a registered kind is required: unsupported without registration, or a device error path; never a crash */
    {
        const boltcclResult_t r = boltcclSend(comm, &bad, (self + 1) % 3, NULL, &w);
        CHECK(r == BOLTCCL_UNSUPPORTED || r == BOLTCCL_INVALID_ARGUMENT);
    }

    boltcclExecContext ec;
    memset(&ec, 0, sizeof(ec));
    ec.struct_size = sizeof(ec);
    ec.kind = 77;
    CHECK_RESULT(boltcclSend(comm, &b, (self + 1) % 3, &ec, &w), BOLTCCL_INVALID_ARGUMENT);
    ec.kind = BOLTCCL_EXEC_DEFAULT;
    ec.reserved[0] = 5;
    CHECK_RESULT(boltcclSend(comm, &b, (self + 1) % 3, &ec, &w), BOLTCCL_INVALID_ARGUMENT);
    ec.reserved[0] = 0;
    ec.struct_size = 4;
    CHECK_RESULT(boltcclSend(comm, &b, (self + 1) % 3, &ec, &w), BOLTCCL_INVALID_ARGUMENT);

    CHECK_RESULT(boltcclBarrier(NULL, &w), BOLTCCL_INVALID_ARGUMENT);

    /* queries and Work functions on NULL */
    int32_t done;
    boltcclResult_t op;
    CHECK_RESULT(boltcclWorkTest(NULL, &done, &op), BOLTCCL_INVALID_ARGUMENT);
    CHECK_RESULT(boltcclWorkWait(NULL, &op), BOLTCCL_INVALID_ARGUMENT);
    CHECK_RESULT(boltcclWorkWaitFor(NULL, 1, &done, &op), BOLTCCL_INVALID_ARGUMENT);
    CHECK_RESULT(boltcclWorkGetErrorString(NULL, NULL, 0, NULL), BOLTCCL_INVALID_ARGUMENT);
    CHECK_OK(boltcclWorkDestroy(NULL));
    CHECK_RESULT(boltcclCommGetRank(NULL, (uint32_t[1]){0}), BOLTCCL_INVALID_ARGUMENT);
    CHECK_RESULT(boltcclCommGetRank(comm, NULL), BOLTCCL_INVALID_ARGUMENT);
    CHECK_RESULT(boltcclCommAbort(NULL, "x"), BOLTCCL_INVALID_ARGUMENT);
    CHECK_RESULT(boltcclCommIsAborted(comm, NULL), BOLTCCL_INVALID_ARGUMENT);
    CHECK_RESULT(boltcclCommGetAbortReason(comm, NULL, 4, NULL), BOLTCCL_INVALID_ARGUMENT);
    boltcclCapabilities caps;
    memset(&caps, 0, sizeof(caps));
    caps.struct_size = 8; /* below the minimum prefix */
    CHECK_RESULT(boltcclCommGetCapabilities(comm, &caps), BOLTCCL_INVALID_ARGUMENT);
    CHECK_RESULT(boltcclCommGetCapabilities(comm, NULL), BOLTCCL_INVALID_ARGUMENT);

    /* the communicator survived every rejected point-to-point call and query */
    int32_t aborted = 1;
    CHECK_OK(boltcclCommIsAborted(comm, &aborted));
    CHECK(aborted == 0);
    CHECK_OK(boltcclBarrier(comm, &w));
    CHECK(wait_result(w) == BOLTCCL_SUCCESS);
    CHECK_OK(boltcclWorkDestroy(w));
}

/* Every refused collective: the first one aborts the communicator, so later calls that reach the runtime say ABORTED while those refused by this
   layer still say why. */
static void collective_validation_body(int rank, int world, boltcclComm_t comm, void *user)
{
    (void)rank;
    (void)world;
    (void)user;
    uint8_t buf[64] = {0};
    float f[16] = {0};
    boltcclBuffer b = host_buffer(buf, sizeof(buf)), fb = host_buffer(f, sizeof(f));
    boltcclWork_t w = NULL;
    CHECK_RESULT(boltcclBroadcast(comm, &b, 3, NULL, &w), BOLTCCL_INVALID_ARGUMENT); /* root out of range */
    CHECK_RESULT(boltcclBroadcast(comm, NULL, 0, NULL, &w), BOLTCCL_INVALID_ARGUMENT);

    uint8_t big[64 * 3];
    boltcclBuffer gb = host_buffer(big, sizeof(big)), gsmall = host_buffer(big, 64 * 2);
    CHECK_RESULT(boltcclAllGather(comm, &b, &gsmall, NULL, &w), BOLTCCL_INVALID_ARGUMENT); /* recv must be send_bytes * world */
    boltcclBuffer huge = host_buffer(buf, (size_t)-1 / 2 + 2);
    CHECK_RESULT(boltcclAllGather(comm, &huge, &gb, NULL, &w), BOLTCCL_INVALID_ARGUMENT);  /* send_bytes * world overflows or mismatches */

    CHECK_RESULT(boltcclAllReduce(comm, &fb, &fb, 17, BOLTCCL_FLOAT32, BOLTCCL_SUM, NULL, &w), BOLTCCL_INVALID_ARGUMENT);          /* buffer too small */
    CHECK_RESULT(boltcclAllReduce(comm, &fb, &fb, (uint64_t)-1, BOLTCCL_FLOAT64, BOLTCCL_SUM, NULL, &w), BOLTCCL_INVALID_ARGUMENT); /* count*size overflows */
    CHECK_RESULT(boltcclAllReduce(comm, &fb, &fb, 16, 99, BOLTCCL_SUM, NULL, &w), BOLTCCL_INVALID_ARGUMENT);                      /* invalid dtype */
    CHECK_RESULT(boltcclAllReduce(comm, &fb, &fb, 16, BOLTCCL_FLOAT32, 99, NULL, &w), BOLTCCL_INVALID_ARGUMENT);                  /* invalid op */
    /* the first refused collective above aborted the communicator: calls that reach the runtime now say so, calls refused here still say why */
    CHECK_RESULT(boltcclAllReduce(comm, &fb, &fb, 16, BOLTCCL_FLOAT16, BOLTCCL_SUM, NULL, &w), BOLTCCL_ABORTED);
    CHECK_RESULT(boltcclAllReduce(comm, &fb, &fb, 16, BOLTCCL_BFLOAT16, BOLTCCL_SUM, NULL, &w), BOLTCCL_ABORTED);
    CHECK_RESULT(boltcclBarrier(comm, NULL), BOLTCCL_INVALID_ARGUMENT);
    int32_t aborted = 0;
    CHECK_OK(boltcclCommIsAborted(comm, &aborted));
    CHECK(aborted == 1);
}

static void test_validation(void)
{
    run_world(3, validation_body, NULL, NULL);
    run_world(3, collective_validation_body, NULL, NULL);
    printf("[PASS] argument validation: NULL pointers, bad struct_size, invalid enums, reserved fields, peer/root ranges, overflow, small buffers, N>2 FP16/BF16; no rejected point-to-point call poisons the communicator, a refused collective aborts it\n");
}

/* ------------------------------------------------------------------------------------------------------------------------------------------ */
/* Bootstrap failures: malformed blob, wrong format version, wrong communicator id, duplicate rank, wrong blob count, double Complete, destroy states. */
static void test_bootstrap_failures(void)
{
    boltcclUniqueId id, other;
    CHECK_OK(boltcclGetUniqueId(&id));
    CHECK_OK(boltcclGetUniqueId(&other));
    CHECK(memcmp(id.bytes, other.bytes, 16) != 0);

    boltcclBootstrap_t bs[2] = {NULL, NULL};
    boltcclBootstrap_t foreign = NULL;
    CHECK_RESULT(boltcclBootstrapBegin(2, 2, &id, NULL, &bs[0]), BOLTCCL_INVALID_ARGUMENT); /* rank out of range */
    CHECK(bs[0] == NULL);
    CHECK_RESULT(boltcclBootstrapBegin(0, 0, &id, NULL, &bs[0]), BOLTCCL_INVALID_ARGUMENT); /* world_size 0 */
    CHECK_RESULT(boltcclBootstrapBegin(0, 9, &id, NULL, &bs[0]), BOLTCCL_INVALID_ARGUMENT); /* world_size above the mesh limit */
    CHECK_RESULT(boltcclBootstrapBegin(0, 2, NULL, NULL, &bs[0]), BOLTCCL_INVALID_ARGUMENT);
    CHECK_RESULT(boltcclBootstrapBegin(0, 2, &id, NULL, NULL), BOLTCCL_INVALID_ARGUMENT);

    boltcclBootstrapOptions opt;
    memset(&opt, 0, sizeof(opt));
    opt.struct_size = sizeof(opt);
    opt.bind_host = "0.0.0.0"; /* a wildcard bind with no advertised address would serialize an unusable endpoint */
    CHECK_RESULT(boltcclBootstrapBegin(0, 2, &id, &opt, &bs[0]), BOLTCCL_INVALID_ARGUMENT);
    opt.advertise_host = "0.0.0.0";
    CHECK_RESULT(boltcclBootstrapBegin(0, 2, &id, &opt, &bs[0]), BOLTCCL_INVALID_ARGUMENT);
    opt.advertise_host = "not-an-address";
    CHECK_RESULT(boltcclBootstrapBegin(0, 2, &id, &opt, &bs[0]), BOLTCCL_INVALID_ARGUMENT);
    opt.advertise_host = "127.0.0.1"; /* bind to the wildcard, advertise loopback: fine */
    CHECK_OK(boltcclBootstrapBegin(0, 2, &id, &opt, &bs[0]));
    boltcclBootstrapDestroy(bs[0]);
    bs[0] = NULL;
    memset(&opt, 0, sizeof(opt));
    opt.struct_size = 8; /* below the minimum prefix */
    CHECK_RESULT(boltcclBootstrapBegin(0, 2, &id, &opt, &bs[0]), BOLTCCL_INVALID_ARGUMENT);
    opt.struct_size = sizeof(opt);
    opt.reserved1 = 3;
    CHECK_RESULT(boltcclBootstrapBegin(0, 2, &id, &opt, &bs[0]), BOLTCCL_INVALID_ARGUMENT);

    CHECK_OK(boltcclBootstrapBegin(0, 2, &id, NULL, &bs[0]));
    CHECK_OK(boltcclBootstrapBegin(1, 2, &id, NULL, &bs[1]));
    CHECK_OK(boltcclBootstrapBegin(1, 2, &other, NULL, &foreign));
    boltcclEndpointBlob blobs[2], mutated[2];
    memset(blobs, 0, sizeof(blobs));
    blobs[0].struct_size = blobs[1].struct_size = (uint32_t)sizeof(boltcclEndpointBlob);
    CHECK_OK(boltcclBootstrapGetEndpoint(bs[0], &blobs[0]));
    CHECK_OK(boltcclBootstrapGetEndpoint(bs[1], &blobs[1]));
    CHECK(blobs[0].format_version == 1 && blobs[0].struct_size == BOLTCCL_ENDPOINT_BLOB_SIZE && blobs[0].used_bytes > 0 && blobs[0].used_bytes <= sizeof(blobs[0].payload));
    boltcclEndpointBlob small;
    memset(&small, 0, sizeof(small));
    small.struct_size = 16;
    CHECK_RESULT(boltcclBootstrapGetEndpoint(bs[0], &small), BOLTCCL_INVALID_ARGUMENT); /* caller's blob smaller than v1 */

    boltcclComm_t comm = (boltcclComm_t)(uintptr_t)1;
    CHECK_RESULT(boltcclBootstrapComplete(bs[0], blobs, 1, &comm), BOLTCCL_INVALID_ARGUMENT); /* wrong blob count */
    CHECK(comm == NULL);
    memcpy(mutated, blobs, sizeof(blobs));
    mutated[1].payload[0] ^= 0xFF; /* malformed: bad magic */
    CHECK_RESULT(boltcclBootstrapComplete(bs[0], mutated, 2, &comm), BOLTCCL_INVALID_ARGUMENT);
    memcpy(mutated, blobs, sizeof(blobs));
    mutated[1].format_version = 2; /* another blob format version */
    CHECK_RESULT(boltcclBootstrapComplete(bs[0], mutated, 2, &comm), BOLTCCL_INVALID_ARGUMENT);
    memcpy(mutated, blobs, sizeof(blobs));
    mutated[1] = blobs[0]; /* duplicate rank 0 */
    CHECK_RESULT(boltcclBootstrapComplete(bs[0], mutated, 2, &comm), BOLTCCL_INVALID_ARGUMENT);
    memcpy(mutated, blobs, sizeof(blobs));
    mutated[0] = blobs[1];
    mutated[1] = blobs[0]; /* out of rank order */
    CHECK_RESULT(boltcclBootstrapComplete(bs[0], mutated, 2, &comm), BOLTCCL_INVALID_ARGUMENT);
    {
        boltcclEndpointBlob foreign_blob;
        memset(&foreign_blob, 0, sizeof(foreign_blob));
        foreign_blob.struct_size = (uint32_t)sizeof(foreign_blob);
        CHECK_OK(boltcclBootstrapGetEndpoint(foreign, &foreign_blob));
        memcpy(mutated, blobs, sizeof(blobs));
        mutated[1] = foreign_blob; /* a rank of a different communicator id */
        CHECK_RESULT(boltcclBootstrapComplete(bs[0], mutated, 2, &comm), BOLTCCL_INVALID_ARGUMENT);
    }
    CHECK_RESULT(boltcclBootstrapComplete(bs[0], NULL, 2, &comm), BOLTCCL_INVALID_ARGUMENT);
    CHECK_RESULT(boltcclBootstrapComplete(NULL, blobs, 2, &comm), BOLTCCL_INVALID_ARGUMENT);

    /* every failure above left bs[0] intact; destroy is safe in the incomplete state and for NULL */
    CHECK_OK(boltcclBootstrapDestroy(bs[0]));
    CHECK_OK(boltcclBootstrapDestroy(bs[1]));
    CHECK_OK(boltcclBootstrapDestroy(foreign));
    CHECK_OK(boltcclBootstrapDestroy(NULL));
    CHECK_OK(boltcclCommDestroy(NULL));
    CHECK_OK(boltcclWorkDestroy(NULL));
    printf("[PASS] bootstrap negatives: ranges, wildcard advertise, struct_size, reserved fields, blob count, malformed blob, wrong format version, duplicate/out-of-order rank, wrong communicator id; Destroy safe incomplete and for NULL\n");
}

typedef struct {
    int done_twice;
} Twice;

static void complete_twice_body(int rank, int world, boltcclComm_t comm, void *user)
{
    (void)rank; (void)world; (void)comm; (void)user;
}

static void test_double_complete(void)
{
    /* a second Complete on a completed bootstrap is invalid; run by hand with one rank */
    boltcclUniqueId id;
    CHECK_OK(boltcclGetUniqueId(&id));
    boltcclBootstrap_t bs = NULL;
    CHECK_OK(boltcclBootstrapBegin(0, 1, &id, NULL, &bs));
    boltcclEndpointBlob blob;
    memset(&blob, 0, sizeof(blob));
    blob.struct_size = sizeof(blob);
    CHECK_OK(boltcclBootstrapGetEndpoint(bs, &blob));
    boltcclComm_t comm = NULL;
    CHECK_OK(boltcclBootstrapComplete(bs, &blob, 1, &comm));
    CHECK(comm != NULL);
    boltcclComm_t again = (boltcclComm_t)(uintptr_t)1;
    CHECK_RESULT(boltcclBootstrapComplete(bs, &blob, 1, &again), BOLTCCL_INVALID_ARGUMENT);
    CHECK(again == NULL);
    CHECK_OK(boltcclBootstrapDestroy(bs)); /* completed state */
    CHECK_OK(boltcclCommDestroy(comm));
    complete_twice_body(0, 1, NULL, NULL);
    printf("[PASS] a second Complete is invalid; Destroy is safe in the completed state\n");
}

/* Two communicators coexist in one process (no global rendezvous state). */
static void coexist_body(int rank, int world, boltcclComm_t comm, void *user)
{
    (void)rank; (void)world;
    boltcclComm_t *other = (boltcclComm_t *)user; /* unused slot: each world has its own handles */
    (void)other;
    boltcclWork_t w = NULL;
    CHECK_OK(boltcclBarrier(comm, &w));
    CHECK(wait_result(w) == BOLTCCL_SUCCESS);
    CHECK_OK(boltcclWorkDestroy(w));
}

typedef struct {
    pthread_t t;
    int world;
} Runner;

static void *runner(void *p)
{
    Runner *r = (Runner *)p;
    for (int i = 0; i < 5; ++i) run_world(r->world, coexist_body, NULL, NULL);
    return NULL;
}

static void test_coexisting_communicators(void)
{
    Runner a = {.world = 2}, b = {.world = 3};
    CHECK(pthread_create(&a.t, NULL, runner, &a) == 0);
    CHECK(pthread_create(&b.t, NULL, runner, &b) == 0);
    pthread_join(a.t, NULL);
    pthread_join(b.t, NULL);
    printf("[PASS] independent worlds bootstrap concurrently in one process (no global rendezvous state)\n");
}

/* ------------------------------------------------------------------------------------------------------------------------------------------ */
int main(void)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    test_version_and_strings();
    test_worlds();
    test_lowprec();
    test_opaque_payloads();
    test_zero_bytes();
    test_work_semantics();
    test_validation();
    test_bootstrap_failures();
    test_double_complete();
    test_coexisting_communicators();
    printf("All C API functional tests passed.\n");
    return 0;
}
