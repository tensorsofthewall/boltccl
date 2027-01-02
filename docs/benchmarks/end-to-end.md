# End-to-end Communicator measurements

`communicator_probe` measures the production `Communicator` between two processes or two hosts: host memory, CUDA (`communicator_probe_cuda`) and shared Metal buffers, over TCP or the native Verbs transport. It is a measurement tool, not a test of performance: it applies no thresholds.

```bash
communicator_probe --rank R --peers A0:P0,A1:P1 --ops OPS --sizes BYTES [--mem host|cuda|metal] \
  [--iters N] [--budget-mib N] [--expect-transport tcp|native] [--samples PATH] [--timeout-s N]
```

Rank 0 listens on `P0` and `P0+1000`. The transport is chosen by `BOLTCCL_TRANSPORT`; `--expect-transport` makes the run fail if another one was selected. Each rank prints one JSON object per line.

## Timing boundaries

Outside the timed calls: `Communicator::create` (reported once as `init`), allocation of host, device and Metal buffers, payload generation and device upload, warmup, and verification (before and after every point, on a download of the destination). Every point starts from a barrier.

A timed operation ends when its `Work` is terminal. For CUDA destinations that includes the copy into device memory ([contract](../concepts/memory-providers.md)). For `--mem metal` it is the CPU-visible contents of a shared `MTLBuffer`; no GPU command is part of the timed path.

The `all_reduce` buffer is not restored between timed calls, so values grow and may become infinite; the verification rounds restore it and check the result.

## Operations and derived figures

GB is 1e9 bytes of payload that completed, not bytes posted to a link.

| `--ops` | What is timed | Figure |
|---|---|---|
| `p2p` | rank 0: send, wait, receive the echo, wait | round trip: median and p99 |
| `stream01`, `stream10` | a window of sends and a one-byte acknowledgement | unidirectional: `window*bytes / (acknowledged time - half the calibrated 64-byte round trip)`, on the sending rank (`extra2_us`) |
| `streambi` | each rank posts a window of receives and sends and waits for all | aggregate of both directions: `2*window*bytes / total`; per direction is half |
| `allreduce`, `allgather`, `bcastpp` | one operation (`bcastpp`: a broadcast from each rank) | operation time; effective rate `traffic_bytes_per_op / total` |

`broadcast0` and `broadcast1` measure the root's local completion and are not latencies.

With `--budget-mib`, a point moves about that many MiB each way (at least 5 batches or 10 iterations); points of 4 KiB and below keep their sample count. Samples within one run are repetitions within one process lifetime, not independent measurements.

## Also reported

`cpu_s_per_gib` and `cpu_cores` are process CPU time over the timed loop, including the transport's polling thread. `maxrss_kb` is in KiB on Linux and bytes on macOS. With the native adapter, `link` holds the change in credit stalls, messages and data bytes over the timed loop, and the high-water marks of posted and in-flight work requests since the process started. With CUDA, `pinned_peak` and `device_scratch` are peaks since the process started.

For copy and stage timelines set `BOLTCCL_ASYNC_TIMING=1` or `BOLTCCL_ALLREDUCE_TIMING=1`. These print per chunk and disturb timing: use them in separate profiling runs only.
