# Native Verbs transport (experimental)

```{warning}
Release 0.9.0: experimental and opt-in, with **open integrity issues** (a receive completion error detected by the macOS peer, observed in four campaigns, and an unresolved driver-side accounting class) and incomplete qualification for 16 KiB slots. Read the [guide](../guides/native-verbs.md) and the [0.9.0 validation page](../validation/0.9.0.md) first. The qualification statements below describe earlier revisions and are historical; they are not a statement about this release.
```

An opt-in data path that uses RDMA Verbs UC SEND/RECV through host memory, instead of TCP, between **two ranks**. TCP stays the default. The code is exercised against a mock Verbs fabric and has passed a bounded qualification on one hardware pairing (see [Hardware qualification](#hardware-qualification)). It remains experimental. It does not use RDMA WRITE or READ, GPU memory registration or application-memory DMA.

## Hardware qualification

Passed with limits on 2026-12-16 at revision `44549cb`: a Linux x86-64 host with an out-of-tree Thunderbolt Verbs driver and an Apple-silicon Mac, one Thunderbolt link, two ranks, one run of each case. Covered: communicator creation and destruction, point-to-point from 1 byte to 8 MiB, all-reduce, all-gather, broadcast and barrier, an idle link, an abort during a transfer, and the death of the Linux process while idle and while sending.

Not covered:

- With two ranks a barrier travels on the TCP control plane only.
- The loss of a peer was detected through its closing control connection; the link's own peer timeout was not exercised.
- Holding outstanding send buffers after a failure, and keeping resources after a failed teardown, were not exercised on hardware.
- The death of the macOS process was not tested.
- No performance or soak work, and no other hardware.

Device buffers passed on 2026-12-16 at revision `5703555` on the same pairing, CUDA on the Linux rank and shared Metal on the Mac: point-to-point, several transfers in flight with a broadcast, all-reduce (Float32 and Int32, reduced on the CUDA rank), all-gather and broadcast up to 128 MiB, and five further create and destroy runs. Not covered with device buffers: a Metal rank that reduces, CUDA on both ranks, two GPUs, reduced-precision all-reduce, an abort or peer loss during a device copy.

## Building and selecting

Build with `-DBOLTCCL_ENABLE_NATIVE_VERBS=ON` (needs the rdma-core development headers and `libibverbs` on Linux, `librdma` from the SDK on macOS). Without it the library has no RDMA dependency. Loading a driver, creating the RDMA device and any other privileged setup happen outside BoltCCL.

| Variable | Default | Meaning |
|---|---|---|
| `BOLTCCL_TRANSPORT` | `tcp` | `tcp`, `native` or `auto` |
| `BOLTCCL_VERBS_DEVICE` | the only device | device name; required if there is more than one |
| `BOLTCCL_VERBS_GID_INDEX` | 0 on Linux, 1 on macOS | GID table index |
| `BOLTCCL_VERBS_HEARTBEAT_MS` | 1000 | heartbeat interval |
| `BOLTCCL_VERBS_PEER_TIMEOUT_MS` | 5000 | silence after which the peer is lost |
| `BOLTCCL_VERBS_PROGRESS_TIMEOUT_MS` | 10000 | outstanding link data without progress |
| `BOLTCCL_VERBS_TIMER_SLACK_NS` | 0 (unchanged) | experimental, not promoted (it cost CPU), Linux only: timer slack of the completion polling thread, 1 to 1000000 |
| `BOLTCCL_VERBS_POLL_COUNTERS` | 0 (off) | measurement only (BCCL-6B): count polls, empty polls, idle waits and posted operation sizes in the link statistics; off, nothing is counted and no clock is read |
| `BOLTCCL_VERBS_COMBINED_FRAMED_RECV` | 1 | receive a framed point-to-point message into host or shared Metal memory as one operation, header and payload window announced together; 0 turns it off. See [Framed receives](#framed-receives). Local setting, no wire change |
| `BOLTCCL_VERBS_SLOT_BYTES` | 4096 | experimental, not promoted (smaller messages got slower): 4096, 16384, 65536 or 131072, the size of the registered slots. Both ranks must set the same value, otherwise the native transport is refused. **Sizes above 4096 are admitted only when the Linux receive ring is known to hold the window** (16 KiB with the default 28 data and 4 control slots needs a 160-descriptor ring, read from the device's `rx_ring_descriptors` attribute; only the driver of the 16 KiB release line publishes it, and is loaded with `rx_ring=160`; a driver that does not publish it, such as the current driver `main`, therefore always gets the refusal for sizes above 4096). A ring that is smaller, or whose size is not published, is refused before anything is posted, with an explicit `unsupported` error on both ranks in every transport mode, Auto included (no change of transport). In Auto mode this holds for **any** refusal while either rank has configured a slot size above 4096 (a ring that is too small or unreadable, slot sizes that differ between the ranks, an endpoint that cannot be opened, a version or heartbeat mismatch): the decision reads the slot sizes in the bootstrap records. Both ranks must run a build with this rule. A configured slot size above 4096 also makes native required in Auto mode: a rank that cannot offer native (a build without native Verbs, or no factory), a peer running plain TCP, or more than two ranks fail with the same explicit error rather than using TCP quietly; 64 KiB and 128 KiB are refused at every supported ring. 4096 is never checked. Above 4096 every message is padded to the slot size, small and control messages included. Locked memory: 48 slots per peer (768 KiB at 16 KiB, 6 MiB at 128 KiB) |
| `BOLTCCL_NATIVE_MULTI` | 0 | experimental, opt-in: several communicators between the same two processes share one native link (one queue pair). See [Several communicators](#several-communicators). 0 or 1 |
| `BOLTCCL_NATIVE_HUB_CHANNELS` | 32 | with the hub: channels of the shared link, even, 4 to 256; two per communicator (16 communicators at 32) |
| `BOLTCCL_NATIVE_HUB_GRACE_MS` | 2000 | with the hub: how long an idle shared link is kept after its last communicator closed, 0 to 60000 |

The variables are read at each `Communicator::create`; in `tcp` mode only `BOLTCCL_TRANSPORT` is read. A bad value fails with `invalid_argument`. Endpoints in the rank directory must be reachable over ordinary IP **independently of the Verbs data path** (a LAN, for example): bootstrap, control, abort and heartbeats use them, and arming a device may take down IP on the same cable.

| Rank A / rank B | Result |
|---|---|
| `tcp` / `tcp` or `auto` | TCP |
| `auto` / `auto` | native if both can set it up, otherwise TCP with a line on standard error |
| `native` / `native` or `auto` | native, or both fail with `unsupported:` |
| `native` / `tcp` | both fail at creation with `unsupported:` |
| `auto` / a 0.7.x release | TCP |
| `native` / a 0.7.x release | the `native` rank fails at creation with `unsupported:`; the older rank only sees its connection close, at creation or at its first operation |

A rank in `native` mode also adds a "native required" entry (value 128) to the advertised transports, so that a peer which does not offer native fails at creation too; the entry is removed before capabilities are shown to the application. A 0.7.x peer reads the `Rdma` entry in the capability record and ignores it (checked against its decoder source; no cross-version run). In `tcp` mode the capability record and the lifetime of the listeners are unchanged.

`native` with more than two ranks fails with `unsupported:`; `auto` uses TCP.

## Bootstrap

The TCP handshake and wire protocol version 4 are unchanged. A rank that offers native transport adds `Rdma` to its `PeerCapabilities`. Only if both offer it, the higher rank opens a separate connection to the lower rank's data endpoint with the `native-bootstrap` role. It carries fixed 192-byte, big-endian records (magic `TBNB`, version 1):

| Offset | Field |
|---|---|
| 0 | eighteen 32-bit words: magic, version, type, mode, ok, rank, world size, link protocol version, channels, slot bytes, data receive slots, control receive slots, QP number, LID, PSN, heartbeat ms, peer timeout ms, reserved (0) |
| 72 | communicator id (16 bytes) |
| 88 | GID (16 bytes) |
| 104 | refusal reason (88 bytes) |

1. **OFFER** (each side sends one, then reads one): the device is open and the QP is in INIT, or `ok` is 0 with a reason. Both sides apply the same symmetric checks: version, `ok`, link parameters in both directions, at least two channels, and each heartbeat interval at most half of the other side's peer timeout.
2. Each side connects its QP and posts every receive slot. The receive-slot counts in the OFFER are the initial credits.
3. **READY** (each side sends one, then reads one): commitment. If either is not ok, both release their resources.

A refusal (a readable record saying no, including another version) falls back to TCP only when both ranks are `auto`. A broken exchange (I/O error, timeout, short or malformed record, wrong stage, rank or communicator) fails `create` with `transport_error:` in every mode, because the two sides can no longer be sure they agree. After READY there is no fallback, replay or reconnection.

## What runs where

One link per peer: one QP, 4096-byte slots (`BOLTCCL_VERBS_SLOT_BYTES`), four logical byte-stream channels, of which channel 0 carries point-to-point data and channel 1 carries collective descriptors and data. They keep independent ordering. Control frames stay on TCP. The TCP data connections are still opened during bootstrap and then left unused. A thread per link polls the completion queue (with a short sleep when idle).

A `send` completes when its bytes have been copied into registered slots and their sends have completed locally, which requires the peer to have granted credit. A large send therefore does not complete before the peer posts the matching receive, whereas TCP may buffer it. `max_in_flight` is 1 per channel at the `Transport` interface; up to 15 data messages are still outstanding on the wire within one operation.

## Memory and teardown

- Send and receive pools are bounded, registered host memory owned by the link. Application buffers are copied, never registered.
- CUDA and Metal buffers work through the same [memory providers](memory-providers.md) as over TCP: CUDA is staged through host memory, a shared Metal buffer is copied directly from its `contents`. A device copy completing and a send completing are separate events. See [Hardware qualification](#hardware-qualification) for what has run on hardware.
- A send slot is reused only after its own successful completion, matched by work-request id. A peer acknowledgement never releases it. Unknown, duplicate or mismatched completions fail the link.
- A receive slot is reposted only after its bytes are consumed, and the credit is advertised only after the repost.
- On failure the QP is moved to the error state and completions are drained. **Nothing is deregistered or freed because a timer expired.** If a work request never completes, the pools and registrations are deliberately kept.
- Final release relies on the provider: destroy the QP first; if that fails, or any region is still registered, the MR, PD, CQ and device context are kept until process exit, when the kernel reclaims them. This assumes a driver that stops DMA before it releases those objects.

## Framed receives

By default a rank announces room for a message's header and payload together (`BOLTCCL_VERBS_COMBINED_FRAMED_RECV=1`). This applies to point-to-point receives into memory the CPU addresses directly (host and shared Metal). Staged CUDA receives and collectives are unchanged.

- **The header check runs on the link's internal thread, with the link's lock held.** Until it returns, nothing else on the link progresses: all four channels and the heartbeats wait. A check must be short and must not call into the transport. The library's own check compares a 16-byte header.
- **A rejected header fails the whole link, on all four channels**, not only the channel that carried it: room that was announced cannot be taken back. Payload bytes of the rejected message may cross the link, but they are never written to the destination. Through a communicator the receiver reports the same error as with the setting off and both ranks fail; the other rank may see the abort text in either of its two forms (over the link or over the control connection), and which arrives first differs in frequency between the settings.

With `0`, room for the payload is announced only after the header has arrived and passed its check.

## Timers and failure

| Timer | Default | Question it answers |
|---|---|---|
| heartbeat interval | 1 s | how often an idle link and the control connection say something |
| peer timeout | 5 s | has the peer been silent, on the link or on the control connection? |
| progress timeout | 10 s | is our data outstanding with no acknowledgement or completion, although the peer talks? |
| send completion | 5 s (fixed) | did the local device lose a completion? |
| shutdown | 2 s (fixed) | how long a closing side waits for the other |

A native link failure is terminal for the communicator: `failed()` becomes true, queued work fails, and the other rank is told over the control connection. It also applies while no operation is in progress. To use the transport again, repair the device externally and create a new communicator.

Streaming and round trips were measured later on the same pairing (see [Limitations](#limitations)), with the framed receive switched on through the environment, before it became the default.

## Several communicators

By default every communicator opens its own queue pair, so a second communicator between the same two processes finds the device's single queue pair taken (`auto` then uses TCP, `native` fails). With `BOLTCCL_NATIVE_MULTI=1` on **both** processes, the communicators between them share one native link: one queue pair, one registration of the two slot pools, one polling thread per peer process. Each communicator holds a lease of two channels (point-to-point data and collectives) of that link; up to 16 at the default pool size. Experimental; off by default.

- Compatibility: the BoltCCL wire protocol stays at 4. A process with the hub on advertises one more capability entry (value 129, removed before capabilities are shown to the application) and, only when both peers advertise it, exchanges a few fixed-size records on the native-bootstrap connection before the usual native offer. If only one side has it on, both use the single-communicator path exactly as before. A peer built from 0.7.x sources decodes the entry as an unknown transport (read in the source of `8268613`: the decoder casts the raw byte and the name function answers `unknown`); a mixed pairing with such a peer was not run.
- A communicator that is aborted or destroyed ends its own lease only: the other communicators on the link keep running, and the channel pair is reused after both ends released it. Anything that breaks the link itself (peer silent, a protocol violation, a send slot the device may still own, a cancelled mid-transfer operation) fails every communicator on it with the same cause. Hub links always use the plain framed receive, so a rejected frame header is the failing communicator's own abort (the combined framed receive would fail the link).
- A link that failed with a slot the device may still own cannot be closed safely: no new native link is opened to that peer for the rest of the process (`native` fails with a reason, `auto` uses TCP). Otherwise a failed link is replaced once its communicators are gone.
- One process per device is still assumed: the hub shares one queue pair between the communicators of **one** process pair. Two processes on the same device still compete for it.
- Fairness: the channels of a link are served round robin, one channel per pass; there is no per-communicator bandwidth limit. Streaming throughput on hardware is not measured.

## Limitations

Two ranks; one link and one device per process is the only layout considered; no IPv6; no CUDA or Metal direct access.

**Streaming is much slower than TCP.** On the one qualified pairing, measured against TCP over the same cable, native streamed 16 to 38 times slower at 4 KiB and 1.8 to 4.6 times slower one way at 1 MiB and above, and used more CPU per byte at 4 KiB. Two-rank collectives (all-reduce, all-gather, broadcast at 1 and 32 MiB, CUDA and Metal) were 1.25 to 2.5 times slower. Its host round trip with the framed receive default was close to TCP's: median somewhat lower, 99th percentile about equal or higher. Do not expect native to be faster than TCP; compare them for your workload. These are measurements of one machine pair, one link and a few runs.
