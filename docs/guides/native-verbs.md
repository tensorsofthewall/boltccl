# Native Verbs transport: using it, and what to expect when it fails

```{warning}
**Experimental in 0.9.0, one tested hardware pairing.** On a host where the Thunderbolt-RDMA driver has been deliberately installed and activated, BoltCCL prefers native when both ranks can run it, without any per-application setting; everywhere else it uses TCP, silently. `BOLTCCL_TRANSPORT=tcp` always selects TCP. The native path has **open integrity issues** (see [Known issues](#known-issues)). Use it only if you can restart your job, read a kernel log on both machines and, if needed, reboot the Linux host. It is an experimental feature, not a certified or supported product.
```

This guide is the practical companion of the [concept page](../concepts/native-verbs-transport.md). The [validation page](../validation/0.9.0.md) lists exactly what was and was not tested.

## What you need

| Piece | Requirement |
|---|---|
| Linux host | x86-64, Intel Thunderbolt 4 controller, kernel 7.3.x, the out-of-tree `thunderbolt-rdma` driver (version 0.3.0: both kernel modules, the rdma-core provider and `tbrdma_ctl`), rdma-core 66.0 |
| Mac peer | Apple Silicon, macOS 27.2.x with Apple's Thunderbolt RDMA stack (tested: Mac16,10, 27.2.1) |
| Link | one Thunderbolt 4 cable, negotiated 20 Gb/s x1 in the tests; exactly two ranks |
| BoltCCL | either a **`-native` archive** of this release (`boltccl-0.9.0-linux-x86_64-native`, `boltccl-0.9.0-linux-x86_64-cuda13-native`; a macOS `boltccl-0.9.0-macos-arm64-native` archive is attached separately, built on a Mac, see the release notes), which links the system Verbs library (`libibverbs.so.1` on Linux, `/usr/lib/librdma.dylib` on macOS), or a **source build** with `-DBOLTCCL_ENABLE_NATIVE_VERBS=ON` (needs the libibverbs development headers on Linux, `librdma` from the SDK on macOS). The archives without `-native` in the name have no native support and no Verbs dependency |
| Driver | build, install and load instructions are in the driver repository, `docs/INSTALL_EXPERIMENTAL.md` |

The Mac side (enabling Apple's Thunderbolt RDMA, what to check, and the credit owed to Zhaofeng Li's [tb4-rdma-enabler](https://github.com/zhaofengli/tb4-rdma-enabler)) is described in the [macOS RDMA guide](https://boltccl.tensorsofthewall.com/projects/rdma/en/latest/MACOS_RDMA.html) of the Thunderbolt-RDMA project, which also links Apple's TN3205.

Management traffic (bootstrap, control, abort, heartbeats) still uses ordinary IP between the two hosts, independently of the Thunderbolt data path.

## Choosing a configuration

Both ranks must run 0.9.0 (bootstrap version 2) and use the same settings; see [the default profile](default-profile.md) for the exact selection rules and the version 1 to 2 compatibility break.

| Goal | Both ranks | Driver |
|---|---|---|
| TCP | `BOLTCCL_TRANSPORT=tcp` | none needed |
| Default profile (native 16 KiB when both ranks can, else TCP) | nothing set, or `BOLTCCL_TRANSPORT=auto` | `thunderbolt_dma rx_ring=160` |
| Native, regular opt-in (4096-byte slots) | `BOLTCCL_TRANSPORT=native` (or `auto`: native if both ranks can, otherwise TCP) | default ring (32) |
| Native, explicit 16 KiB slots (fail-closed) | `BOLTCCL_TRANSPORT=native` and `BOLTCCL_VERBS_SLOT_BYTES=16384` (the Linux rank also coalesces small framed sends by default; `BOLTCCL_VERBS_COALESCE_FRAMED_MAX=0` turns it off for diagnosis) | `thunderbolt_dma rx_ring=160` |

16 KiB slots are enforced by guards, in both places. The driver accepts only the ring sizes 32 and 160. The library reads the ring size and refuses a multi-frame slot size unless the ring holds the whole window; it never lowers the credits or the slot size, and it **never substitutes TCP** for a configured multi-frame slot, not even in `auto` mode: both ranks fail with an explicit `unsupported:` error that tells you what to change. Slot sizes of 65536 and 131072 are always refused. Different slot sizes on the two ranks are refused too.

### The 16 KiB environment that was measured

The performance numbers on the [validation page](../validation/0.9.0.md) were taken with the following. These are the settings of the evaluation, **not tuning advice**; the CPU list is specific to the 24-thread test host.

```
# both ranks
BOLTCCL_TRANSPORT=native
BOLTCCL_VERBS_SLOT_BYTES=16384
BOLTCCL_ALLREDUCE_PIPELINE_BYTES=2097152
BOLTCCL_ALLREDUCE_RECV_AHEAD=1      # opt-in, only acts on staged (device) receive memory
BOLTCCL_ALLREDUCE_SEND_AHEAD=1      # opt-in, only acts together with the receive-ahead switch
# Linux rank only
BOLTCCL_VERBS_IDLE_POLICY=3         # completion events instead of busy polling
BOLTCCL_VERBS_EVENT_TIMEOUT_US=1000
BOLTCCL_VERBS_LINK_CPUS=0-15        # CPUs of the link's polling thread (test host: 24 threads)
```

`BOLTCCL_VERBS_LINK_REPORT=<prefix>` writes one record per link open and close, including the granted queue capacities and the ring the slots need, which is the quickest way to see what a link actually did.

The receive-ahead and send-ahead switches change the schedule of the pipelined all_reduce for **device** memory only (CUDA on Linux, Metal on the Mac); with host buffers they are accepted and ignored.

## What a failure looks like

| What you see | What it means | What to do |
|---|---|---|
| `unsupported: ... does not offer native transport` / `requires native transport` | the two ranks disagree (one is TCP, an older 0.7.x release, or lacks native) | align both ranks, or use TCP |
| `unsupported: native transport with rank N is not possible: 16384 byte slots need 160 ring descriptors ...; device has 32` | the driver was loaded with the default ring | reload the driver with `rx_ring=160`, or use 4096-byte slots |
| `unsupported: ... slot sizes differ` | the ranks use different `BOLTCCL_VERBS_SLOT_BYTES` | set the same value on both |
| `native link failed: local_failure: receive completion error` (on the Mac rank; the Linux rank then reports that rank 1 aborted the communicator) | the **K01-class failure** (see below) | the communicator is dead on both ranks; end the processes; see Recovery |
| Linux kernel log `stats` line with `rx_len_err`, `rx_overflow`, `tx_torn_msgs` or `tainted` non-zero | a driver-side receive or transmit integrity event (K16a class), or a quarantined path | stop; preserve the logs; see Recovery |

A native link failure is **terminal for the communicator** on both ranks. The library does **not** fall back to TCP while a communicator is active, does not retry, and never reports data as delivered that was not.

## Device names, and vLLM

BoltCCL picks the single Thunderbolt-RDMA (`tbrdma*`) device on the Linux host by itself. On a Mac with more than one Thunderbolt RDMA device (`rdma_en*`) it cannot know which port is cabled: set `BOLTCCL_VERBS_DEVICE` there. Every hardware run of the qualification named the device explicitly on both hosts, so the unset, single-device case has not been exercised on hardware. Because an unset transport prefers native on a host where the driver is activated, **a vLLM adapter built against 0.9.0 must run with `BOLTCCL_TRANSPORT=tcp` on such a host** (native vLLM is not supported). See also the [quickstart](native-quickstart.md).

## Stopping native applications

A native queue pair leaves in an orderly way only when the library's own shutdown runs: the communicator is destroyed (or aborted and then destroyed), the link closes, the queue pair is moved to ERROR and then destroyed, and the memory is released after the device has returned every buffer. Do this on both hosts and let it finish.

* A process that is **killed** (`SIGKILL`, or `SIGTERM` or `SIGINT` without a handler that runs the application's normal shutdown) never runs it. The library installs no signal handlers: it could not handle `SIGKILL` at all, and a handler would take over the application's own. An application that wants an orderly stop on a signal must handle it itself and destroy its communicators; a supervisor should request termination that way, wait, and use `SIGKILL` only as the last resort.
* A queue pair on the Apple side that ends **without** the ERROR transition has been observed to be followed, about four seconds later, by the Mac dropping the Thunderbolt link (one controlled pair of runs and two earlier occurrences; the cause is not established and it is not guaranteed to happen). In that controlled test a laboratory program that made the transition before destroying its queue pair kept the link; the library's own shutdown path has since been exercised on hardware in one short validation session (two lifetimes, explicit native, 16 KiB, host memory, 4096-byte point-to-point): the queue pair made the ERROR transition on both ranks, the closes were orderly, no integrity counter moved and the link survived. That is one session, not a guarantee. If the transition itself fails, the library prints a one-line warning with the error and the pointer to this page, and the close record of the link (`BOLTCCL_VERBS_LINK_REPORT`) carries `qp_err_attempted` and `qp_err_rc` (0 means the last attempt succeeded).
* Wait at least 25 s after the last native process of a host has exited before the Linux side tears the transport down (the close order in the driver's `docs/INSTALL_EXPERIMENTAL.md`).

## Recovery

* **Keep working:** start the next job with `BOLTCCL_TRANSPORT=tcp` (an unset transport prefers native again while the transport is activated). This works and does not depend on the native path, **provided the ranks can reach each other without the Thunderbolt IP interface** (see "TCP while the DMA transport is armed" below).
* **Try native again:** create a new communicator in a new process. Whether this finds a working link is **not guaranteed**. If a second attempt fails the same way, stop, do not loop.
* **A quarantined path.** The Linux driver marks the path *uncertain* when a connection is retired while frames of it are still on the transmit ring or an inbound message is part-way (typically a peer or process that vanished), and from then on refuses every new queue pair (the call fails with `EIO`) until the transport has been torn down with confirmation and armed again. The driver's read-only `isolation` attribute (`/sys/class/infiniband/<device>/isolation`) shows `uncertain` and `tainted`, and its kernel log says "path quarantined". The library names a quarantine in its fallback notice **only** when that attribute reports it; any other `EIO` is reported with its plain text and is not called a quarantine.
* **Detach/attach is not full recovery.** `tbrdma_ctl recover` withdraws and publishes the RDMA device again. It clears a torn-message taint but **does not clear an uncertain-retirement quarantine** (the state is held by the transport, not the device), and it does not prove that the peer's receive state was cleared. The supported recovery procedure is: stop every native application on both hosts; wait 25 s after the last exit; confirm the transport teardown (not only unload); arm the transport again; attach; start the applications again on both hosts; check that `isolation` reads `uncertain=0`. See the driver's `docs/QUARANTINE_RECOVERY.md` and `docs/POST_RETIREMENT_ISOLATION.md`. If the teardown is not confirmed, reboot. **Limit:** this procedure has not been shown to restore traffic after an abrupt loss: in a diagnostic run the teardown was confirmed and the transport was armed and attached again, but the next exchange on the new arm failed, and the cause was not established. A reboot, or a cold power cycle, may be needed before native works again.
* **The Thunderbolt link was lost** (the Linux interface `thunderbolt0` disappeared or stays down, the Mac's side says the port is down). The Mac can terminate the link on its own, and Linux notices only 10 to 25 s later, through a failed property read, with no disconnect event. A warm reboot may not bring the link back (the controller probe can fail with an ICM timeout); in the cases we saw, a **cold power cycle** of the Linux host (shut down, remove power for about 30 s, start) did. Do not retry in a loop, and do not bring the interface up by hand while a teardown is incomplete.

### TCP while the DMA transport is armed

While the Thunderbolt DMA transport is armed, the Linux `thunderbolt0` IP interface is not usable. The fallback to TCP therefore works only for ranks that reach each other over **another route** (for example the management LAN): configure the rank addresses that way if you rely on the fallback. A deployment whose ranks use only the Thunderbolt IP addresses has no route once the transport is armed, and no fallback. The fallback is also slower than the native link where native works; it is printed, never silent (below).

### The fallback notice

When this rank offered native and the selection ends on TCP (the peer offered it too and the bootstrap declined, or the peer does not offer it), the rank prints one line on standard error, with the reason, **whether or not `BOLTCCL_PROFILE_REPORT=1` is set**.

Ordinary TCP-only configurations print nothing: `BOLTCCL_TRANSPORT=tcp`, a build without native support, a Linux host with no Thunderbolt-RDMA device published under the implicit default profile, a host (for example a Mac) that finds no Verbs device of its own under the implicit default profile, a peer that offers nothing while the implicit default profile is in use, and worlds of more than two ranks. An explicit `BOLTCCL_TRANSPORT=auto` is a request for native and always reports a fallback. The notice appears only when native was available or attempted on this rank and could not be selected; it states the reason and what to do. A quarantine is named, as a `WARNING` with the recovery steps, only when the driver's `isolation` attribute confirms it. An explicit `BOLTCCL_TRANSPORT=native` (or an explicit multi-frame slot size) never falls back: it fails with an error instead. Set `BOLTCCL_TRANSPORT=tcp` to select TCP without the notice. A quarantine is reported with its own `WARNING` line (with the recovery above), and only when the driver's isolation attribute says so. The decision is made once, at initial selection: native is not retried for that communicator, and a communicator is never moved to another transport after it has begun communicating. Explicit native (`BOLTCCL_TRANSPORT=native`) and an explicit multi-frame slot size fail with an `unsupported:` error instead and never substitute TCP.

## Known issues

* **K01-class failure (open, not understood).** The macOS peer reports a receive completion error while the Linux driver's counters are balanced and clean. Observed in four campaigns on four builds, most recently as lifetime 21 of the 16 KiB integrity campaign (2026-12-30), where it happened in the first native process after a driver load. Earlier occurrences followed a bulk-transfer process; this one did not, so that is not a requirement. We cannot say where the error originates and we do not claim it is a defect of any single component. In the runs we made, every failure was reported as an error and no run produced wrong output that went undetected (payloads were verified in the integrity lifetimes). That is an observation, not a guarantee.
* **Start-up failure leak (minor).** If native bootstrap fails with an exception after the link was built (for example the peer's control connection is lost during the final record exchange), the link is torn down by its destructor with a single drain pass. When the device has not yet made its flush completions visible, the registered buffers, the protection domain, the completion queue and the device context are deliberately kept until the process exits instead of being released early. Nothing the device can still write to is freed. The next communicator is not affected.
* **K16a (open).** A driver-side receive-accounting failure class (a message completed that the ring bookkeeping does not match) is not resolved. The ring-size guard controls one known cause; it does not close the class.
* **Qualification is partial.** The final 16 KiB configuration passed its 29-lifetime integrity campaign, its framework functional stage and its performance confirmation, but its default-profile validation stage failed at the abrupt-peer-kill case (a K01-class signature); that result is recorded as failed and nothing was relaxed. One short graceful-lifecycle session followed on this release's library and driver. Native interoperability is therefore **experimental**: see the [validation page](../validation/0.9.0.md) for exactly what ran.
* **Performance is workload dependent, and is not a general speed-up.** In the final confirmation, the latency-bound workload (T3L) ran with a median per-session ratio of 0.9342 against TCP over 3 valid sessions of 8 (below 1.00 means native was faster); the throughput-bound workload (T3P) met its non-regression threshold (median 1.0556, worst valid 1.0651) and was **not faster** than TCP. The numbers belong to the exact configuration tested (16 KiB slots, ring 160, 2 MiB chunks, receive-ahead and send-ahead, Linux coalescing 256, one hardware pair); do not generalize them. Streaming and small messages are slower than TCP (concept page, Limitations).
* One hardware pair, two ranks, one queue pair, GPUs only through staging. Multi-frame messages beyond the sizes in the validation page are not covered.

## Reporting a problem

Keep the kernel log of both machines for the window of the failure, the `BOLTCCL_VERBS_LINK_REPORT` files of both ranks and the `stats` line of the driver's last teardown; open an issue with the redacted record. See [getting help](../project/getting-help.md).
