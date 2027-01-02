# The default transport profile (native-preferred Auto)

Status: **experimental in 0.9.0.** The profile is the *native-preferred* behaviour for a host where Thunderbolt-RDMA has been deliberately installed and activated (see the driver's install guide). A host without it is unaffected: TCP, silently. The native transport is not fully qualified; the limits are listed in `docs/validation/0.9.0.md`.

## What it is

With `BOLTCCL_TRANSPORT` **unset or empty**, or set to **`auto`**, and **no `BOLTCCL_VERBS_SLOT_BYTES`**, a communicator uses the *default profile*:
Auto mode with 16384-byte slots taken from the default, completion-event idle policy on Linux (timed on other systems and with the native hub),
and the all_reduce settings of the qualified configuration (2 MiB pipeline chunk, receive-ahead and send-ahead) for native sessions chosen this way only.
It selects native only when **both ranks** offer it and both meet its requirements (an RDMA device, a receive ring that holds the window, matching slot size and heartbeat limits).
Otherwise both ranks stay on TCP, decided at initial selection and never changed afterwards, with no error. **TCP needs a route:** while the Thunderbolt DMA transport is armed, the Thunderbolt IP interface carries no traffic, so the rank addresses you give must be reachable over another network (for example the management LAN); the control connection and any TCP fallback use them. When they are not reachable and a Thunderbolt-RDMA device is published on the host, the error says so.

| Setting | Result |
|---|---|
| `BOLTCCL_TRANSPORT` unset/empty | default profile; on Linux only if a **Thunderbolt-RDMA device** (`tbrdma*`) is published in `/sys/class/infiniband` (an unrelated InfiniBand/RoCE adapter does not count, and no RDMA stack call is made otherwise). A host with no such device, or a peer that does not offer native, stays on TCP **silently**; any other reason for not using native (a quarantined path, a ring too small, an admission refusal, a failed setup) prints a one-line notice on stderr with the cause and the remedy |
| `BOLTCCL_TRANSPORT=auto`, no slot size | the same profile, not gated by the sysfs check; a fallback to TCP is reported on stderr |
| `BOLTCCL_TRANSPORT=auto` with `BOLTCCL_VERBS_SLOT_BYTES` | the explicit semantics: legacy Auto at that slot size (a size above 4096 never falls back to TCP) |
| `BOLTCCL_TRANSPORT=native` | explicit native: fail-closed, never TCP |
| `BOLTCCL_TRANSPORT=tcp` | explicit TCP override; a peer in the default profile quietly agrees |
| more than two ranks | TCP |

**Small framed messages (K01 mitigation).** On Linux the profile also joins a framed send (a 16-byte header and its payload) of at most 256 bytes in total into **one** link message, so that a header-only message can never be
followed by a separate payload message. The wire format and the bootstrap are unchanged, so no peer needs this build: a receiver that has the combined framed receive on takes the joined message in one slot, and one that has it off
cuts it at the header. The Apple rank does not coalesce (limit 0). The default applies on Linux at 16384-byte slots without the hub (`BOLTCCL_NATIVE_MULTI` unset or 0): to the profile (implicit and explicit `auto`) **and to explicit
`BOLTCCL_TRANSPORT=native` with `BOLTCCL_VERBS_SLOT_BYTES=16384`** (explicit native stays fail-closed). It is not defaulted on the Apple rank, at 4096-byte or other slot sizes, or with the hub (hub lifetimes are uncoalesced and are not
equivalent to the coalesced configuration). `BOLTCCL_VERBS_COALESCE_FRAMED_MAX` (0 to 256; 0 switches it off for diagnosis) overrides the default on either rank; the link report
records the configured value (`coalesce_framed_max`). Coalescing acts on the framed path (point-to-point and small framed messages); staged and collective transfers that bypass it are unchanged. It is a mitigation under evaluation and does not by itself
prove that the K01 failure class (a Mac-detected receive error early in a connection) is gone.

Rules that do not change: an explicit slot size or explicit native never falls back to TCP (both ranks raise the error); after a failure *after* communication has begun
the transport is never switched silently; interrupt affinities and CPU pinning are not changed by the library.

`BOLTCCL_PROFILE_REPORT=1` prints the effective configuration line and the reason for any fallback.

## Receive ring (driver)

16 KiB slots need the Linux driver's receive ring at 160 descriptors; the driver default is 32 and a 16 KiB rank on a 32-descriptor ring falls back to TCP (default profile) or fails (explicit).
Install path: a modprobe.d file `options thunderbolt_dma rx_ring=160`. `insmod` does not read modprobe.d; pass `rx_ring=160` on its command line. The driver accepts only 32 and 160.

## Compatibility: bootstrap protocol 1 to 2 (a break, by design)

The native bootstrap version is now 2 (the reserved word at offset 68 carries a flag word; bit 0 marks a slot size taken from the default). Version 1 and version 2 builds cannot negotiate native with each other:

* a version-1 peer and a version-2 rank both see a version difference and reach the mirror-image decision;
* a rank in the default profile, or in legacy Auto at 4096, **declines to TCP** (both ranks end on TCP, no error);
* a rank with an explicit multi-frame slot size, or explicit native, **raises the explicit error** and does not fall back;
* no pairing leaves one rank on native and the other on TCP, and none opens a native endpoint.

Consequence: native at 4096-byte slots between a version-1 build and a version-2 build is no longer possible; run both ranks on this build. Tested in `native_transport_test` (matrix of six cases against a version-1 peer).

## Operating conditions of the qualified profile (laboratory)

The qualification ran on a two-host Thunderbolt pair with the Linux interrupt vectors pinned to dedicated cores and the link thread placed on cores 0-15. The library does not do this.
An ordinary installation gets the same transport and settings without the pinning; the default-validation stage compares both.

## If a native session fails

Restart the process (a new communicator re-runs the selection). A fallback to TCP is **printed** by each rank on standard error with its reason, without `BOLTCCL_PROFILE_REPORT=1`; `BOLTCCL_TRANSPORT=tcp` selects TCP without the notice. A quarantined Linux driver path gets its own warning, only when the driver's `isolation` attribute reports it. `tbrdma_ctl recover` (detach and attach) does **not** clear an uncertain-retirement quarantine; the supported recovery, the shutdown requirements, the possible need for a cold power cycle after a link loss and the route the TCP fallback needs while the DMA transport is armed are in the [native Verbs guide](native-verbs.md#recovery).
The library never retries on TCP after a native failure in the same communicator.
