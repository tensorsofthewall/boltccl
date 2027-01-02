# Changelog

All notable user-facing changes are recorded here. The format follows Keep a Changelog, and the project follows Semantic Versioning once it has releases. 0.6.0 is the first release; it is experimental.

## 0.9.0

**Breaking: the TBCCL names are gone; the public API, libraries, CMake package, environment variables and adapters are renamed to BoltCCL, with no aliases.** The release also carries everything prepared for 0.8.0, which was never released (its tag exists in the repository but has no release and no artifacts).

| Was | Is |
|---|---|
| `tbccl::` (C++), `include/tbccl/` | `boltccl::`, `include/boltccl/` |
| `tbcclCommInitRank` and every other `tbccl*` C function, `tbcclResult_t`, `TBCCL_*` constants and macros | `boltccl*`, `boltcclResult_t`, `BOLTCCL_*` |
| `libtbccl`, `libtbccl_c`, `tbccl-info` | `libboltccl`, `libboltccl_c`, `boltccl-info` |
| CMake package `TBCCL`, targets `TBCCL::tbccl`, `TBCCL::tbccl_c` | package `BoltCCL`, targets `BoltCCL::boltccl`, `BoltCCL::boltccl_c` |
| pkg-config `tbccl` | `boltccl` |
| `TBCCL_*` environment variables and build options | `BOLTCCL_*` |
| release archives `tbccl-<version>-*.tar.gz` | `boltccl-<version>-*.tar.gz` |

- **C ABI 2.** The exported symbols were renamed, so the C ABI version is 2 (`BOLTCCL_C_ABI_VERSION`, `boltcclGetAbiVersion`). The **wire protocol is unchanged (4)**, as are the endpoint blob format (1) and the native bootstrap version (2): a 0.9.0 rank interoperates on the wire with the 0.8.0 preparation; the C ABI and the names are what break.
- **Old settings are refused, not translated and not ignored.** A process whose environment still sets `TBCCL_TRANSPORT=tcp` or any other `TBCCL_*` variable (and the adapters' `TORCH_`, `VLLM_` and `EXO_` forms) fails when it creates a communicator, with a message naming the `BOLTCCL_*` replacement; the adapters fail at import. Silently ignoring `TBCCL_TRANSPORT=tcp` would have let a host with an activated Thunderbolt-RDMA device select native RDMA. There are no aliases: set `BOLTCCL_TRANSPORT=tcp` (or unset the old variable).
- Rebuild against the new headers and link `libboltccl`; see [the migration table](https://boltccl.tensorsofthewall.com/en/latest/project/formerly-tbccl.html).

**Native interoperability is experimental in this release. TCP is what every host without an activated Thunderbolt-RDMA device uses, silently.** See `docs/validation/0.8.0.md` for exactly what was and was not validated (one failed stage is recorded as failed).

First release with the native Thunderbolt Verbs transport as the **preferred transport of the default profile** for two ranks. With `BOLTCCL_TRANSPORT` unset (or `auto` without a slot size) both ranks select native 16 KiB slots when both can run it (RDMA device, a receive ring of 160 descriptors, matching versions) and otherwise stay on TCP, decided once at initial selection. `BOLTCCL_TRANSPORT=tcp` always selects TCP. Explicit native and an explicit multi-frame slot size are fail-closed and never substitute TCP; no transport is switched after a communicator has begun communicating. C ABI 1, wire protocol 4 and endpoint blob format 1 are unchanged.

**Compatibility break (native bootstrap version 1 to 2).** The native bootstrap version is now 2. A 0.8.0 rank cannot negotiate native with a build that has bootstrap version 1 (0.7.x and every earlier development or experimental build): in the default profile or legacy Auto at 4096 both ranks end on TCP without an error; with explicit native or an explicit multi-frame slot size both ranks raise `unsupported:`. No pairing leaves one rank native and the other TCP. Native at 4096-byte slots between a version-1 and a version-2 build is no longer possible; run both ranks on 0.8.0. TCP interoperates across 0.7.x and 0.8.0. See [default profile](https://github.com/tensorsofthewall/boltccl/blob/main/docs/guides/default-profile.md).

**Read the limitations before relying on native.** Open integrity issues on the one tested hardware pairing: a receive completion error detected by the macOS peer (K01 class; a Linux-side mitigation that joins small framed sends is included and is evidence-limited, not proven), an unresolved driver-side receive-accounting failure class (K16a), and a native performance qualification of the 4096-byte configuration that did not pass (M1). See [native Verbs guide](https://github.com/tensorsofthewall/boltccl/blob/main/docs/guides/native-verbs.md) and the [validation page](https://github.com/tensorsofthewall/boltccl/blob/main/docs/validation/0.8.0.md).

### Release preparation

- **Native-preferred selection is gated on a Thunderbolt-RDMA device.** With `BOLTCCL_TRANSPORT` unset, the default profile is offered only when a `tbrdma*` device is published in `/sys/class/infiniband`; an unrelated InfiniBand or RoCE adapter no longer triggers it. With several Verbs devices and no `BOLTCCL_VERBS_DEVICE`, the single `tbrdma*` device is used.
- **Actionable error when the TCP route is missing.** While the DMA transport is armed, `thunderbolt0` carries no TCP; if the rank addresses cannot be reached and a Thunderbolt-RDMA device is published on the host, the error now says that the addresses must be reachable over another network (for example the management LAN).
- **Two archive variants on Linux** (macOS native archives are not built by the CI workflow and need a build on a Mac with the Apple RDMA SDK): the TCP-only archive (no Verbs dependency, unchanged) and a `-native` archive built with `BOLTCCL_ENABLE_NATIVE_VERBS=ON`, which needs the system Verbs library (`libibverbs.so.1` on Linux) on the machine that runs or links it. The packaging script gained `--native` and verifies the native symbols, the pkg-config dependency, consumers and the absence of build paths.
- The external C and C++ consumer checks were brought in line with a rejected collective aborting the communicator at every group size (a stale expectation; no library change).

### Lifecycle candidate

- A native queue pair that is connected is moved to ERROR before it is destroyed on every path, including a link constructor failure after the queue pair was connected; the transition is not repeated after it succeeded, its result is checked, a refusal prints one warning, and the link's `close` record carries `qp_err_attempted` and `qp_err_rc`.
- A fallback to TCP at initial selection is printed, with the reason and the action, by a rank on which native was available or attempted (no `BOLTCCL_PROFILE_REPORT` needed), whether the bootstrap declined or the peer does not offer native; ordinary TCP-only configurations stay silent, including, under the implicit default profile, a host that finds no Verbs device of its own and a peer that offers nothing (an explicit `BOLTCCL_TRANSPORT=auto` always reports). A Linux driver quarantine is named only when the driver's `isolation` attribute reports it. Explicit native stays fail-closed; no transport switch after communication began.
- Documentation: the quarantine, detach/attach versus full recovery, a possible cold power cycle after a link loss, the route the TCP fallback needs while the DMA transport is armed, and the shutdown requirements. Known issue, not changed here: if native bootstrap fails after the link was built and before the session's own teardown (an exception during the final record exchange), the link's destructor makes a single drain pass; if the device's flush completions are not yet visible, the registered pools, the protection domain, the completion queue and the device context are kept until the process exits. Memory ownership stays safe; the cost is a small leak in an already failing start-up.

### Added

- The default profile (native-preferred Auto at 16 KiB slots, bootstrap version 2) and the Linux-side framed-send coalescing (limit 256 at 16 KiB, off with `BOLTCCL_VERBS_COALESCE_FRAMED_MAX=0`). 16 KiB native slots (`BOLTCCL_VERBS_SLOT_BYTES=16384`) with the Linux receive ring of 160 descriptors (driver parameter `rx_ring=160`). A multi-frame slot size is **never** answered by a quiet change of transport: the connection is admitted only when the ring is known to hold the window and both ranks agree on the slot size; otherwise both ranks fail with an explicit `unsupported:` error that names the remedy, in `auto` mode as well. 65536 and 131072 are always refused.
- Opt-in all_reduce schedules for staged (device) receive memory: `BOLTCCL_ALLREDUCE_RECV_AHEAD=1` (R1, the single-request receive with per-chunk commit) and `BOLTCCL_ALLREDUCE_SEND_AHEAD=1`. Off by default; no effect on host buffers.
- The native link's `open` report (`BOLTCCL_VERBS_LINK_REPORT`) records the granted queue-pair capacities and the ring the slots need.
- Experimental, opt-in native Verbs transport for two ranks (`BOLTCCL_TRANSPORT=native|auto`, build option `BOLTCCL_ENABLE_NATIVE_VERBS`). TCP remains the default; the wire protocol (version 4) and the C ABI (version 1 in 0.8.0 preparation; 2 in this release) are unchanged. Qualified with limits on one Linux and macOS pairing over Thunderbolt. Streaming throughput is well below TCP there.
- Native transport: a framed point-to-point receive into host or shared Metal memory announces header and payload together, on by default (`BOLTCCL_VERBS_COMBINED_FRAMED_RECV=0` turns it off). The header check runs on the link's internal thread and a rejected header fails the whole link.
- Experimental, opt-in native hub: with `BOLTCCL_NATIVE_MULTI=1` on both processes, several communicators between the same two processes share one native link (one queue pair), each holding a lease of two channels; an aborted or destroyed communicator ends only its lease. Off by default; the wire protocol stays at 4 (see `docs/concepts/native-verbs-transport.md`).

### Changed

- **A collective that one rank rejects now aborts the communicator on every rank**, for any group of two or more (`all_reduce`, `broadcast`, `all_gather`, `barrier`; C++ and C ABI). Before, only the call failed, or with three or more ranks some problems failed every rank with `unsupported:`, and the communicator stayed usable; see the fix below. Applications and adapters that caught such an error and went on using the communicator must create a new one, and an adapter that refuses a collective without calling BoltCCL must call `abort()`. Point-to-point calls are unaffected. Terminal failure is guaranteed on every rank; delivery of the reason is best effort.
- Two ranks where one has `BOLTCCL_TRANSPORT=native` and the other does not offer native now both fail at communicator creation with `unsupported:`. Before, the other rank was created and failed later. The capability record carries one new transport value (128) that older releases ignore.
- Capability answers for device memory are now accurate: a rank advertises `Cuda` when a CUDA provider is registered before creation and `MetalShared` on macOS, so `boltcclCommGetCapabilities` and `boltcclCommSupportsAllReduce` report them. Both returned "no" before. Older releases advertise host memory only.
- A staged (CUDA) transfer larger than 32 MiB is now chunked at that size, over TCP as well, so staging memory no longer grows with the payload. The bytes on the wire are unchanged.

### Removed and moved

- **Installed headers.** `boltccl/world.hpp`, `boltccl/tcp_world.hpp`, `boltccl/collectives.hpp` and `boltccl/tcp.hpp` (the legacy synchronous two-rank `World` API, the collectives built on it and the TCP transport interface) are no longer installed. They were used only by the project's own benchmarks, tools and tests, they were documented as not part of the supported API, and no installed header includes them. The supported headers (`communicator.hpp`, `work.hpp`, `buffer.hpp`, `rank_directory.hpp`, `error.hpp`, `types.hpp`, `cuda_support.hpp`, `boltccl.h`) and the headers they include (`async_transfer.hpp`, `hetero_allreduce.hpp`, `peer_capabilities.hpp`, `reduction.hpp`, `transport.hpp`) are unchanged, as are the CMake package, its targets, the pkg-config file and the exported C symbols. A program that included one of the four removed headers must move to `Communicator`.
- The superseded experimental Verbs protocol prototype (`experimental/verbs_proto`, not linked into the library and not installed) and its `BOLTCCL_BUILD_EXPERIMENTAL_VERBS_PROTO` option were removed; the mock-fabric tests of the shipped VerbsLink (`BOLTCCL_BUILD_VERBS_LINK`) remain.
- Repository layout (no effect on installed files): the Verbs test build definitions moved from `src/transport/verbs/CMakeLists.txt` to `tests/verbs/CMakeLists.txt` (the test programs, including `native_qualify`, are built under `<build>/tests/verbs/`), the CUDA memory provider sources from `benchmarks/tensor` to `src/cuda`, and the test targets to `tests/CMakeLists.txt`. Three unused analysis scripts were deleted.

### Fixed

- A collective rejected on one rank left the others waiting, and the rejecting rank's next collective was matched with it: they received another call's data with no error.
- `failed()` could still be false for a moment after a call returned from aborting the communicator, when another thread (such as the peer's incoming abort) was aborting it at the same time.
- `all_reduce` on shared Metal memory accepts `Float16`, `BFloat16`, `Int8` and `UInt8`, using the host reductions.
- A `Cuda` buffer that is page-locked host memory (or a CUDA array) is rejected instead of being treated as device memory. Managed memory is still accepted.
- The CUDA provider uses the device of the buffer on every BoltCCL thread, and rejects a buffer that is not CUDA memory or whose `device_ordinal` disagrees.
- The CUDA `all_reduce` reduction now depends explicitly on the caller's producer stream.

## 0.7.1

Security-maintenance patch release. There is no change to the library (`src/`, `include/`), the C ABI (version 1), the wire protocol (version 4) or the endpoint blob format (version 1), and no change to any transport or collective algorithm. Ranks of 0.7.0 and 0.7.1 interoperate. It is experimental.

This is **not** a fix for a vulnerability in TBCCL or in 0.7.0. In October 2026 the emSign root affected by the eMudhra intermediate-key compromise was removed from the CA bundles of Python tooling (certifi 2026.10.19, pip 26.2.2, uv 0.13.4). TBCCL's data path is plain TCP and none of the 0.7.0 archives contains a CA bundle or TLS code (all of them were searched). What this release changes is the environment the artifacts are built in: the release archives are rebuilt in a patched manylinux image, with the pip and uv versions above, and with the revoked root blocked in the build container's system bundle. The 0.7.0 artifacts stay as published and are not unsafe to use.

### Installation

- The same three native archives as 0.7.0, named `tbccl-0.7.1-...`, each with an SPDX SBOM, `SHA256SUMS` and a build-provenance attestation, built by CI.

### Security

- The documentation build pins certifi 2026.10.19. The release and documentation jobs install pip 26.2.2 from its hash-pinned wheel before their first pip use, and uv 0.13.5; the clean-install workflow no longer installs uv 0.9.18.
- The manylinux_2_28 build image moves to a digest with pip 26.2.2, certifi 2026.10.19 and uv 0.13.4 (the compilers are unchanged), and the container build blocks emSign ECC Root CA - G3 in its system bundle before it downloads anything. TLS verification is not weakened anywhere.
- `tools/check_trust_dependencies.py` rejects an affected certifi, uv or container pin, pip used without the bootstrap and any TLS-verification bypass in an active file.
- If you install adapters or run the benchmark suite, use pip 26.2.2 or later, uv 0.13.4 or later and certifi 2026.10.19 or later in those environments; upgrading the `certifi` package does not patch an older pip. See `SECURITY.md`.

## 0.7.0

The first minor release after 0.6, promoted from release candidate 0.7.0rc1 with no change to the library: the differences are the version string, the documentation and the validation records. It is experimental. The C ABI (version 1), the wire protocol (version 4) and the endpoint blob format (version 1) are unchanged, and ranks of 0.6.x and 0.7.0 interoperate. Every new tuning setting is opt-in; the only default behaviour that changed is the two-rank `all_gather` schedule described below.

### Installation

- Native archives built by CI and attached to the GitHub release: `tbccl-0.7.0-linux-x86_64.tar.gz`, `tbccl-0.7.0-linux-x86_64-cuda13.tar.gz`, `tbccl-0.7.0-macos-arm64.tar.gz`, each with an SPDX SBOM, `SHA256SUMS` and a build-provenance attestation.
- The adapters (torch-tbccl, vllm-tbccl, exo-tbccl) link TBCCL statically. They pick up the changes below only when the adapter wheel is built against 0.7.0; the 0.6.x adapter wheels keep their own TBCCL.

### Changed

- **Two-rank `all_gather` runs both directions at once** (default; no setting). With two ranks the send and the receive were sequential; they now use the collective worker's two existing duplex lanes together. Measured on a direct Thunderbolt 4 link between a Linux/NVIDIA host and an Apple-silicon Mac, completed latency fell by roughly 37% to 65% for host memory and 20% to 75% for CUDA/Metal memory from 64 B to 16 MiB per rank. No thread, connection or frame is added. A rank on the previous schedule interoperates with a rank on this one. With both ranks on one host and payloads of 4 MiB and above it was 14% to 24% slower in a pinned measurement (see Known limitations).

### Added

- **Opt-in pipelined two-rank `all_reduce`**: `TBCCL_ALLREDUCE_PIPELINE_BYTES=<n>` (unset or `0` keeps the existing schedule) splits the reduction into chunks so the two directions of the link are busy together. `131072` on both ranks is recommended for two-host Thunderbolt 4 jobs with payloads of 256 KiB and up; smaller payloads are unaffected. Measured completed latency fell by about 19% to 66% at 256 KiB to 16 MiB for host and CUDA/Metal memory. The setting is not negotiated: ranks may differ, but a pipelined non-root rank opposite a sequential root is correct and can be slower, so set it on both ranks. See the AllReduce pipeline page for when not to enable it.
- **Opt-in chunking of staged transfers**: `TBCCL_STAGED_CHUNK_BYTES=<n>` (at least 4096; unset or `0` keeps one chunk per transfer) overlaps device copies and network transfer for staged memory such as CUDA. Host and Metal-shared memory are not staged and are unaffected. An invalid value makes `Communicator::create` fail with `invalid_argument`.
- A verified Communicator performance probe (`communicator_probe`) used by the benchmark documentation, and the documentation checks that keep release statements consistent with the package version.

### Fixed

- **A chunked staged transfer could hang forever** when one of its stages failed (three or more chunks, pipeline depth above one, `TBCCL_STAGED_CHUNK_BYTES` set): the failing stage released its slot before recording the failure and nothing could wake a stage blocked acquiring a slot. Cancellation now wakes blocked stages, which fail with `Aborted`. Without the setting, transfers were not affected.

### Documentation

- New pages for the two-rank AllGather exchange, the AllReduce pipeline (with recommended use and its limits), staged-transfer cancellation and chunking; refreshed installation, ecosystem and onboarding pages; a validation page for this release.

### Compatibility

- C ABI 1, wire protocol 4, endpoint blob format 1. Platforms and world sizes are unchanged. The exported C symbols are unchanged.
- `StagingPool` grows from 152 to 160 bytes (C++ API in the static library; no ABI consequence). Adapters must be rebuilt against 0.7.0 to use the changes.

### Known limitations

- Single-host loopback with payloads of 4 MiB and above was 14% to 24% slower for `all_gather` in a pinned measurement because both directions then compete for the same memory bandwidth. It was 12% to 31% faster from 64 B to 1 MiB. No two-host regression was observed.
- All published measurements come from one Linux CUDA / Apple Metal machine pair. PCIe AER reporting was unavailable on the Linux host, so no statement about AER errors is made.
- On a link that loses TCP segments, unpipelined 16 MiB device collectives can intermittently take several hundred milliseconds longer; this was seen with 0.6.x as well. The opt-in pipelined `all_reduce` was not affected in the measurements.
- ThreadSanitizer cannot run the peer-death scenario of `mixed_domain_ordering_test` (it forks a multi-threaded process, which TSan refuses); the other scenarios pass and TSan reports no race.

## 0.6.1

Patch release. It adds the public benchmark suite and its documentation. There is no change to the library (`src/`, `include/`), the C ABI (version 1), the wire protocol (version 4) or the endpoint blob format (version 1), and no change to any transport or collective algorithm. Nothing in this release is a performance improvement.

### Installation

- The same three native archives as 0.6.0, named `tbccl-0.6.1-...`, each with an SPDX SBOM, `SHA256SUMS` and a build-provenance attestation. The archives contain the library, not the Python benchmark suite.
- The benchmark suite is obtained from the source archive of the tag `v0.6.1` (`https://github.com/tensorsofthewall/tbccl/archive/refs/tags/v0.6.1.tar.gz`) or a checkout of that tag. It needs Python 3.13 and PyYAML and builds the native benchmark programs with CMake. It needs no PyTorch, vLLM, Exo or MLX.

### Added

- A shared public benchmark suite (`python3 -m benchmarks.suite`): native point-to-point, latency, transfer, collective and device-memory benchmarks, ready-made profiles (`quick`, `native`, `device`, `pytorch`, `vllm`, `exo`, `custom`), health gates, remote supervision and cleanup, and a result schema (`tbccl-bench-result/1`).
- An external provider protocol (version 1): the PyTorch, vLLM and Exo workloads live in the repositories of torch-tbccl, vllm-tbccl and exo-tbccl and are run by the shared runner after `describe` and `validate` steps on every participating host.
- Reports in Markdown, HTML (offline), JSON and CSV; a sanitized export for sharing results.
- The PyTorch, vLLM and Exo workload scripts are not part of TBCCL: they live only in the torch-tbccl, vllm-tbccl and exo-tbccl repositories (tags `v0.2.1`, `v0.2.1`, `v0.3.1`) and are run through the provider protocol. A framework workload with no provider configured is refused by the preflight and names the missing setting; the native benchmarks are unaffected.
- Regression comparison of two runs of one configuration, with the compatibility checks and statistical classification, and a record of build identity (matching, different or unknown) for the TBCCL archive, the provider and the framework.

### Documentation

- Benchmark quickstart, hardware and network configuration, methodology and limitations, troubleshooting, and the measured reference results of the native benchmarks (with the software, hardware, direction, sample counts and limits of every figure).
- A validation page for this release.

### Compatibility

- C ABI 1, wire protocol 4, endpoint blob format 1. Platforms and world sizes are unchanged.
- The benchmark providers of the adapters are versioned by the provider protocol and the result schema, not by the TBCCL package version. An adapter's minimum TBCCL package is unchanged.

### Known limitations

- All published reference measurements come from one Linux CUDA / Apple Metal machine pair. PCIe AER reporting was unavailable on the Linux host, so no statement about AER errors is made.

## 0.6.0

First release. Promoted from release candidate 0.6.0rc1 with no change to the library, the C ABI (version 1) or the wire protocol (version 4); the differences are the version string, documentation examples and the documentation checks.

### Installation

- Native archives built by CI and attached to the GitHub release: `tbccl-0.6.0-linux-x86_64.tar.gz`, `tbccl-0.6.0-linux-x86_64-cuda13.tar.gz`, `tbccl-0.6.0-macos-arm64.tar.gz`, each with an SPDX SBOM, `SHA256SUMS` and a build-provenance attestation. Extract and use `find_package(TBCCL CONFIG REQUIRED)`; `bin/tbccl-info` reports the version.
- Building from source remains supported (see the installation guide).

### Added

- Point-to-point `send` and `recv`, and the collectives `barrier`, `broadcast`, `all_gather` and `Sum` `all_reduce`, over TCP (IPv4), including a direct Thunderbolt 4 link.
- Nonblocking submission: every call returns a `Work` handle at once.
- Host, CUDA and Metal-shared buffers in one communicator, with validated world sizes 1 to 4.
- A stable C ABI (version 1) and CMake packages `TBCCL::tbccl` (C++) and `TBCCL::tbccl_c` (C).

### Changed

- Wire protocol 4 gives each peer pair a separate connection for collectives, so point-to-point and collective calls may be in flight together on one communicator.

### Fixed

- None.

### Compatibility

- C ABI 1, wire protocol 4. Wire protocol 4 does not interoperate with wire protocol 3; a mismatch is rejected at connection time with a `protocol_mismatch` error.
- Platforms: Linux x86-64 (host, CUDA) and macOS arm64 (host, Metal shared memory).

### Known limitations

- TCP over IPv4 is the only transport; TBCCL is not an RDMA implementation.
- No peer authentication, transport encryption or authorization: peers are assumed trusted. See the security model in the documentation.
- Float16 and BFloat16 reductions are validated at world size 2 only.
- A failure after an operation is admitted fails the communicator; there is no recovery.

## 0.6.0rc1 (release candidate)

First release candidate of the first planned release, 0.6.0. Release candidates are for validation on real hardware; expect an rc2 if a blocker is found.

### Installation

- Native archives built by CI and attached to the GitHub pre-release: `tbccl-0.6.0rc1-linux-x86_64.tar.gz`, `tbccl-0.6.0rc1-linux-x86_64-cuda13.tar.gz`, `tbccl-0.6.0rc1-macos-arm64.tar.gz`, each with an SPDX SBOM, `SHA256SUMS` and a build-provenance attestation. Extract and use `find_package(TBCCL CONFIG REQUIRED)`; `bin/tbccl-info` reports the version.
- Building from source remains supported (see the installation guide).

### Added

- Point-to-point `send` and `recv`, and the collectives `barrier`, `broadcast`, `all_gather` and `Sum` `all_reduce`, over TCP (IPv4), including a direct Thunderbolt 4 link.
- Nonblocking submission: every call returns a `Work` handle at once.
- Host, CUDA and Metal-shared buffers in one communicator, with validated world sizes 1 to 4.
- A stable C ABI (version 1) and CMake packages `TBCCL::tbccl` (C++) and `TBCCL::tbccl_c` (C).

### Changed

- Wire protocol 4 gives each peer pair a separate connection for collectives, so point-to-point and collective calls may be in flight together on one communicator.

### Fixed

- None.

### Compatibility

- C ABI 1, wire protocol 4. Wire protocol 4 does not interoperate with wire protocol 3; a mismatch is rejected at connection time with a `protocol_mismatch` error.
- Platforms: Linux x86-64 (host, CUDA) and macOS arm64 (host, Metal shared memory).

### Known limitations

- TCP over IPv4 is the only transport; TBCCL is not an RDMA implementation.
- No peer authentication, transport encryption or authorization: peers are assumed trusted. See the security model in the documentation.
- Float16 and BFloat16 reductions are validated at world size 2 only.
- A failure after an operation is admitted fails the communicator; there is no recovery.
