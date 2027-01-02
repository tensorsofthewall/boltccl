# Known limitations

What BoltCCL does not do, what is supported but not validated, and the operational workarounds you may need. The same categories are used in the other BoltCCL projects' limitation pages.

## Unsupported

| Limitation | Detail |
|---|---|
| Transport | TCP over IPv4. The only other transport is the experimental two-rank [native Verbs transport](../concepts/native-verbs-transport.md), tested on one hardware pairing only and with the open issues listed under [Native transport](#native-transport). No IPv6 endpoints |
| Direct CUDA to Metal DMA | does not exist. CUDA buffers are staged through pinned host memory; Metal shared (unified) memory is handed to the transport directly |
| Reductions | `Sum` only. No `Prod`, `Min`, `Max`, `Avg`. FP8 and packed INT4/FP4 move as bytes and cannot be reduced |
| Float16 and BFloat16 reductions | world size 2 only |
| Int8 and UInt8 reductions | not available for Metal shared memory |
| Out-of-place `all_reduce` | not supported for CUDA buffers (pass the same view for send and receive) |
| Metal private buffers | `MTLResourceStorageModePrivate` buffers are not CPU-addressable and are not supported; use shared storage |
| Recovery | after a communicator fails there is no recovery; create a new communicator |
| Communicator management | no split, shrink or grow; no group start/end calls; no message tags; no `ANY_SOURCE` |
| Bootstrap | no hidden rendezvous: the application exchanges every rank's endpoint |
| Platforms | Windows, 32-bit and ARM Linux are not built or tested |
| Security | no authentication and no encryption; run inside a trusted network or an encrypted tunnel ([security model](../concepts/security.md)) |

## Native transport

The native Verbs transport is the preferred transport of the 0.9.0 default profile on a host where the Thunderbolt-RDMA driver is deliberately installed and activated (two ranks, both able to run it); it is experimental and is not fully qualified for that role; `BOLTCCL_TRANSPORT=tcp` forces TCP. Read the [native Verbs guide](../guides/native-verbs.md) and the [0.9.0 validation page](../validation/0.9.0.md) before enabling it.

| Limitation | Detail |
|---|---|
| Receive completion error (K01-class) | the macOS peer can report `native link failed: local_failure: receive completion error` while the Linux driver's counters are clean. Observed in four campaigns; cause unknown; not shown to be a defect of any component. The communicator aborts on both ranks |
| Driver receive accounting (K16a) | a driver-side failure class that is not resolved and not claimed fixed; the ring guard controls one known cause only |
| Recovery | no automatic fallback to TCP during a communicator and no retry. Whether a restarted process finds a working link is not guaranteed and was not tested after the last failure. TCP always works |
| 16 KiB slots | the default-profile configuration, **qualification pending**: the integrity campaign of the earlier builds stopped at lifetime 21 of 29 (20 clean); the final configuration has not completed it; no waiver applies |
| 4096-byte slots | the regular opt-in configuration with narrower evidence; no integrity campaign at the release pins; the M1 performance qualification is NOT PASS |
| Performance | parity with TCP on a lean DDP step; no demonstrated speedup (the training-style workload was inconclusive); streaming and small messages are slower than TCP |
| Scope | two ranks, one queue pair, one Linux host and one Mac tested, kernel 7.3.x, rdma-core 66.0; the `-native` release archives carry the transport (the Linux ones need `libibverbs.so.1`, the macOS one is built on a Mac and attached separately); the other archives are TCP-only |

## Supported but not validated

| Item | State |
|---|---|
| World sizes 5 to 8 | accepted, not validated (1 to 4 are validated) |
| Two Linux hosts | the Linux-to-Linux path is exercised on loopback with several processes; a run between two Linux machines over a physical network is not part of the recorded validation |
| Transports other than Thunderbolt 4 | any IPv4 TCP network works in principle; only Thunderbolt 4 was measured |
| Thunderbolt controllers | only an Intel Thunderbolt 4 (Maple Ridge) controller on the Linux side was tested |
| GPUs | validated with one NVIDIA GPU architecture (an RTX 3070 Ti Laptop GPU); the CUDA 13 archive is built for sm75 to sm120 |

## Performance

- Two-rank collectives have no descriptor check, which keeps their latency low; the cost is that a count or size mismatch is not detected there.
- A live communicator pair holds more file descriptors and threads than before wire protocol 4 (two more descriptors and four more threads per pair).
- Small-message `all_reduce` latency on loopback is bimodal after the wire 4 change; it was characterized, not tuned.
- Throughput and latency depend on the host: GPU benchmark numbers taken under thermal throttling are invalid ([benchmark methodology](../development/benchmark-methodology.md)).

## Operational workarounds

| Situation | Workaround |
|---|---|
| macOS rank times out while the Linux side is fine | approve Local Network access and the per-application firewall prompt from a local session, and keep Mac ranks in a live SSH session or `tmux`. Never script firewall changes ([Thunderbolt link guide](../guides/thunderbolt-link.md)) |
| `pkg-config` link of a C program fails with C++ runtime symbols | add `-lstdc++` (`-lc++` on macOS), or link through CMake. With the CUDA archive also add the CUDA runtime |
| a peer may still be finishing its last collective | quiesce all ranks before aborting or destroying the communicator |
| mixed-version ranks | not possible by design: a wire protocol mismatch is rejected at the handshake |

## Not an upstream issue

BoltCCL has no known limitation that comes from an upstream framework. Framework-specific limitations (PyTorch, vLLM, exo, MLX) are listed in the adapters' own pages: [torch-boltccl](https://boltccl.tensorsofthewall.com/projects/torch/en/latest/project/limitations.html), [vllm-boltccl](https://boltccl.tensorsofthewall.com/projects/vllm/en/latest/project/limitations.html), [exo-boltccl](https://boltccl.tensorsofthewall.com/projects/exo/en/latest/project/limitations.html).
