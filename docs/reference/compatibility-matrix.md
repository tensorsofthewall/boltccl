# Compatibility matrix

This is the canonical statement of what works with what across the BoltCCL ecosystem. The adapter documentation links here for core transport compatibility and adds its own, smaller matrix. The machine-readable sources are the `compatibility.json` files in each repository; the numbers below come from them.

## Current stable family

| Project | Role | Distribution |
|---|---|---|
| boltccl | runtime: C++ library, C ABI, TCP transport | native archives (Linux host, Linux CUDA 13, macOS arm64) |
| torch-boltccl | PyTorch `torch.distributed` backend | platform wheels (CPython 3.13) |
| vllm-boltccl | vLLM platform plugin | platform wheels (CPython 3.12 and 3.13) and an sdist |
| exo-boltccl | exo pipeline data plane | platform wheels (CPython 3.13 or newer) |

All four are final releases attached to GitHub releases; none is published on PyPI or TestPyPI. The current versions, tags and framework pins are on the [ecosystem page](../project/ecosystem.md), built from `release/ecosystem.json`, which is the one place that changes when a project releases. The sections below describe the current stable family.

```{note}
vllm-boltccl 0.2.0rc1 has a known correctness defect for CUDA and Metal pipelines under concurrent requests (the stages' activation row order); it is superseded by vllm-boltccl 0.2.0, which fixes it. Do not use 0.2.0rc1. The CUDA and CPU pairing, sequential requests and the other adapters were not affected.
```

**Interface versions shared by the whole family:** C ABI **2**, wire protocol **4**. See [versioning](versioning.md) for what each version number means. Ranks that speak different wire protocols cannot communicate, and every adapter wheel bundles the libboltccl it was built with, so all ranks of one job must use adapters built against wire protocol 4.

## Platforms and devices

| | Linux x86-64 | macOS arm64 (Apple silicon) |
|---|---|---|
| libboltccl memory kinds | `Host`, `Cuda` | `Host`, `MetalShared` |
| CUDA | 13.x (archive built with CUDA 13.0, GPU architectures sm75 to sm120); validated on an NVIDIA RTX 3070 Ti Laptop GPU | not applicable |
| Metal / MLX | not applicable | Metal shared (unified) memory; MLX 0.32 for exo-boltccl |
| Validated machine | x86-64 Linux with an NVIDIA GPU | Apple M4 |
| Not built or tested | Windows, 32-bit, ARM Linux, AMD and Intel GPUs | Intel Macs |

## Software versions

| | boltccl | torch-boltccl | vllm-boltccl | exo-boltccl |
|---|---|---|---|---|
| Python | n/a (C/C++) | 3.13 only | 3.12 and 3.13 (the Metal pairing runs on 3.12 on the Mac) | 3.13 or newer |
| PyTorch | n/a | 2.13.x (CUDA 13 build on Linux; macOS wheel on Mac) | 2.13.x | not used |
| vLLM | n/a | n/a | 0.31.0 for both pairings; the CUDA and Metal pairing needs the maintained fork `tensorsofthewall/vllm-metal` at the immutable tag `v0.31.0-tbccl1` (upstream vllm-metal 0.31.0 plus the transport seam). 0.30.0 is historical | n/a |
| exo | n/a | n/a | n/a | the maintained fork `tensorsofthewall/exo-fork` at the immutable tag `tbccl-integration-v3` (the integration on upstream exo `bc412e2230f395e652c23426a5eb88dfa515769b`, with the trust-store dependencies updated after the October 2026 emSign CA removal) |
| MLX | n/a | n/a | via vllm-metal 0.31.0 (MLX 0.32.1, Metal pairing) | 0.32.x: Linux CUDA 0.32.0; macOS the 0.32.4 development build that exo pins (and the earlier 0.32.0 development build) |
| BoltCCL C ABI / wire | defines 2 / 4 | requires 2 / 4 | requires 2 / 4 (bundled) | requires C ABI 2; minimum package 0.9.0 |

## Native Verbs transport (release candidate; native bootstrap version 2, incompatible with version 1)

Tested as one set; any other combination is untested. Details and open issues: [native Verbs guide](../guides/native-verbs.md), [0.9.0 validation](../validation/0.9.0.md).

| Component | Tested | Notes |
|---|---|---|
| boltccl | 0.9.0 (a `-native` archive, or built from source with `BOLTCCL_ENABLE_NATIVE_VERBS=ON`) | C ABI 2, wire protocol 4, native bootstrap protocol 2; the archives without `-native` in the name have no native support |
| Linux driver `thunderbolt-rdma` | 0.3.0, experimental (modules `thunderbolt_dma`, `thunderbolt_rdma`; ABI 6) | receive ring 32 for 4096-byte slots, 160 for the experimental 16 KiB slots; any other ring is refused by the driver |
| rdma-core | 66.0 (libibverbs and the out-of-tree provider) | the provider is built against that exact source tree |
| Linux | x86-64, kernel 7.3.4 and 7.3.6, Intel Thunderbolt 4 controller, `pci=noaer` | one host tested |
| macOS peer | Apple Silicon (Mac16,10), macOS 27.2.1, Apple's Thunderbolt RDMA stack | one Mac tested |
| Link | Thunderbolt 4 cable, negotiated 20 Gb/s x1, two ranks, one queue pair | |
| Mixed versions | 0.7.x with 0.9.0: TCP works (unset or `auto`); a rank requesting `native` (or `auto` with a slot size above 4096) fails with `unsupported:` against a 0.7.x peer, never silently falling back | native with native requires both ranks at 0.9.0 with the same slot size |
| Adapters | the wheels published before 0.9.0 link BoltCCL 0.7.1 and use TCP; `torch-boltccl` 0.4.0 and `exo-boltccl` 0.6.0 carry a native-capable module beside the TCP-only one (experimental, not run on hardware as wheels), `vllm-boltccl` 0.4.0 is TCP only | the DDP measurements used `torch-boltccl` revision `b569c68` |

## World sizes

| Project | Validated | Notes |
|---|---|---|
| boltccl | 1 to 4 ranks (up to 8 accepted) | Float16/BFloat16 reductions at world size 2 only |
| torch-boltccl | 1 to 4 (DDP 2 to 4); CUDA with MPS at 2 | collectives need at least 2 ranks |
| vllm-boltccl | 2 (pipeline parallel, `PP=2`, `TP=1`) | tensor parallelism above 1 not exercised |
| exo-boltccl | 2 stages on hardware; 2 to 4 synthetic stages on loopback | pipeline parallelism only |

## Supported workload types

| Workload | Project | State |
|---|---|---|
| point-to-point and `Sum` `all_reduce`, `broadcast`, `all_gather`, `barrier` from C/C++ | boltccl | validated |
| `torch.distributed` collectives, point-to-point, DDP training | torch-boltccl | validated; no FSDP, no recovery |
| two-stage pipeline-parallel LLM serving (CUDA with CPU, CUDA with Metal) | vllm-boltccl | validated with one small model |
| pipeline-parallel text generation (Mac Metal with Linux CUDA) | exo-boltccl | validated; not tensor parallelism, not image models |

## Where each statement is checked

`scripts/check_compatibility_manifest.py` (run in CI and by `make check-compat`) fails if `compatibility.json` disagrees with the C ABI header and the wire protocol constant. Each adapter has an equivalent check of its own manifest. The adapters' compatibility pages: [torch-boltccl](https://boltccl.tensorsofthewall.com/projects/torch/en/latest/reference/compatibility.html), [vllm-boltccl](https://boltccl.tensorsofthewall.com/projects/vllm/en/latest/reference/compatibility.html), [exo-boltccl](https://boltccl.tensorsofthewall.com/projects/exo/en/latest/reference/compatibility.html).
