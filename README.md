<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="branding/lockups/boltccl-horizontal-dark.svg">
    <img src="branding/lockups/boltccl-horizontal-light.svg" alt="boltccl" height="72">
  </picture>
</h1>

[![docs](https://github.com/tensorsofthewall/boltccl/actions/workflows/docs.yml/badge.svg)](https://github.com/tensorsofthewall/boltccl/actions/workflows/docs.yml) [![license](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE) [![release](https://img.shields.io/github/v/release/tensorsofthewall/boltccl?label=release)](https://github.com/tensorsofthewall/boltccl/releases)

BoltCCL (Thunderbolt Collective Communication Library) is a C++17 runtime with a stable C ABI that moves tensors between machines that differ in operating system and memory type, for example a Linux host with an NVIDIA GPU and a Mac with Apple silicon, over TCP, including a direct Thunderbolt 4 link.

> **Status:** **0.9.0** (experimental). **C ABI 2**, **wire protocol 4**. Wire protocol 4 does not interoperate with wire protocol 3.

> **BoltCCL was formerly TBCCL.** The 0.9.0 release completes the rename: headers, namespace, C symbols (C ABI 2), libraries, CMake package, environment variables and adapter packages now use the BoltCCL names, with no aliases. The wire protocol is unchanged. See [formerly TBCCL](docs/project/formerly-tbccl.md).
>
> **Native transport (experimental).** TCP over IPv4 is the ordinary transport everywhere. On a host where the Thunderbolt-RDMA driver has been deliberately installed and activated, 0.9.0 prefers an experimental native Verbs transport for two ranks when both ranks can run it, and otherwise uses TCP; `BOLTCCL_TRANSPORT=tcp` forces TCP. It has **known open integrity issues** and was qualified only on one hardware pair: read the [native Verbs guide](docs/guides/native-verbs.md) and the [validation page](docs/validation/0.9.0.md). Bootstrap version 2 does not negotiate native with 0.7.x (TCP still interoperates).

## Why it exists

NCCL and RCCL target homogeneous clusters of one GPU vendor, and Apple-silicon collective backends target Macs. BoltCCL covers the gap between them: one communicator can span a CUDA machine and a Metal machine, with host staging handled for you. It is a transport and collectives library only. It knows nothing about models, placement or any machine-learning framework; frameworks use it through adapters.

It is **not** an NCCL replacement, it is not an RDMA driver (TCP is the ordinary transport; the native RDMA transport is experimental and needs the separately installed Thunderbolt-RDMA driver), and there is no direct CUDA-to-Metal DMA: CUDA buffers are staged through pinned host memory, and Metal shared (unified) memory is handed to the transport directly.

## Which project do I need?

| I want to... | Use | Documentation |
|---|---|---|
| call BoltCCL directly from C or C++ | **boltccl** (this repository) | [boltccl docs](https://boltccl.tensorsofthewall.com/en/latest/) |
| run PyTorch `torch.distributed` (DDP, collectives) across machines | [torch-boltccl](https://github.com/tensorsofthewall/torch-boltccl) | [torch-boltccl docs](https://boltccl.tensorsofthewall.com/projects/torch/en/latest/) |
| run a vLLM pipeline across a CUDA node and a Mac | [vllm-boltccl](https://github.com/tensorsofthewall/vllm-boltccl) | [vllm-boltccl docs](https://boltccl.tensorsofthewall.com/projects/vllm/en/latest/) |
| run an exo pipeline across a Mac and a Linux CUDA host | [exo-boltccl](https://github.com/tensorsofthewall/exo-boltccl) | [exo-boltccl docs](https://boltccl.tensorsofthewall.com/projects/exo/en/latest/) |
| use the experimental native RDMA transport on Linux (optional) | [thunderbolt-rdma](https://github.com/tensorsofthewall/thunderbolt-rdma) | [thunderbolt-rdma docs](https://boltccl.tensorsofthewall.com/projects/rdma/en/latest/) |

The three adapters are independent of each other, and none of them needs thunderbolt-rdma. Each one carries (or links) its own copy of libboltccl, and none of them needs another adapter.

```text
 PyTorch ---- torch-boltccl ----+
 vLLM ------- vllm-boltccl -----+---> libboltccl ---> TCP (Thunderbolt 4 or any IP network)
 exo --------- exo-boltccl -----+
```

## Start here

- **Install an adapter:** [installing an adapter](https://boltccl.tensorsofthewall.com/en/latest/getting-started/install-adapters.html): `pip` or `uv` from PyPI, a wheel from a GitHub Release, or a source build.
- **Try it without special hardware:** the [five-minute demo](https://boltccl.tensorsofthewall.com/en/latest/getting-started/examples.html).
- **Connect two machines over Thunderbolt:** [first-time setup](https://boltccl.tensorsofthewall.com/en/latest/getting-started/two-machine-thunderbolt.html) (addresses, verification, [troubleshooting](https://boltccl.tensorsofthewall.com/en/latest/guides/thunderbolt-troubleshooting.html)), then the [PyTorch two-host all-reduce](https://boltccl.tensorsofthewall.com/projects/torch/en/latest/getting-started/quickstart.html).
- **Get help or give feedback:** [getting help](https://boltccl.tensorsofthewall.com/en/latest/project/getting-help.html) (issue forms for bugs, install problems and tested configurations). The projects collect [no telemetry](https://boltccl.tensorsofthewall.com/en/latest/project/privacy.html).

## What is supported

- Point-to-point `send` / `recv` and the collectives `barrier`, `broadcast`, `all_gather` and `Sum` `all_reduce`, validated at 1 to 4 ranks, with nonblocking submission: every call returns a `Work` handle immediately.
- Heterogeneous worlds: `Host`, CUDA and Metal-shared buffers in one communicator.
- Point-to-point and collective traffic mixed freely on one communicator (separate ordering domains).
- A stable C ABI (v1) for other languages and for consumers that must not depend on the C++ ABI.

| | Validated |
|---|---|
| Platforms | Linux x86-64 (host, CUDA 13) and macOS arm64 (host, Metal shared memory) |
| World sizes | 1 to 4 (up to 8 accepted) |
| Reductions | `Sum`; Float32, Float64, Int32, Int64, Int8, UInt8 at any size; Float16 and BFloat16 at world size 2 |
| Transport | TCP over IPv4, including Thunderbolt 4; experimental native RDMA Verbs transport where the Thunderbolt-RDMA driver is activated |

The current stable versions and framework pins of all four projects are on the [ecosystem page](docs/project/ecosystem.md) (source: [`release/ecosystem.json`](release/ecosystem.json)); the full compatibility table is the [compatibility matrix](docs/reference/compatibility-matrix.md). Maintenance and versioning policy: [MAINTENANCE.md](MAINTENANCE.md), [VERSIONING.md](VERSIONING.md).

## Installation

**If you only want PyTorch, vLLM or exo integration, install the corresponding adapter instead; its wheel already contains libboltccl and you do not install anything from this page** ([torch-boltccl](https://github.com/tensorsofthewall/torch-boltccl#installation), [vllm-boltccl](https://github.com/tensorsofthewall/vllm-boltccl#installation), [exo-boltccl](https://github.com/tensorsofthewall/exo-boltccl#installation)). The rest of this section is for programs written directly against BoltCCL's C or C++ API.

Download a prebuilt archive, verify it and check the runtime, in an empty directory:

```sh
# Linux x86-64 (use boltccl-0.9.0-linux-x86_64-cuda13.tar.gz for CUDA buffers):
mkdir boltccl-quickstart && cd boltccl-quickstart
BASE=https://github.com/tensorsofthewall/boltccl/releases/download/v0.9.0
curl -fsSLO $BASE/boltccl-0.9.0-linux-x86_64.tar.gz -fsSLO $BASE/SHA256SUMS
sha256sum -c SHA256SUMS --ignore-missing
tar -xzf boltccl-0.9.0-linux-x86_64.tar.gz
./boltccl-0.9.0-linux-x86_64/bin/boltccl-info
```

On macOS (Apple silicon) use the archive `boltccl-0.9.0-macos-arm64.tar.gz` and `shasum -a 256 -c SHA256SUMS --ignore-missing`. Then use it from CMake (`find_package(BoltCCL CONFIG REQUIRED)`, target `BoltCCL::boltccl_c` for C or `BoltCCL::boltccl` for C++, with `-DCMAKE_PREFIX_PATH=<extracted directory>`) or through pkg-config. [Installing](docs/getting-started/install.md) has the macOS commands, a complete minimal CMake consumer, pkg-config use, and building from source (developers only).

## Minimal example

`examples/version_check.c` is the smallest consumer: it prints the version the library reports. `examples/two_rank_threads.cpp` runs a two-rank `all_reduce` inside one process on loopback. `examples/c_quickstart.c` is a complete two-process C program (bootstrap, `send`, `all_reduce`) that the test suite builds and runs.

```c
#include <stdio.h>
#include <boltccl/boltccl.h>
#include <boltccl/version.h>

int main(void) {
    unsigned abi = 0;
    boltcclGetAbiVersion(&abi);
    printf("BoltCCL %s, C ABI %u\n", BOLTCCL_VERSION_STRING, abi);
    return 0;
}
```

## Documentation

Hosted documentation: https://boltccl.tensorsofthewall.com/ (`stable` is the latest final release, numbered versions are earlier releases, and `latest` is development documentation built from `main`). Build it locally with `make docs`.

Start with [getting started](docs/getting-started/index.md). The [compatibility matrix](docs/reference/compatibility-matrix.md), [troubleshooting](docs/guides/troubleshooting.md), [known limitations](docs/project/limitations.md) and the [ecosystem overview](docs/project/ecosystem.md) answer most first questions.

## Benchmarks

Measure BoltCCL on your own hardware, generate your own reports and compare your own runs: [run benchmarks](docs/benchmarks/quickstart.md), [performance results](docs/benchmarks/native-results.md) (one machine pair, with its limits) and [methodology](docs/benchmarks/methodology.md).

## Known limitations

TCP over IPv4, plus the experimental two-rank native transport on one tested hardware pair; no direct CUDA-to-Metal DMA; `Sum` is the only reduction; Float16 and BFloat16 reductions only at world size 2; no recovery after a communicator failure; Windows is not supported. See [known limitations](docs/project/limitations.md).

## Development

`CONTRIBUTING.md` explains the workflow and `AGENTS.md` the rules for the code base. The [development documentation](docs/development/index.md) covers building, testing and where a change belongs across the four repositories. The [code map](docs/development/code-map.md) points to the first files for each topic, and [testing](docs/development/testing.md) says which checks need a GPU, a Mac or a Thunderbolt link (most do not). Security: `SECURITY.md`. Changes for users: `CHANGELOG.md`. Releasing: `RELEASE.md`.

## License

boltccl is licensed under the Apache License, Version 2.0 (see `LICENSE`). Copyright 2026 Sandesh Bharadwaj.

## Acknowledgements

* Zhaofeng Li's [tb4-rdma-enabler](https://github.com/zhaofengli/tb4-rdma-enabler) made RDMA over Thunderbolt 4 on Macs possible to try; the [macOS RDMA guide](https://boltccl.tensorsofthewall.com/projects/rdma/en/latest/MACOS_RDMA.html) documents the procedure this project relies on for its native transport.
* Apple's Technical Note TN3205 describes the RDMA programming model on macOS.

## Independence

BoltCCL is an independent project. It is not affiliated with, sponsored by or endorsed by the PyTorch Foundation, the vLLM project, exo labs, NVIDIA, Apple or any other company or project named in its documentation. PyTorch, vLLM, exo, CUDA, Metal, Thunderbolt and other product and company names mentioned here are trademarks of their respective owners. See [Branding and independence](docs/project/branding.md).
