# Formerly TBCCL

BoltCCL was called **TBCCL** until the 0.9.0 release. The project was renamed, first in its documentation and repositories and then, in 0.9.0, in its API; the software was not re-implemented. This page lists what changed and, more importantly, what did not.

## What changed

| Before | Now |
|---|---|
| TBCCL (project name in documentation and prose) | BoltCCL |
| GitHub repository `tbccl` | `boltccl` (the old address redirects) |
| `torch-tbccl`, `vllm-tbccl`, `exo-tbccl` (distribution and repository names) | `torch-boltccl`, `vllm-boltccl`, `exo-boltccl`; see [the adapter migration](#adapters) |
| Documentation sites `tbccl.…`, `torch-tbccl.…`, `vllm-tbccl.…`, `exo-tbccl.…` | `boltccl.…`, `torch-boltccl.…`, `vllm-boltccl.…`, `exo-boltccl.…` |
| The project mark with the wordmark `tbccl` | the same mark with the wordmark `boltccl` |

## The API rename in 0.9.0

The first rename (0.8.0 preparation) changed the project and distribution names only. **BoltCCL 0.9.0 completes it: the code-level names changed too, with no aliases or compatibility headers.** Rebuild and update every consumer.

| TBCCL (up to 0.7.x) | BoltCCL 0.9.0 |
|---|---|
| C++: `#include <tbccl/...>`, namespace `tbccl::` | `#include <boltccl/...>`, `boltccl::` |
| C: `tbccl.h`, `tbcclCommInitRank`, `tbcclResult_t`, `TBCCL_SUCCESS`, `TBCCL_C_ABI_VERSION` | `boltccl.h`, `boltcclCommInitRank`, `boltcclResult_t`, `BOLTCCL_SUCCESS`, `BOLTCCL_C_ABI_VERSION` (**C ABI 2**) |
| CMake `find_package(TBCCL)`, `TBCCL::tbccl`, `TBCCL::tbccl_c`, option `TBCCL_ENABLE_*` | `find_package(BoltCCL)`, `BoltCCL::boltccl`, `BoltCCL::boltccl_c`, option `BOLTCCL_ENABLE_*` |
| pkg-config `tbccl`; `libtbccl.a`, `libtbccl_c.a`; `tbccl-info` | `boltccl`; `libboltccl.a`, `libboltccl_c.a`; `boltccl-info` |
| Environment variables `TBCCL_*` (for example `TBCCL_TRANSPORT`, `TBCCL_VERBS_*`) | `BOLTCCL_*`, same meaning. **The old names are refused** (communicator creation fails and names the new variable), so a leftover `TBCCL_TRANSPORT=tcp` can never silently stop restricting the transport |
| Release archives `tbccl-<version>-*.tar.gz` | `boltccl-<version>-*.tar.gz` |
| Python: `torch_tbccl`, `vllm_tbccl`, `exo_tbccl`; c10d backend `"tbccl"`; `VLLM_TBCCL_*`; exo `MlxTbccl` | `torch_boltccl`, `vllm_boltccl`, `exo_boltccl`; backend `"boltccl"`; `VLLM_BOLTCCL_*`; `MlxBoltccl` |

Removed from the installed headers in 0.9.0 (they were documented as not supported): `world.hpp`, `tcp_world.hpp`, `collectives.hpp` and `tcp.hpp`, the legacy synchronous two-rank `World` API, its collectives and the TCP transport interface. They moved to `src/internal/` and are used only by the repository's own benchmarks, tools and tests; use `Communicator`.

Unchanged: the **wire protocol (4)**, the endpoint blob format and the native bootstrap version, so ranks of the same runtime behaviour interoperate; the Thunderbolt-RDMA driver and its identifiers (`tbrdma`, `thunderbolt_rdma`); all historical validation, benchmark and changelog records, which keep the names they were written under.

## Adapters

Uninstall an old adapter distribution before installing the new one: `python -m pip uninstall torch-tbccl vllm-tbccl exo-tbccl torch-boltccl vllm-boltccl exo-boltccl`, then install the 0.9.0-line wheel from the adapter's release assets. The new packages do not import the old names.

## Native and TCP support

The rename does not change what the software does. TCP over IPv4 is the ordinary transport and works on every supported host. The experimental native RDMA Verbs transport is used only where the separately installed Thunderbolt-RDMA driver has been deliberately activated; see the [native Verbs guide](../guides/native-verbs.md).
