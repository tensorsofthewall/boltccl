# Formerly TBCCL

BoltCCL was called **TBCCL** until release 0.8.0. The project was renamed; the software was not re-implemented. This page lists what changed and, more importantly, what did not.

## What changed

| Before | Now |
|---|---|
| TBCCL (project name in documentation and prose) | BoltCCL |
| GitHub repository `tbccl` | `boltccl` (the old address redirects) |
| `torch-tbccl`, `vllm-tbccl`, `exo-tbccl` (distribution and repository names) | `torch-boltccl`, `vllm-boltccl`, `exo-boltccl`; see [the adapter migration](#adapters) |
| Documentation sites `tbccl.…`, `torch-tbccl.…`, `vllm-tbccl.…`, `exo-tbccl.…` | `boltccl.…`, `torch-boltccl.…`, `vllm-boltccl.…`, `exo-boltccl.…` |
| The project mark with the wordmark `tbccl` | the same mark with the wordmark `boltccl` |

## What did not change

Nothing below was renamed, so existing code, build scripts, environments and deployments keep working:

- the C API (`tbccl.h`, the `tbccl*` functions and types, `TBCCL_C_ABI_VERSION`) and the C++ API (`#include <tbccl/…>`, namespace `tbccl`);
- the CMake package `TBCCL` and its targets (`TBCCL::tbccl`, `TBCCL::tbccl_c`), the pkg-config file `tbccl.pc`, the library file names (`libtbccl.a`, `libtbccl.so`, `libtbccl.dylib`) and the `tbccl-info` tool;
- every environment variable (`TBCCL_TRANSPORT`, `TBCCL_VERBS_*`, `TBCCL_ROOT` and the rest);
- the wire protocol and the native bootstrap version, so BoltCCL 0.8.0 ranks interoperate exactly as TBCCL 0.8.0 ranks would;
- the release archive names (`tbccl-0.8.0-…`), which are built and checked by the release workflow under those names;
- the Python import names `torch_tbccl`, `vllm_tbccl` and `exo_tbccl`, the `tbccl` c10d backend name, the vLLM plugin name and the exo backend configuration;
- all historical validation pages, benchmark pages and changelog entries, which keep the name they were written under.

## Adapters

The three adapters are distributed under their new names. The old and the new distribution install the **same Python package** (`torch_tbccl`, …), so they must never be installed together. Uninstall the old one first:

```sh
python -m pip uninstall torch-tbccl      # or vllm-tbccl, or exo-tbccl
python -m pip install torch-boltccl      # from the release assets, as the adapter's installation page describes
```

Installing the new distribution over an installed old one is not supported; the new package refuses to import when the old distribution is still present and prints these two commands. See the adapters' own migration sections for their releases.

## Native and TCP support

The rename does not change what the software does. TCP over IPv4 is the ordinary transport and works on every supported host. The experimental native RDMA Verbs transport is used only where the separately installed Thunderbolt-RDMA driver has been deliberately activated; see the [native Verbs guide](../guides/native-verbs.md).
