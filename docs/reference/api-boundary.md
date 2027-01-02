# Public API boundary

What you may rely on, what is internal, and what is only for debugging.

## Supported public API

| Surface | Where | Stability |
|---|---|---|
| **C ABI v2** | `include/boltccl/boltccl.h`, target `BoltCCL::boltccl_c` | frozen: constants are never renumbered, struct fields are never reordered or removed, exported functions are never removed or changed. Grows only compatibly (guarded by `struct_size`). The exported symbols are pinned in `tests/c_api/abi_symbols_v1.txt` |
| **C++ API** | `Communicator`, `Work`, `BufferView`, `CommunicatorOptions`, `CommunicatorListeners`, `RankDirectory`, `ExecutionContext`, error types (`include/boltccl/communicator.hpp`, `work.hpp`, `buffer.hpp`, `rank_directory.hpp`, `error.hpp`, `types.hpp`, `cuda_support.hpp`) | source-compatible within a development line where possible; **not an ABI promise**. Prefer the C ABI for anything that must survive a library upgrade without recompiling |
| **Version information** | `boltccl-info`, `boltccl/version.h`, `boltcclGetAbiVersion`, `boltcclGetPackageVersion` | stable |
| **CMake package** | `find_package(BoltCCL CONFIG)`, targets `BoltCCL::boltccl`, `BoltCCL::boltccl_c`, optional `BoltCCL::boltccl_cuda`; `boltccl.pc` | stable target names |

Introductions: [C++ API overview](cpp-api-overview.md), [C ABI v2](c-abi.md), [C API quickstart](../guides/c-api-quickstart.md). The generated [C++ reference](cpp-api.md) and [C reference](c-api.md) list the declarations.

## Internal implementation

Everything under `src/` is internal and may change without notice: the transport, the collective planner and algorithms, the staging pool, the chunk pipeline, the worker threads, the wire format and the rendezvous internals. Do not include or link against anything outside the installed headers and libraries. Consumers always link an **installed** prefix, never the source tree.

Some installed headers exist because other headers include them. The legacy synchronous two-rank `World` API (`world.hpp`, `tcp_world.hpp`), the collectives built on it (`collectives.hpp`) and the TCP transport interface (`tcp.hpp`) are used only by the project's own benchmarks, tools and tests. Since 0.9.0 they live under `src/internal/boltccl/` and are **not installed**; no installed header includes them. The transport interface `transport.hpp` stays installed because `hetero_allreduce.hpp` includes it. Headers such as `async_transfer.hpp`, `hetero_allreduce.hpp`, `peer_capabilities.hpp` and `reduction.hpp` are included by the public headers; only the types the [C++ API overview](cpp-api-overview.md) documents (for example `DataType`, `ReduceOp`, `PeerCapabilities`) are supported. New code uses `Communicator`.

## Experimental and debug interfaces

Environment variables marked *diagnostic* in [configuration](configuration.md) (`BOLTCCL_LATENCY_TRACE`, the per-collective algorithm overrides, `BOLTCCL_ASYNC_TIMING`, `BOLTCCL_ALLREDUCE_TIMING`, `BOLTCCL_ASYNC_NO_STAGING_THREAD`) and the `BOLTCCL_ENABLE_RING_TRACE` build option are for debugging and measurement. They are not stable interfaces and are not supported for production use. `BOLTCCL_TRACE=1` is a supported diagnostic.
