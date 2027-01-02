# The BoltCCL ecosystem

BoltCCL is a family of four projects, with a fifth, separate one for the Linux driver, that let machines with different operating systems and accelerators work together over TCP, including a direct Thunderbolt 4 link. One runtime does the communication; three independent adapters connect it to PyTorch, vLLM and exo; [thunderbolt-rdma](https://boltccl.tensorsofthewall.com/projects/rdma/en/latest/) is the optional, experimental Linux driver for the native Thunderbolt transport and has its own releases.

```text
 Applications / frameworks
          |
          +-- PyTorch ------- torch-boltccl --+
          |                                 |
          +-- vLLM ---------- vllm-boltccl ---+--->  libboltccl  --->  TCP / Thunderbolt 4
          |                                 |
          +-- exo ----------- exo-boltccl ----+
```

| Project | What it is | Use it when | Documentation | Source |
|---|---|---|---|---|
| boltccl (this project) | the runtime (libboltccl): C++17 library, stable C ABI v2, TCP transport, point-to-point and collectives, CUDA and Metal-shared memory providers | you program against BoltCCL from C or C++ | [docs](https://boltccl.tensorsofthewall.com/en/latest/) | [GitHub](https://github.com/tensorsofthewall/boltccl) |
| torch-boltccl | a PyTorch `torch.distributed` backend named `"boltccl"` | you run PyTorch collectives, point-to-point or DDP across machines | [docs](https://boltccl.tensorsofthewall.com/projects/torch/en/latest/) | [GitHub](https://github.com/tensorsofthewall/torch-boltccl) |
| vllm-boltccl | a vLLM platform plugin with its own bundled backend | you serve a vLLM model as a pipeline across a CUDA node and a Mac (or CPU node) | [docs](https://boltccl.tensorsofthewall.com/projects/vllm/en/latest/) | [GitHub](https://github.com/tensorsofthewall/vllm-boltccl) |
| exo-boltccl | an exo pipeline data plane for MLX activations | you run exo pipeline-parallel generation across a Mac and a Linux CUDA host | [docs](https://boltccl.tensorsofthewall.com/projects/exo/en/latest/) | [GitHub](https://github.com/tensorsofthewall/exo-boltccl) |
| thunderbolt-rdma | the experimental Thunderbolt RDMA driver and Verbs provider that the native transport uses (Linux host; separate release cycle) | you deliberately install and activate Thunderbolt RDMA; TCP needs none of it | [docs](https://boltccl.tensorsofthewall.com/projects/rdma/en/latest/) | [thunderbolt-rdma](https://github.com/tensorsofthewall/thunderbolt-rdma) |

## How the pieces fit

- **libboltccl never depends on a framework.** It knows nothing about models, placement or machine-learning libraries.
- **Adapters depend on libboltccl, and only on libboltccl.** Each adapter statically links the BoltCCL it was built with, so the wheels you install contain the runtime. You do not install boltccl separately to use an adapter.
- **Adapters are independent of each other.** torch-boltccl, vllm-boltccl and exo-boltccl do not import, link or require one another. vllm-boltccl ships its own minimal c10d backend over the C ABI; it does not use torch-boltccl. (vllm-boltccl has an optional compatibility mode, `VLLM_BOLTCCL_PROCESS_GROUP=torch-boltccl`, that uses a separately installed torch-boltccl instead; it is never the default and never required.)
- **Each adapter owns only its framework glue**: dtype and device mapping, framework lifecycle hooks and error mapping. Transport, collectives, staging and failure semantics belong to libboltccl.

## Device data path

CUDA buffers are staged through pinned host memory; Metal shared (unified) memory is handed to the transport directly. There is no direct CUDA-to-Metal DMA, and the transport is TCP, not RDMA. See the [core architecture](https://boltccl.tensorsofthewall.com/en/latest/concepts/architecture.html).

## Current stable releases

This page is the canonical statement of the **current** ecosystem. It is built from `main`, so it stays correct as projects release; the machine-readable source is [`release/ecosystem.json`](https://github.com/tensorsofthewall/boltccl/blob/main/release/ecosystem.json), and the table below is checked against it in CI.

<!-- ecosystem-table:begin -->
| Project | Current stable | Tag | Commit | Pins |
|---|---|---|---|---|
| boltccl | 0.7.1 | `v0.7.1` | `564473d92139` | C ABI 1, wire protocol 4 |
| torch-boltccl | 0.3.1 | `v0.3.1` | `c93b1065222f` | PyTorch 2.13.x |
| vllm-boltccl | 0.3.1 | `v0.3.1` | `7139a6abeb53` | vLLM 0.31.0; `tensorsofthewall/vllm-metal@v0.31.0-tbccl1` (`fa4f934586bc`) |
| exo-boltccl | 0.5.0 | `v0.5.0` | `4eba68f33c44` | `tensorsofthewall/exo-fork@tbccl-integration-v3` (`4724b8bfa1ee`) |
<!-- ecosystem-table:end -->

The runtime is a GitHub Release of native archives; the three adapters are Python wheels, prepared for PyPI and for GitHub Release assets and not yet published, each carrying its own copy of the runtime. All four share **C ABI 2** and **wire protocol 4**. Project versions, the C ABI version and the wire protocol version are different things, and ranks that speak different wire protocols cannot communicate. The adapters pin their framework forks to immutable tags, never to a moving branch; the pins are checked automatically.

### Release-time compatibility and current status

Documentation built from a release tag (for example the `v0.6.0` or `stable` version of a project) describes what that release supports, what was validated for it and its limitations. Those pages are historical by design: a tag is immutable, so they do not change when another project releases later, and any statement in them about other projects is true as of that release. For the current state of the family, use this page. The [compatibility matrix](../reference/compatibility-matrix.md) gives per-release detail.

## Hosted documentation

Each project has its own site. `latest` is development documentation built from `main`; released versions appear as numbered versions (for example `v0.6.0`) and `stable` is the latest final release of that project.

## Where a change belongs

See [where should this change go?](../development/where-should-this-change-go.md)
