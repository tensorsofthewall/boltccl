# Where should this change go?

The BoltCCL ecosystem is four repositories with strict layering. Putting a change in the right place keeps the architecture clean. **If the missing thing is generic (every adapter would want it), it belongs in boltccl. If it mentions a framework, it belongs in that framework's adapter.**

| The change is about... | It belongs in |
|---|---|
| transport, collectives, algorithms, bootstrap, the wire protocol, the C ABI, CUDA staging, Metal-shared handling, work and failure semantics, `boltccl-info`, release archives | **boltccl** |
| PyTorch `ProcessGroup` / `Work` behavior, c10d backend registration, dtype and `ReduceOp` mapping, the MPS dispatch registration, DDP behavior, the torch-boltccl wheel | **torch-boltccl** |
| the vLLM platform plugin, the device communicator, worker subclasses, the bundled c10d backend, the vllm-metal transport seam and its patch, the vllm-boltccl wheel | **vllm-boltccl** |
| the exo `MlxBoltccl` instance type, the MLX/DLPack bridge, `BoltcclPipelineComm`, typed errors, the exo-boltccl wheel | **exo-boltccl** |
| exo discovery, topology, placement, the `PipelineComm` seam, the runner byte exchange | the exo integration (the exo fork / upstream exo), not exo-boltccl |
| vLLM scheduling, the multi-node executor, worker-death detection | upstream **vLLM** |
| the vllm-metal model runner | upstream **vllm-metal** (vllm-boltccl carries one generic patch for the pipeline-transport seam) |
| `torch.distributed` internals, the MPS backend, Metal assertions | upstream **PyTorch** |
| MLX array behavior and device backends | upstream **MLX** |

## Layering rules

```text
libboltccl must not depend on any framework.
Adapters may depend on libboltccl.
Adapters must not require other adapters.
```

- A transport, algorithm, chunk-scheduling or staging change never goes into an adapter. If an adapter seems to need one, identify the missing generic libboltccl API instead.
- An adapter is not patched around a libboltccl defect: reproduce it outside the framework, fix it in boltccl as its own change, then update the adapter.
- A framework concept (a tensor type, a model name, a process-group class) never goes into boltccl.

## Examples

| Request | Where | Why |
|---|---|---|
| "all_reduce should pick another algorithm for 8 MiB messages" | **boltccl** | an algorithm choice every adapter benefits from |
| "PyTorch `all_to_all` is not supported" | **torch-boltccl** if BoltCCL offers the primitive, otherwise **boltccl** first | the adapter maps operations; it does not implement them |
| "vLLM hangs when the headless worker dies" | upstream **vLLM** | the executor has no liveness check; there is no BoltCCL frame in the stuck stacks |
| "Exo does not find the other Mac" | the exo integration or the network, not boltccl | discovery is Exo's; see the Thunderbolt IPv6 entry |
| "add a `torch.Tensor` overload to the C++ API" | not boltccl, not in any adapter's core | a framework type never enters the runtime; the adapter converts to a `BufferView` |
| "make the vLLM adapter call into torch-boltccl" | not allowed | adapters must not require each other |
| "work around a BoltCCL bug inside the PyTorch adapter" | fix it in **boltccl**, then update the adapter | the adapter is not patched around a runtime defect |

## What does not belong in the core runtime

Anything that names a framework, a model, a layer or a placement; discovery of peers; model loading; scheduling; framework error types; and anything only one adapter needs. If you are unsure, open an issue in the repository you think owns it and describe the use first.

## How the adapters depend on BoltCCL without depending on each other

Each adapter wheel contains its own statically linked libboltccl and talks to it through the C ABI only. The adapters do not import each other, and installing one does not install another. The shared contract is small and explicit: the C ABI version for what is linked, and the wire protocol version for what ranks exchange. A peer with a different wire protocol version is rejected at connect time ([versioning](../reference/versioning.md)).

## Documentation

Document a feature in the repository that owns it. The ecosystem overview and the compatibility matrix live in boltccl and are linked from the adapters; do not copy them. When you change a version, an interface or a supported configuration, update that repository's `compatibility.json` and the pages that quote it in the same pull request.
