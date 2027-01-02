# Architecture

BoltCCL is a C++17 collective-communication runtime with a stable C ABI. It moves tensors between heterogeneous machines (for example a Linux host with an NVIDIA GPU and a Mac) over TCP, including a direct Thunderbolt 4 link. It is a transport and collectives library only: it has no notion of models, layer placement or any machine-learning framework.

## Layers

```
consumers (out of tree): torch-boltccl, vllm-boltccl, exo-boltccl, applications
        |
C ABI v2    include/boltccl/boltccl.h, target BoltCCL::boltccl_c (C11, no CUDA/Metal/C++ in the header)
        |
core library    include/boltccl/*.hpp, target BoltCCL::boltccl
   Communicator, Work, BufferView, errors
   N-rank control plane, lazily opened data connections
   collective planner and algorithms
   transfer workers, staging pool, chunk pipeline
   Transport interface, TcpTransport
        |
optional device components
   CUDA memory provider (BoltCCL::boltccl_cuda)       Metal-shared buffers need no extra component
```

The outer layers depend on the inner ones, never the reverse.

## What stays out of the core

The headers and sources of the core (`include/boltccl/`, `src/core/`, `src/transport/`, `src/collectives/`, `src/c_api/`) have no dependency on CUDA, Metal, Objective-C or any ML framework. Device-specific code is optional and enabled at build time (`BOLTCCL_ENABLE_CUDA`, `BOLTCCL_ENABLE_METAL`). The C shim only calls a framework-neutral registration hook for CUDA; it never includes a CUDA header.

Framework integrations are separate projects that link an installed BoltCCL package and are independent of each other: [torch-boltccl](https://github.com/tensorsofthewall/torch-boltccl) (a PyTorch `torch.distributed` backend), [vllm-boltccl](https://github.com/tensorsofthewall/vllm-boltccl) (a vLLM platform plugin with its own bundled backend over the C ABI) and [exo-boltccl](https://github.com/tensorsofthewall/exo-boltccl) (an exo pipeline data plane over the C ABI). None of them depends on another; see the [ecosystem overview](../project/ecosystem.md). If a consumer seems to need a framework-specific feature, the right change is a missing generic primitive in BoltCCL, never a framework concept in the core (see {doc}`../adr/0001-framework-neutral-core`).

## Data path

For a send, the application describes a buffer (`BufferView`) and the memory provider for its kind makes the bytes reachable by the transport:

```text
Host buffer          -------------------------------------> transport (TCP) ---> peer
Metal-shared buffer  (CPU-visible unified memory) ---------> transport (TCP) ---> peer
CUDA buffer          device -> pinned host staging -------> transport (TCP) ---> peer
                     (own copy stream, chunked, overlapped with the network)
```

Receives run the same path in reverse. There is no direct CUDA-to-Metal DMA: a CUDA to Metal transfer is device to pinned host memory on the Linux side, TCP, and then the Mac writes into unified memory that the Metal GPU can read. See [memory providers](memory-providers.md) and [heterogeneous communication](heterogeneous-communication.md).

## Public interfaces

- **C++ API** (`BoltCCL::boltccl`): `Communicator`, `Work`, `BufferView`, `CommunicatorOptions`, structured errors. It is a source-level API, not an ABI promise. See the [C++ API overview](../reference/cpp-api-overview.md).
- **C ABI v2** (`BoltCCL::boltccl_c`): the stable interface for other languages and for consumers that must not depend on the C++ ABI. See [C ABI v2](../reference/c-abi.md).

The package also contains a legacy synchronous two-rank `World` API used by benchmarks. New code uses `Communicator`. The supported surface is defined in the [public API boundary](../reference/api-boundary.md).

## Key design properties

- **Non-owning buffers.** A `BufferView` describes memory the caller owns ({doc}`../adr/0002-non-owning-buffer-view`).
- **Nonblocking submission.** Every post returns a `Work` immediately ({doc}`../adr/0008-nonblocking-submission-without-group-calls`).
- **Explicit bootstrap.** BoltCCL never discovers peers; the application supplies every rank's endpoints ({doc}`communicators`).
- **Independent ordering domains.** Collectives and point-to-point traffic never share a byte stream ({doc}`ordering-domains`).
- **Explicit compatibility.** The package version, the C ABI version and the wire protocol version are separate ([versioning](../reference/versioning.md)).

## Adapters

The layers above are the runtime only. How PyTorch, vLLM and Exo use it is described in the architecture pages of [torch-boltccl](https://boltccl.tensorsofthewall.com/projects/torch/en/latest/concepts/architecture.html), [vllm-boltccl](https://boltccl.tensorsofthewall.com/projects/vllm/en/latest/concepts/architecture.html) and [exo-boltccl](https://boltccl.tensorsofthewall.com/projects/exo/en/latest/concepts/architecture.html). Each adapter depends on this runtime through the C ABI and on no other adapter.
