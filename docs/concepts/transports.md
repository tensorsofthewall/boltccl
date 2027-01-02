# Transports

BoltCCL separates the control plane and the data plane so that TCP is one implementation of a `Transport` interface, not an architectural assumption.

## What exists

| Component | Status |
|---|---|
| `Transport` interface (`include/boltccl/transport.hpp`) | implemented |
| `TcpTransport` | implemented; the default |
| [Native Verbs transport](native-verbs-transport.md) | experimental, preferred for two ranks where the Thunderbolt-RDMA driver is activated (TCP otherwise); tested on one Linux and macOS pairing with open issues: see the [guide](../guides/native-verbs.md) |
| `PeerCapabilities` exchange and `negotiate()` | implemented |

BoltCCL is not an RDMA driver. The native Verbs transport uses a Verbs device that something else provides, and no claim is made that it works on hardware other than the one pairing it was qualified on. There is no Windows transport. The Thunderbolt 4 support described in these documents is ordinary TCP over a Thunderbolt-bridged network interface ([Thunderbolt link guide](../guides/thunderbolt-link.md)).

## The Transport seam

`Transport` offers `send` and `recv` with an exact-byte-count contract and a `capabilities()` description (reliable, ordered, zero-copy, registered-memory, direct-device-memory, preferred alignment, maximum in-flight). Code above the interface branches on capabilities, never on a transport's concrete type, so there is no `if (transport == TCP)` in transfer-scheduling code. The public signatures avoid POSIX-specific types, which is a design intention for portability; only Linux and macOS are built and tested.

## Capability negotiation

When a connection is set up, ranks exchange a `PeerCapabilities` record once over the control connection: wire protocol version, operating system, advertised transports, advertised memory backends, advertised asynchronous capabilities, and chunk and alignment hints. `negotiate()` picks a transport from what this build actually implements (never a claimed-but-unimplemented capability) and reports the common memory backends as information.

## Platforms

Linux (x86-64) and macOS (arm64 and x86-64) are the supported platforms for the C ABI layout checks; the validated hardware pairing is a Linux/NVIDIA host and an Apple-silicon Mac (see [Platform capabilities](../reference/platform-capabilities.md)). Only IPv4 endpoints are supported.

## Where adapters come in

Framework users reach this transport through an adapter that statically links libboltccl and maps its framework's communication API onto it: the architecture of [torch-boltccl](https://boltccl.tensorsofthewall.com/projects/torch/en/latest/concepts/architecture.html), [vllm-boltccl](https://boltccl.tensorsofthewall.com/projects/vllm/en/latest/concepts/architecture.html) and [exo-boltccl](https://boltccl.tensorsofthewall.com/projects/exo/en/latest/concepts/architecture.html) shows what each one translates. None of them adds a transport or an algorithm.
