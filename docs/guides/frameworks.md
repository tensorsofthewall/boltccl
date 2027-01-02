# Frameworks and the native transport (0.9.0)

This page says which framework integrations were validated with the native Thunderbolt-RDMA transport, which were not, and what to set. It applies only to a host where the Thunderbolt-RDMA driver was deliberately installed and activated; everywhere else BoltCCL uses TCP, and nothing on this page changes that.

## Adapter releases that carry BoltCCL 0.9.0

Each adapter links its own copy of BoltCCL into the wheel. The adapter releases prepared with BoltCCL 0.9.0 are **torch-boltccl 0.4.0**, **exo-boltccl 0.6.0** and **vllm-boltccl 0.4.0** (the same adapters as torch-boltccl, exo-boltccl and vllm-boltccl, renamed; the import names are unchanged). The wheels published earlier contain an older BoltCCL (0.7.x) and use TCP only; installing BoltCCL 0.9.0 does not change them.

- **torch-boltccl and exo-boltccl** carry two compiled modules: a TCP-only one and one linked against the native-capable BoltCCL. The native-capable module is loaded only where the system RDMA library loads, and BoltCCL's default profile still uses native transport only on an activated Thunderbolt-RDMA host; everywhere else they use TCP exactly as before. Experimental, as described below. The native path **through these wheels** has not been run on hardware; the evidence below is for the library and for source builds of the adapters.
- **vllm-boltccl** is built against the TCP-only BoltCCL: no native code, and `BOLTCCL_TRANSPORT=native` fails closed.

## Validated with native: PyTorch and Exo (non-hub)

What was tested, and only this: one machine pair (a Linux host with an NVIDIA GPU and an Apple silicon Mac mini), two ranks, the default profile (16 KiB slots, receive ring 160), the non-hub native transport, with the PyTorch and Exo adapters. The evidence was collected on earlier release-candidate trees of BoltCCL and the driver (`b94f19b` and `395d77a`), not on the 0.9.0 source heads; the 0.9.0 preparation added the selection policy, the packaging and the documentation on top of the library revision tested earlier, and the release sources have not been put through that qualification again (the [validation page](../validation/0.9.0.md) records the revisions and the results). The PyTorch and Exo adapter cells of the framework functional stage passed. PyTorch was also measured against TCP (PyTorch DDP, CUDA on Linux and MPS on the Mac, adapter development revision `b569c68`, eight paired sessions): a training-style workload that waits on the link often was about 7% faster in the three valid sessions out of eight (median ratio 0.9342), and a lean, bulk-throughput-bound step was not faster (median 1.0556, inside the allowed 1.10). Exo has functional validation only, no performance claim. These are results for that pair; do not expect them elsewhere.

Unchanged limits apply: see [Known limits](native-quickstart.md) (unexplained receive errors, abrupt loss can need a full teardown, a reboot or a power cycle).

## Not supported with native: vLLM and the multi-communicator hub

vLLM with the native transport, and the opt-in native multi-communicator hub (`BOLTCCL_NATIVE_MULTI=1`), are **deferred**, not validated for this release. vLLM is supported on TCP only. The hub and native vLLM remain experimental and opt-in; earlier runs showed teardown timeouts in hub-enabled, abruptly ended lifetimes (see the validation page).

**If you build the vLLM adapter from source against BoltCCL 0.9.0 and run it on a host where Thunderbolt-RDMA is activated, set `BOLTCCL_TRANSPORT=tcp` in the environment of every vLLM process on both hosts.** The reason: with the transport unset, 0.9.0 prefers native on an activated host, and vLLM is not validated on it. On a host where the driver is not activated the setting changes nothing (TCP is used anyway), so it is safe to set it everywhere. Remember that while the DMA transport is armed the Thunderbolt IP interface carries no TCP traffic: the TCP route then needs another network between the ranks (see the [native guide](native-verbs.md)).

## What to set for PyTorch and Exo on an activated host

Nothing is required on a Linux host with one `tbrdma*` device. On a Mac with several Thunderbolt RDMA devices (`rdma_en*`), set `BOLTCCL_VERBS_DEVICE=<the device of the cabled port>` once for the user or service that runs the workload, and wait until that port reports `PORT_ACTIVE` before starting it ([quickstart](native-quickstart.md)). To stay on TCP whatever the host state, set `BOLTCCL_TRANSPORT=tcp`.
