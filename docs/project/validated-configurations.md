# Validated configurations

Configurations that were actually exercised, not a benchmark report. Detailed evidence is in the [validation reports](../validation/index.md). "Release-candidate artifacts" means the published 0.6.0rc1 archives were used and "release artifacts" the published 0.6.0 archives, not a local build.

| Configuration | What was run | Result |
|---|---|---|
| Linux, loopback (several processes on one host) | the full test suite (CTest), world sizes 1 to 4, mixed point-to-point and collective traffic, failure and lifecycle tests, AddressSanitizer/UndefinedBehaviorSanitizer and ThreadSanitizer builds | passed (the host-only build 74 of 74 CTest cases and the CUDA 13 build 86 of 86 on Linux, rechecked on the development branch after the release candidate with no core change) |
| macOS, loopback | the full test suite | passed (74 of 74 CTest cases, rechecked after the release candidate) |
| Linux CUDA host with macOS, direct Thunderbolt 4 link, host buffers | release-candidate artifacts, both rank orientations | passed in both orientations; link health unchanged |
| Linux CUDA with macOS Metal shared memory | release-candidate artifacts; CUDA staged through pinned host memory on one side and Metal shared memory on the other; both orientations | passed in both orientations; link health unchanged |
| Two Linux machines over a physical network | not part of the recorded validation | not claimed |
| Linux CUDA with macOS Metal, native Verbs transport (experimental), 4096-byte slots | earlier revisions (BCCL-4, BCCL-5, hub) and the development evaluation; see the [0.9.0 validation page](../validation/0.9.0.md) | qualified with limits earlier; no integrity campaign at the release pins; the performance qualification is NOT PASS |
| the same, 16384-byte slots (experimental, waiver) | validation lifetimes, matched performance evaluation and 20 clean lifetimes of the integrity campaign at the release pins | the campaign **failed at lifetime 21** (K01-class); framework and confirmation stages not run |

Adapter-level configurations (PyTorch DDP, vLLM pipeline parallelism, exo heterogeneous pipelines) are listed on the adapters' pages: [torch-boltccl](https://boltccl.tensorsofthewall.com/projects/torch/en/latest/project/validated-configurations.html), [vllm-boltccl](https://boltccl.tensorsofthewall.com/projects/vllm/en/latest/project/validated-configurations.html), [exo-boltccl](https://boltccl.tensorsofthewall.com/projects/exo/en/latest/project/validated-configurations.html). The versions that were used together are in the [compatibility matrix](../reference/compatibility-matrix.md).
