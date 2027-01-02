# License and third-party software

boltccl is licensed under the Apache License, Version 2.0. The full text is in the `LICENSE` file at the repository root. Copyright 2026 Sandesh Bharadwaj.

Contributions are accepted under the same license (Apache-2.0, section 5).

## What BoltCCL contains

BoltCCL contains no vendored third-party source code and no copied or adapted third-party code. The source tree builds with a C++17 compiler and CMake. CUDA support (optional) uses the CUDA Toolkit's runtime: the torch-boltccl and vllm-boltccl wheels link it as a shared library supplied by PyTorch's own NVIDIA packages and ship no NVIDIA library, while the CUDA 13 core archives and the exo-boltccl wheel link the static CUDA runtime (`libcudart_static.a`) into BoltCCL's own binaries. The static runtime is listed as distributable in Attachment A of the NVIDIA CUDA Toolkit licence agreement, which asks for no notice file but requires that the software adds material functionality and is distributed on terms consistent with that agreement; no NVIDIA file is shipped separately. Metal support uses system frameworks on macOS.

The installed prefix contains BoltCCL's own static libraries and headers. Because the libraries are static, a program or package that links BoltCCL embeds BoltCCL code; such a package must carry BoltCCL's license text (see the torch-boltccl and exo-boltccl pages).

## Benchmark suite

The Python benchmark suite (`benchmarks/suite`) contains no vendored third-party code. It imports PyYAML (MIT licence) to read configuration files, and optionally matplotlib (matplotlib licence) for static plots; you install them yourself and they are not redistributed with BoltCCL. The framework benchmark providers in the adapter repositories additionally use `psutil` (BSD-3-Clause) when it is installed in the framework environment. The generated HTML report is a single self-contained file with no external scripts, styles or fonts.

## Documentation build

The documentation toolchain (Sphinx, MyST, Furo, Breathe, Doxygen and their dependencies) is used only to build the documentation and is not redistributed with BoltCCL. The pinned versions are in `docs/requirements.txt`.

## Notices

No third-party `NOTICE` file or third-party license bundle is required for BoltCCL, because it redistributes no third-party code. A `NOTICE` file is not provided.
