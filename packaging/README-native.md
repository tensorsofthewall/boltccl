# BoltCCL native release archive

This archive is an installed BoltCCL prefix: headers, static libraries, the CMake package and pkg-config metadata, and the `boltccl-info` tool.

```
include/boltccl/        public headers (C++ API and the stable C ABI, boltccl.h)
lib/libboltccl.a        C++ runtime
lib/libboltccl_c.a      stable C ABI shim
lib/libboltccl_cuda.a   CUDA memory provider (CUDA archives only)
lib/cmake/BoltCCL/      CMake package
lib/pkgconfig/        pkg-config file
bin/boltccl-info        prints the version, ABI, wire protocol, platform and memory providers
LICENSE
```

**Two variants.** `boltccl-<version>-<platform>.tar.gz` is TCP-only: it has no dependency beyond the system C++ runtime and works on any host. `boltccl-<version>-<platform>-native.tar.gz` also contains the experimental native Thunderbolt-RDMA transport; it needs the system Verbs library (`libibverbs.so.1` from rdma-core on Linux) at run time and at link time (`pkg-config` and the CMake package add it), but it still uses **TCP unless** the Thunderbolt-RDMA driver is installed, deliberately activated and a device is published. Choose the TCP-only archive if you do not use Thunderbolt-RDMA. `share/boltccl/BUILDINFO.json` records `native_verbs`.

Use it by extracting it anywhere and pointing your build at the extracted directory:

```
cmake -S app -B build -DCMAKE_PREFIX_PATH=/path/to/boltccl-<version>-<platform>
```

```cmake
find_package(BoltCCL CONFIG REQUIRED)
target_link_libraries(app PRIVATE BoltCCL::boltccl)      # C++ API
target_link_libraries(app PRIVATE BoltCCL::boltccl_c)    # stable C ABI
```

or, without CMake, `pkg-config --cflags --libs boltccl` with `PKG_CONFIG_PATH=<prefix>/lib/pkgconfig`.

Run `bin/boltccl-info` (or `bin/boltccl-info --json`) to check what you have. CUDA archives need the CUDA Toolkit (13.x) on the machine that links against them; the macOS archive uses the Metal shared-memory provider. Linux archives are built in a manylinux_2_28 environment and need glibc 2.28 or newer.

Documentation: https://boltccl.tensorsofthewall.com/ Source and issues: https://github.com/tensorsofthewall/boltccl Licence: Apache-2.0.
