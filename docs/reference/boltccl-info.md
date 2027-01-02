# boltccl-info

`boltccl-info` is a small read-only tool installed with BoltCCL (in `bin/` of every install prefix and release archive). It prints the version, the interface versions, the platform and the memory providers that were compiled in. It opens no sockets, starts no threads and reads no configuration, so it is always safe to run. **It is the first command to run when something about the runtime looks wrong.**

```text
$ boltccl-info
BoltCCL 0.9.0
Package version:   0.9.0
C ABI version:     1
Wire protocol:     4
Platform:          linux x86_64
Memory providers:  host, cuda
```

`boltccl-info --json` prints the same information as one JSON object, for scripts and bug reports:

```json
{"public_version": "0.9.0", "package_version": "0.9.0", "c_abi": 2, "wire_protocol": 4, "os": "linux", "arch": "x86_64", "providers": {"host": true, "cuda": true, "metal_shared": false}}
```

## Fields

| Field | Meaning | What to compare |
|---|---|---|
| public version (`BoltCCL 0.9.0`) | the release name (`0.9.0`; a release candidate carries an `rcN` suffix) | what you intended to install |
| package version | the numeric `major.minor.patch` of the CMake package and `boltcclGetPackageVersion` | the minimum an adapter requires |
| C ABI version | the stable binary interface (`BOLTCCL_C_ABI_VERSION`) | must match what a consumer was built against |
| wire protocol | what ranks exchange on the network | **must be equal on every rank** |
| platform | operating system and CPU architecture the library was built for | the machine you run on |
| memory providers | `host`, `cuda`, `metal_shared`: the buffer kinds this build can move | `cuda` must be listed to move CUDA buffers |

`providers` reports what is compiled in, not what the machine has: `cuda` can be true on a machine without a GPU. The same strings are available to programs through the installed `boltccl/version.h` (`BOLTCCL_VERSION_STRING`, `BoltCCL_VERSION_MAJOR`, `BoltCCL_VERSION_MINOR`, `BoltCCL_VERSION_PATCH`) and `boltcclGetAbiVersion` / `boltcclGetPackageVersion`.

Adapters report the BoltCCL they were built with in their own diagnostics (`python -m torch_boltccl.info`, `python -m vllm_boltccl.info`); compare those fields with the `boltccl-info` output of the release you expect. See [diagnostics](../guides/diagnostics.md) and [versioning](versioning.md).
