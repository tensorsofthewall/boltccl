/* The smallest C consumer of an installed BoltCCL: prints the version information the library reports.
 * Build: see docs/getting-started/install.md (CMake find_package or pkg-config). */
#include <stdint.h>
#include <stdio.h>

#include <boltccl/boltccl.h>
#include <boltccl/version.h>

int main(void)
{
    uint32_t abi = 0, major = 0, minor = 0, patch = 0;
    if (boltcclGetAbiVersion(&abi) != BOLTCCL_SUCCESS || boltcclGetPackageVersion(&major, &minor, &patch) != BOLTCCL_SUCCESS)
    {
        fprintf(stderr, "could not query the BoltCCL version\n");
        return 1;
    }
    printf("BoltCCL %s (package %u.%u.%u, C ABI %u)\n", BOLTCCL_VERSION_STRING, major, minor, patch, abi);
    return 0;
}
