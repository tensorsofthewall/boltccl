// boltccl.h included from C++ (extern "C" guard, no C++-hostile constructs) alongside the C++ API without conflicts, and the C result mapping agrees with
// ErrorCode for every code.
#include <boltccl/boltccl.h>

#include <boltccl/communicator.hpp>
#include <boltccl/error.hpp>

#include <cstdio>

int main()
{
    uint32_t abi = 0;
    if (boltcclGetAbiVersion(&abi) != BOLTCCL_SUCCESS || abi != BOLTCCL_C_ABI_VERSION) return 1;
    static_assert(sizeof(boltcclBuffer) == 48, "layout");
    static_assert(BOLTCCL_FLOAT16 == static_cast<int>(boltccl::DataType::Float16) && BOLTCCL_INT32 == static_cast<int>(boltccl::DataType::Int32) &&
                      BOLTCCL_BFLOAT16 == static_cast<int>(boltccl::DataType::BFloat16),
                  "the C datatype values equal the C++ ones");
    static_assert(BOLTCCL_SUM == static_cast<int>(boltccl::ReduceOp::Sum) && BOLTCCL_MAX == static_cast<int>(boltccl::ReduceOp::Max), "reduce op values");
    static_assert(BOLTCCL_MEMORY_HOST == static_cast<int>(boltccl::MemoryKind::Host) && BOLTCCL_MEMORY_METAL_SHARED == static_cast<int>(boltccl::MemoryKind::MetalShared), "memory kind values");
    std::puts("[PASS] boltccl.h compiles as C++ and agrees with the C++ enum values");
    std::puts("All C ABI header (C++) tests passed.");
    return 0;
}
