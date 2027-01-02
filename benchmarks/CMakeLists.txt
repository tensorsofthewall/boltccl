# Benchmarks, probes and the device tensor backends they share with the tests (benchmarks/tensor; the installed CUDA memory provider is in src/).
# Executables and archives land in the top of the build tree.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")

# <boltccl/world.hpp>, tcp_world.hpp, collectives.hpp and tcp.hpp are internal (not installed); in-tree code finds them here.
include_directories(${PROJECT_SOURCE_DIR}/src/internal)

add_library(boltccl_tensor_backend STATIC
    tensor/tensor_backend.cpp
    tensor/host_backend.cpp
    tensor/tensor_backend_capabilities.cpp
)

if(BOLTCCL_ENABLE_CUDA)
    target_sources(boltccl_tensor_backend PRIVATE
        tensor/cuda_backend.cu
        tensor/cuda_chunked_async_backend.cu
        tensor/cuda_bucket_compute.cu
        tensor/cuda_reduce_backend.cu
    )
endif()

if(BOLTCCL_ENABLE_CUDA)
    target_link_libraries(boltccl_tensor_backend PUBLIC boltccl_cuda)
    # cuda_reduce_ops.cuh is shared with the CUDA memory provider; the tests include its private header directly.
    target_include_directories(boltccl_tensor_backend PUBLIC ${PROJECT_SOURCE_DIR}/src/cuda)
endif()

if(BOLTCCL_ENABLE_METAL)
    target_sources(boltccl_tensor_backend PRIVATE tensor/metal_backend.mm)
endif()

# benchmarks/ (not benchmarks/tensor/) is the public include root, so
# consumers write #include "tensor/tensor_backend.hpp" etc.
target_include_directories(boltccl_tensor_backend
    PUBLIC
        ${PROJECT_SOURCE_DIR}/benchmarks
)

target_link_libraries(boltccl_tensor_backend
    PUBLIC
        boltccl
        Threads::Threads
)

if(BOLTCCL_ENABLE_CUDA)
    # PUBLIC: tensor_backend.hpp's make_backend()/backend_kind_available()
    # behavior depends on this macro, so every consumer (tests, the
    # tensor benchmark) must agree on its value.
    target_compile_definitions(boltccl_tensor_backend PUBLIC BOLTCCL_ENABLE_CUDA)
    target_link_libraries(boltccl_tensor_backend PUBLIC CUDA::cudart)
    set_target_properties(boltccl_tensor_backend PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
    )
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set_target_properties(boltccl_tensor_backend PROPERTIES CUDA_ARCHITECTURES native)
    endif()
endif()

if(BOLTCCL_ENABLE_METAL)
    target_compile_definitions(boltccl_tensor_backend PUBLIC BOLTCCL_ENABLE_METAL)
    target_link_libraries(boltccl_tensor_backend PUBLIC "-framework Metal" "-framework Foundation")

    # ARC manages the id-typed C++ class members in metal_backend.mm
    # (MTLBuffer/MTLCommandBuffer/etc. handles) like ordinary C++
    # members -- retained on assignment, released on destruction --
    # so no manual retain/release appears in that file.
    set_source_files_properties(
        tensor/metal_backend.mm
        PROPERTIES COMPILE_FLAGS "-fobjc-arc"
    )
endif()

# -Wall/-Wextra/-Wpedantic apply to our own C++/Objective-C++ sources
# only -- CUDA sources are compiled by nvcc, whose host-side forwarding
# of these flags produces noise from NVIDIA's own headers unrelated to
# our code, so they are intentionally not applied to CUDA_LANGUAGE.
if(MSVC)
    target_compile_options(boltccl_tensor_backend PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/W4>
    )
else()
    target_compile_options(boltccl_tensor_backend PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>
        $<$<COMPILE_LANGUAGE:OBJCXX>:-Wall;-Wextra;-Wpedantic>
    )
endif()

if(BOLTCCL_ENABLE_CUDA)
    # The CUDA synchronization-audit work standalone CUDA diagnostic:
    # no BoltCCL networking or TensorBackend involvement, deliberately
    # decoupled so its timing can't be perturbed by or confused with
    # either.
    add_executable(cuda_sync_bench
        tensor/cuda_sync_bench.cu
    )

    target_link_libraries(cuda_sync_bench
        PRIVATE
            CUDA::cudart
    )

    set_target_properties(cuda_sync_bench PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
    )

    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set_target_properties(cuda_sync_bench PROPERTIES CUDA_ARCHITECTURES native)
    endif()
endif()

add_executable(tb_pingpong
    tcp_pingpong.cpp
)

target_link_libraries(tb_pingpong
    PRIVATE
        boltccl
)

if(MSVC)
    target_compile_options(tb_pingpong PRIVATE /W4)
else()
    target_compile_options(tb_pingpong PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_executable(boltccl_collective_bench
    collective_bench.cpp
)

target_link_libraries(boltccl_collective_bench
    PRIVATE
        boltccl
)

# all_gather_internal.hpp is not part of the public API — this path is
# private to this one benchmark target, not installed/exported.
target_include_directories(boltccl_collective_bench
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src/collectives
)

if(MSVC)
    target_compile_options(boltccl_collective_bench PRIVATE /W4)
else()
    target_compile_options(boltccl_collective_bench PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_executable(boltccl_tensor_transfer_bench
    tensor_transfer_bench.cpp
)

target_link_libraries(boltccl_tensor_transfer_bench
    PRIVATE
        boltccl_tensor_backend
        boltccl
)

if(MSVC)
    target_compile_options(boltccl_tensor_transfer_bench PRIVATE /W4)
else()
    target_compile_options(boltccl_tensor_transfer_bench PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_executable(boltccl_async_transfer_bench
    async_transfer_bench.cpp
)

target_link_libraries(boltccl_async_transfer_bench
    PRIVATE
        boltccl_tensor_backend
        boltccl
)

target_include_directories(boltccl_async_transfer_bench
    PRIVATE
        ${PROJECT_SOURCE_DIR}/benchmarks
)

if(MSVC)
    target_compile_options(boltccl_async_transfer_bench PRIVATE /W4)
else()
    target_compile_options(boltccl_async_transfer_bench PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

# Plain .cpp (not .cu) so it builds on every platform -- the sender
# role requires BOLTCCL_ENABLE_CUDA at runtime (checked, clear error
# otherwise), the receiver role only needs tensor_backend.hpp's
# portable backend set (host/metal-shared), exactly like
# boltccl_async_transfer_bench above.
add_executable(boltccl_cuda_overlap_bench
    cuda_overlap_bench.cpp
)

target_link_libraries(boltccl_cuda_overlap_bench
    PRIVATE
        boltccl_tensor_backend
        boltccl
)

target_include_directories(boltccl_cuda_overlap_bench
    PRIVATE
        ${PROJECT_SOURCE_DIR}/benchmarks
)

if(MSVC)
    target_compile_options(boltccl_cuda_overlap_bench PRIVATE /W4)
else()
    target_compile_options(boltccl_cuda_overlap_bench PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

# The N-rank runtime work diagnostics: N=2 regression micro-benchmark (also built by hand against older libboltccl for the A/B) and the reference
# N-rank collectives.
add_executable(communicator_n2_bench communicator_n2_bench.cpp)
target_link_libraries(communicator_n2_bench PRIVATE boltccl Threads::Threads)
add_executable(communicator_algo_bench communicator_algo_bench.cpp)
target_link_libraries(communicator_algo_bench PRIVATE boltccl Threads::Threads)
add_executable(communicator_posting_probe communicator_posting_probe.cpp)
target_link_libraries(communicator_posting_probe PRIVATE boltccl Threads::Threads)
add_executable(communicator_nrank_bench communicator_nrank_bench.cpp)
target_link_libraries(communicator_nrank_bench PRIVATE boltccl Threads::Threads)
# process-per-rank small-message latency benchmark (loopback or two hosts).
add_executable(small_message_latency small_message_latency.cpp)
target_link_libraries(small_message_latency PRIVATE boltccl Threads::Threads)
# Communicator probe: verified results for every operation, submit/wait split, raw samples (two hosts or loopback).
add_executable(communicator_probe communicator_probe.cpp)
target_link_libraries(communicator_probe PRIVATE boltccl Threads::Threads)
target_compile_definitions(communicator_probe PRIVATE PROBE_VERSION="${PROJECT_VERSION}" PROBE_BUILD_TYPE="${CMAKE_BUILD_TYPE}")
if(BOLTCCL_ENABLE_METAL)
    target_sources(communicator_probe PRIVATE probe_metal_buffer.mm)
    set_source_files_properties(probe_metal_buffer.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    target_compile_definitions(communicator_probe PRIVATE PROBE_METAL=1)
    target_link_libraries(communicator_probe PRIVATE "-framework Metal" "-framework Foundation")
endif()
if(BOLTCCL_ENABLE_CUDA)
    add_executable(communicator_probe_cuda communicator_probe.cpp)
    target_compile_definitions(communicator_probe_cuda PRIVATE PROBE_CUDA=1 PROBE_VERSION="${PROJECT_VERSION}" PROBE_BUILD_TYPE="${CMAKE_BUILD_TYPE}")
    target_link_libraries(communicator_probe_cuda PRIVATE boltccl_tensor_backend boltccl CUDA::cudart Threads::Threads)
endif()

add_executable(boltccl_hetero_allreduce_bench
    boltccl_hetero_allreduce_bench.cpp
)

target_link_libraries(boltccl_hetero_allreduce_bench
    PRIVATE
        boltccl_tensor_backend
        boltccl
)

target_include_directories(boltccl_hetero_allreduce_bench
    PRIVATE
        ${PROJECT_SOURCE_DIR}/benchmarks
)

if(MSVC)
    target_compile_options(boltccl_hetero_allreduce_bench PRIVATE /W4)
else()
    target_compile_options(boltccl_hetero_allreduce_bench PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_executable(boltccl_bucketed_allreduce_bench
    boltccl_bucketed_allreduce_bench.cpp
)

target_link_libraries(boltccl_bucketed_allreduce_bench
    PRIVATE
        boltccl_tensor_backend
        boltccl
)

target_include_directories(boltccl_bucketed_allreduce_bench
    PRIVATE
        ${PROJECT_SOURCE_DIR}/benchmarks
)

if(MSVC)
    target_compile_options(boltccl_bucketed_allreduce_bench PRIVATE /W4)
else()
    target_compile_options(boltccl_bucketed_allreduce_bench PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_executable(boltccl_async_overlap_bench
    async_overlap_bench.cpp
)

target_link_libraries(boltccl_async_overlap_bench
    PRIVATE
        boltccl
)

target_include_directories(boltccl_async_overlap_bench
    PRIVATE
        ${PROJECT_SOURCE_DIR}/benchmarks
)

if(MSVC)
    target_compile_options(boltccl_async_overlap_bench PRIVATE /W4)
else()
    target_compile_options(boltccl_async_overlap_bench PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_executable(boltccl_async_raw_transport_bench
    async_raw_transport_bench.cpp
)

target_link_libraries(boltccl_async_raw_transport_bench
    PRIVATE
        boltccl
)

# BCCL-6E: the completion-event calls of the local Verbs provider, one at a time (needs the native Verbs library; opens a device only when run).
if(BOLTCCL_ENABLE_NATIVE_VERBS)
    add_executable(verbs_event_probe verbs_event_probe.cpp)
    target_link_libraries(verbs_event_probe PRIVATE boltccl)
    if(BOLTCCL_NATIVE_VERBS_ROOT)
        target_include_directories(verbs_event_probe PRIVATE ${BOLTCCL_NATIVE_VERBS_INCLUDE_DIR})
    endif()
    target_compile_options(verbs_event_probe PRIVATE -Wall -Wextra -Wpedantic)
endif()
