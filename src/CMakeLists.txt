# The BoltCCL libraries: the core C++ library (boltccl), the C ABI shim (boltccl_c) and the optional CUDA memory provider (boltccl_cuda).
# Options, the native Verbs search and enable_language() are done in the root file. Archives land in the top of the build tree.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")

add_library(boltccl STATIC
    transport/tcp.cpp
    core/world.cpp
    core/tcp_world.cpp
    core/peer_capabilities.cpp
    core/chunk_plan.cpp
    core/staging_pool.cpp
    core/tensor_comm_worker.cpp
    core/types.cpp
    core/buffer.cpp
    core/communicator.cpp
    core/rank_directory.cpp
    core/wire_protocol.cpp
    core/bootstrap_config.cpp
    core/connection_manager.cpp
    core/legacy_environment.cpp
    core/nrank_collectives.cpp
    core/collective_protocol.cpp
    core/collective_plan.cpp
    transport/verbs/link.cpp
    transport/verbs/link_wire.cpp
    transport/verbs/stream_transport.cpp
    transport/verbs/peer_session.cpp
    transport/verbs/hub.cpp
    transport/verbs/hub_wire.cpp
    transport/verbs/bootstrap.cpp
    transport/verbs/native_config.cpp
    transport/verbs/native/native_verbs.cpp
    collectives/barrier.cpp
    collectives/broadcast.cpp
    collectives/all_gather.cpp
    collectives/reduction.cpp
    collectives/reduce.cpp
    collectives/all_reduce.cpp
    collectives/reduce_scatter.cpp
    collectives/ring_trace.cpp
    collectives/ring_executor.cpp
    collectives/all_gather_ring.cpp
    collectives/reduce_scatter_ring.cpp
    collectives/all_reduce_ring.cpp
    collectives/all_gather_pipelined.cpp
    collectives/reduce_scatter_pipelined.cpp
    collectives/all_reduce_pipelined.cpp
    collectives/algorithm_selector.cpp
    collectives/hetero_allreduce.cpp
)


if(BOLTCCL_ENABLE_NATIVE_VERBS)
    target_sources(boltccl PRIVATE transport/verbs/native/verbs_adapter.cpp)
    target_compile_definitions(boltccl PRIVATE BOLTCCL_HAVE_NATIVE_VERBS=1)
    if(BOLTCCL_NATIVE_VERBS_ROOT)
        target_include_directories(boltccl PRIVATE ${BOLTCCL_NATIVE_VERBS_INCLUDE_DIR})
    endif()
    target_link_libraries(boltccl PUBLIC ${BOLTCCL_NATIVE_VERBS_LIBRARY})
endif()

if(BOLTCCL_ENABLE_RING_TRACE)
    # PUBLIC: every consumer (tests, tools, benchmarks) must agree on
    # this macro's value, since ring_trace.hpp's declarations differ
    # by branch depending on it — a mismatched definition between
    # translation units would be an ODR violation.
    target_compile_definitions(boltccl
        PUBLIC
            BOLTCCL_ENABLE_RING_TRACE
    )
endif()

target_include_directories(boltccl
    PUBLIC
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

# src/core/world.cpp needs ring_executor.hpp (World::ring_executor_'s
# complete type); ring_executor.hpp/.cpp are not part of the public
# API — this path is private to the library build, not
# installed/exported.
target_include_directories(boltccl
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src/collectives
)

# The legacy synchronous two-rank World API, the collectives built on it and the TCP transport interface (<boltccl/world.hpp>,
# <boltccl/tcp_world.hpp>, <boltccl/collectives.hpp>, <boltccl/tcp.hpp>) are internal: they live in src/internal and are not installed.
# The library gets the directory PRIVATE; the in-tree tests, benchmarks and tools add it themselves.
target_include_directories(boltccl
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src/internal
)

target_link_libraries(boltccl
    PUBLIC
        Threads::Threads
)

target_compile_features(boltccl
    PUBLIC
        cxx_std_17
)

# The installed static library may be linked into shared objects (e.g.
# out-of-tree framework adapters), so it must be position-independent.
set_target_properties(boltccl PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(MSVC)
    target_compile_options(boltccl PRIVATE /W4)
else()
    target_compile_options(boltccl PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

if(BOLTCCL_ENABLE_CUDA)
    # Optional installable CUDA memory-provider component. Contains only
    # what boltccl::register_cuda_support() needs and depends solely on the
    # public boltccl headers; core `boltccl` stays CUDA-free. The private
    # header cuda_external_async_backend.hpp is NOT installed.
    add_library(boltccl_cuda STATIC
        cuda/cuda_external_async_backend.cu
        cuda/cuda_memory_provider.cu
    )
    target_include_directories(boltccl_cuda PRIVATE
        ${PROJECT_SOURCE_DIR}/src/cuda
    )
    target_link_libraries(boltccl_cuda
        PUBLIC boltccl
        PRIVATE $<IF:$<BOOL:${BOLTCCL_CUDA_STATIC_RUNTIME}>,CUDA::cudart_static,CUDA::cudart>
    )
    set_target_properties(boltccl_cuda PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
        POSITION_INDEPENDENT_CODE ON
    )
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set_target_properties(boltccl_cuda PROPERTIES CUDA_ARCHITECTURES native)
    endif()
endif()


# --------------------------------------------------------------------------- The stable C ABI shim (docs/reference/c-abi.md). include/boltccl/boltccl.h plus the
# symbols of BoltCCL::boltccl_c are the ABI; BoltCCL::boltccl stays the C++ target. The shim is written in C++ internally, wraps the final asynchronous runtime
# and reimplements nothing. A host-only build and a CUDA build export the SAME symbol set (boltcclRegisterCudaSupport exists in both; the host-only one
# returns BOLTCCL_UNSUPPORTED). ---------------------------------------------------------------------------
add_library(boltccl_c STATIC
    c_api/c_core.cpp
    c_api/c_work.cpp
    c_api/c_bootstrap.cpp
    c_api/c_ops.cpp
)
set_target_properties(boltccl_c PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(boltccl_c
    PUBLIC
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src/c_api
)
target_link_libraries(boltccl_c PUBLIC boltccl Threads::Threads)

target_compile_definitions(boltccl_c PRIVATE
    BOLTCCL_PACKAGE_VERSION_MAJOR=${PROJECT_VERSION_MAJOR}
    BOLTCCL_PACKAGE_VERSION_MINOR=${PROJECT_VERSION_MINOR}
    BOLTCCL_PACKAGE_VERSION_PATCH=${PROJECT_VERSION_PATCH}
)
if(MSVC)
    target_compile_options(boltccl_c PRIVATE /W4)
else()
    target_compile_options(boltccl_c PRIVATE -Wall -Wextra -Wpedantic)
endif()
# A pure C consumer links this static library without CMake knowing it contains C++: carry the C++ runtime in the exported link interface (libstdc++ on
# GNU/Linux, libc++ on macOS) so no consumer ever guesses -lstdc++ / -lc++.
set(BOLTCCL_CXX_RUNTIME_LIBS "")
foreach(_lib IN LISTS CMAKE_CXX_IMPLICIT_LINK_LIBRARIES)
    if(_lib MATCHES "^(stdc\\+\\+|c\\+\\+|c\\+\\+abi|supc\\+\\+)$")
        list(APPEND BOLTCCL_CXX_RUNTIME_LIBS ${_lib})
    endif()
endforeach()
if(BOLTCCL_ENABLE_CUDA)
    target_compile_definitions(boltccl_c PRIVATE BOLTCCL_C_WITH_CUDA)
    target_link_libraries(boltccl_c PUBLIC boltccl_cuda)
endif()
# Declared after every static dependency: the C++ runtime must follow the archives that need it (a toolchain whose libstdc++.so is a linker script over
# libstdc++_nonshared.a, such as the manylinux gcc toolsets, resolves archive members only for symbols already undefined at that point).
if(BOLTCCL_CXX_RUNTIME_LIBS)
    # install-only: in the build tree CMake already links in-tree C targets with the C++ driver
    target_link_libraries(boltccl_c INTERFACE "$<INSTALL_INTERFACE:${BOLTCCL_CXX_RUNTIME_LIBS}>")
endif()

