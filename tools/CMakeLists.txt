# Command-line tools: boltccl-info (installed) and the smoke and diagnostic programs. Executables land in the top of the build tree.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")

# <boltccl/world.hpp>, tcp_world.hpp, collectives.hpp and tcp.hpp are internal (not installed); in-tree code finds them here.
include_directories(${PROJECT_SOURCE_DIR}/src/internal)

# boltccl-info: a tiny read-only tool that prints the installed version, C ABI, wire protocol, platform and memory providers.
add_executable(boltccl_info boltccl_info.cpp)
set_target_properties(boltccl_info PROPERTIES OUTPUT_NAME boltccl-info)
target_link_libraries(boltccl_info PRIVATE boltccl_c)
target_include_directories(boltccl_info PRIVATE ${PROJECT_BINARY_DIR}/generated)
if(BOLTCCL_ENABLE_CUDA)
    target_compile_definitions(boltccl_info PRIVATE BOLTCCL_INFO_CUDA)
endif()
if(BOLTCCL_ENABLE_METAL)
    target_compile_definitions(boltccl_info PRIVATE BOLTCCL_INFO_METAL)
endif()

add_executable(boltccl_world_smoke
    boltccl_world_smoke.cpp
)

target_link_libraries(boltccl_world_smoke
    PRIVATE
        boltccl
)

if(MSVC)
    target_compile_options(boltccl_world_smoke PRIVATE /W4)
else()
    target_compile_options(boltccl_world_smoke PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_executable(boltccl_barrier_smoke
    boltccl_barrier_smoke.cpp
)

target_link_libraries(boltccl_barrier_smoke
    PRIVATE
        boltccl
)

if(MSVC)
    target_compile_options(boltccl_barrier_smoke PRIVATE /W4)
else()
    target_compile_options(boltccl_barrier_smoke PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_executable(boltccl_broadcast_smoke
    boltccl_broadcast_smoke.cpp
)

target_link_libraries(boltccl_broadcast_smoke
    PRIVATE
        boltccl
)

if(MSVC)
    target_compile_options(boltccl_broadcast_smoke PRIVATE /W4)
else()
    target_compile_options(boltccl_broadcast_smoke PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_executable(boltccl_all_gather_smoke
    boltccl_all_gather_smoke.cpp
)

target_link_libraries(boltccl_all_gather_smoke
    PRIVATE
        boltccl
)

if(MSVC)
    target_compile_options(boltccl_all_gather_smoke PRIVATE /W4)
else()
    target_compile_options(boltccl_all_gather_smoke PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_executable(boltccl_reduce_smoke
    boltccl_reduce_smoke.cpp
)

target_link_libraries(boltccl_reduce_smoke
    PRIVATE
        boltccl
)

if(MSVC)
    target_compile_options(boltccl_reduce_smoke PRIVATE /W4)
else()
    target_compile_options(boltccl_reduce_smoke PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_executable(boltccl_all_reduce_smoke
    boltccl_all_reduce_smoke.cpp
)

target_link_libraries(boltccl_all_reduce_smoke
    PRIVATE
        boltccl
)

if(MSVC)
    target_compile_options(boltccl_all_reduce_smoke PRIVATE /W4)
else()
    target_compile_options(boltccl_all_reduce_smoke PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_executable(boltccl_reduce_scatter_smoke
    boltccl_reduce_scatter_smoke.cpp
)

target_link_libraries(boltccl_reduce_scatter_smoke
    PRIVATE
        boltccl
)

if(MSVC)
    target_compile_options(boltccl_reduce_scatter_smoke PRIVATE /W4)
else()
    target_compile_options(boltccl_reduce_scatter_smoke PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

# Diagnostic only — dumps the
# internal ring trace (see ring_trace.hpp) for a handful of
# ReduceScatter invocations. Builds fine without
# BOLTCCL_ENABLE_RING_TRACE, but prints no events in that case (every
# ring_trace_* call is a no-op).
add_executable(boltccl_ring_trace_dump
    boltccl_ring_trace_dump.cpp
)

target_link_libraries(boltccl_ring_trace_dump
    PRIVATE
        boltccl
)

# reduce_scatter_internal.hpp / ring_executor.hpp / ring_trace.hpp are
# not part of the public API — this path is private to this one
# diagnostic target, not installed/exported.
target_include_directories(boltccl_ring_trace_dump
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src/collectives
)

if(MSVC)
    target_compile_options(boltccl_ring_trace_dump PRIVATE /W4)
else()
    target_compile_options(boltccl_ring_trace_dump PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

