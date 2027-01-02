cmake_minimum_required(VERSION 3.20)

project(
    boltccl
    VERSION 0.9.0
    DESCRIPTION "Thunderbolt Collective Communication Library"
    HOMEPAGE_URL "https://boltccl.tensorsofthewall.com"
    LANGUAGES C CXX
)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

find_package(Threads REQUIRED)

# Needed early for CMAKE_INSTALL_INCLUDEDIR, used by boltccl's PUBLIC
# include directories below so the exported target works correctly both
# from the build tree and from an installed prefix.
include(GNUInstallDirs)

# The numeric project VERSION is the CMake package version and what boltcclGetPackageVersion reports. The public release version string may carry a
# release-candidate suffix (for example 0.7.0rc1); it drives boltccl-info, the generated boltccl/version.h and the release archive names. This tree is the final release 0.7.0 (no suffix); a build can override it (-DBOLTCCL_PUBLIC_VERSION=0.7.0rc2 for a candidate).
set(BOLTCCL_PUBLIC_VERSION "${PROJECT_VERSION}" CACHE STRING "Public release version string: the project VERSION, optionally followed by rcN (for example 0.7.0rc1)")
if(NOT BOLTCCL_PUBLIC_VERSION MATCHES "^${PROJECT_VERSION_MAJOR}\\.${PROJECT_VERSION_MINOR}\\.${PROJECT_VERSION_PATCH}(rc[0-9]+)?$")
    message(FATAL_ERROR "BOLTCCL_PUBLIC_VERSION '${BOLTCCL_PUBLIC_VERSION}' must be ${PROJECT_VERSION} optionally followed by rc<N>")
endif()
configure_file(${PROJECT_SOURCE_DIR}/cmake/version.h.in ${PROJECT_BINARY_DIR}/generated/boltccl/version.h @ONLY)

option(
    BOLTCCL_ENABLE_RING_TRACE
    "Enable internal ring execution tracing (diagnostic only; adds a lightweight per-thread event buffer to the ring collective path). Off by default; leave off for normal builds."
    OFF
)

# Native Verbs transport (opt-in). The link, bootstrap and selection code in src/ needs no RDMA stack; only the adapter does. Linux uses
# rdma-core's libibverbs, macOS the SDK's librdma behind the same <infiniband/verbs.h>.
option(
    BOLTCCL_ENABLE_NATIVE_VERBS
    "Build the native Verbs adapter (needs libibverbs on Linux or the RDMA interfaces of the macOS SDK)."
    OFF
)
set(BOLTCCL_PC_VERBS_LIBS "")
if(BOLTCCL_ENABLE_NATIVE_VERBS)
    if(APPLE)
        set(BOLTCCL_VERBS_LIBRARY_NAME rdma)
    else()
        set(BOLTCCL_VERBS_LIBRARY_NAME ibverbs)
    endif()
    find_path(BOLTCCL_NATIVE_VERBS_INCLUDE_DIR infiniband/verbs.h HINTS ${BOLTCCL_NATIVE_VERBS_ROOT}/include)
    find_library(BOLTCCL_NATIVE_VERBS_LIBRARY NAMES ${BOLTCCL_VERBS_LIBRARY_NAME} HINTS ${BOLTCCL_NATIVE_VERBS_ROOT}/lib ${BOLTCCL_NATIVE_VERBS_ROOT}/lib64)
    if(NOT BOLTCCL_NATIVE_VERBS_INCLUDE_DIR OR NOT BOLTCCL_NATIVE_VERBS_LIBRARY)
        message(FATAL_ERROR "BOLTCCL_ENABLE_NATIVE_VERBS=ON but <infiniband/verbs.h> or lib${BOLTCCL_VERBS_LIBRARY_NAME} was not found (set BOLTCCL_NATIVE_VERBS_ROOT)")
    endif()
    set(BOLTCCL_PC_VERBS_LIBS " -l${BOLTCCL_VERBS_LIBRARY_NAME}")
endif()

# ---------------------------------------------------------------------------
# Optional device components. The core library has no CUDA/Metal awareness;
# both default OFF, and a host-only build never needs the CUDA Toolkit or Metal/Foundation.
# ---------------------------------------------------------------------------

option(
    BOLTCCL_ENABLE_CUDA
    "Build the CUDA pageable/pinned tensor-transfer backend (requires the CUDA Toolkit). Off by default."
    OFF
)

option(
    BOLTCCL_CUDA_STATIC_RUNTIME
    "Link the installable CUDA component against the static CUDA runtime (CUDA::cudart_static) instead of libcudart.so, so a program or wheel that uses it has no libcudart.so dependency. Off by default; release archives turn it on."
    OFF
)

option(
    BOLTCCL_ENABLE_METAL
    "Build the Metal shared/private-staged tensor-transfer backend (Apple platforms only). Off by default."
    OFF
)

if(BOLTCCL_ENABLE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
endif()

if(BOLTCCL_ENABLE_METAL)
    if(NOT APPLE)
        message(FATAL_ERROR "BOLTCCL_ENABLE_METAL requires an Apple platform")
    endif()
    enable_language(OBJCXX)
endif()


add_subdirectory(src)
add_subdirectory(benchmarks)
add_subdirectory(tools)
add_subdirectory(examples)

include(CTest)

if(BUILD_TESTING)
    add_subdirectory(tests)
endif()

# ---------------------------------------------------------------------------
# Install/export support for the core boltccl library -- the actual public API
# surface (include/boltccl/*.hpp + libboltccl). The optional CUDA/Metal device
# component (boltccl_tensor_backend, benchmarks/tensor/), benchmarks/,
# examples/, and tests/ are NOT installed; they remain source-tree/vendored
# only (a deliberate, documented scope limit -- see
# docs/reference/cpp-api-overview.md). A host-only external consumer needs nothing beyond
# what this block installs.
# ---------------------------------------------------------------------------

include(CMakePackageConfigHelpers)

install(TARGETS boltccl
    EXPORT BoltCCLTargets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

if(BOLTCCL_ENABLE_CUDA)
    install(TARGETS boltccl_cuda
        EXPORT BoltCCLCudaTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    )
    install(EXPORT BoltCCLCudaTargets
        FILE BoltCCLCudaTargets.cmake
        NAMESPACE BoltCCL::
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/BoltCCL
    )
endif()

install(DIRECTORY include/boltccl
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    FILES_MATCHING PATTERN "*.hpp" PATTERN "*.h"
)

# The C ABI shim (BoltCCL::boltccl_c), exported separately so it may depend on the optional CUDA component's export.
install(TARGETS boltccl_c
    EXPORT BoltCCLCTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(EXPORT BoltCCLCTargets
    FILE BoltCCLCTargets.cmake
    NAMESPACE BoltCCL::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/BoltCCL
)

install(EXPORT BoltCCLTargets
    FILE BoltCCLTargets.cmake
    NAMESPACE BoltCCL::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/BoltCCL
)

write_basic_package_version_file(
    ${PROJECT_BINARY_DIR}/BoltCCLConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)

configure_package_config_file(
    ${PROJECT_SOURCE_DIR}/cmake/BoltCCLConfig.cmake.in
    ${PROJECT_BINARY_DIR}/BoltCCLConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/BoltCCL
)

install(FILES
    ${PROJECT_BINARY_DIR}/BoltCCLConfig.cmake
    ${PROJECT_BINARY_DIR}/BoltCCLConfigVersion.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/BoltCCL
)

option(
    BOLTCCL_BUILD_VERBS_LINK
    "Build the VerbsLink and native transport tests over a mock fabric (no Verbs stack or hardware needed; off by default)."
    OFF
)
if(BOLTCCL_BUILD_VERBS_LINK)
    add_subdirectory(tests/verbs)
    # The probe reports the selected transport and, with the adapter, its per-point link counters.
    target_compile_definitions(communicator_probe PRIVATE PROBE_LINK_STATS=1)
    if(BOLTCCL_ENABLE_CUDA)
        target_compile_definitions(communicator_probe_cuda PRIVATE PROBE_LINK_STATS=1)
    endif()
    if(BOLTCCL_ENABLE_CUDA OR BOLTCCL_ENABLE_METAL)
        add_subdirectory(tests/device)
    endif()
endif()

install(TARGETS boltccl_info RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES ${PROJECT_BINARY_DIR}/generated/boltccl/version.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/boltccl)

# pkg-config metadata for build systems that do not use CMake. The prefix is derived from the file's own location, so a relocated prefix works.
set(BOLTCCL_PC_CUDA_LIBS "")
if(BOLTCCL_ENABLE_CUDA)
    set(BOLTCCL_PC_CUDA_LIBS "-lboltccl_cuda ")
endif()
configure_file(${PROJECT_SOURCE_DIR}/cmake/boltccl.pc.in ${PROJECT_BINARY_DIR}/boltccl.pc @ONLY)
install(FILES ${PROJECT_BINARY_DIR}/boltccl.pc DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)

install(FILES LICENSE DESTINATION ${CMAKE_INSTALL_DATADIR}/doc/boltccl)
