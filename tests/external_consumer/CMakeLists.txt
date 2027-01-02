# An out-of-tree consumer of an INSTALLED BoltCCL (no source-tree headers, no add_subdirectory). Built by scripts/check_external_consumer.sh.
cmake_minimum_required(VERSION 3.20)
project(boltccl_external_consumer CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# The package uses SameMajorVersion, so a consumer written against an older 0.x release (default 0.1) keeps finding a newer 0.y install.
set(BOLTCCL_REQUIRED_VERSION 0.1 CACHE STRING "minimum BoltCCL version this consumer asks for")
find_package(BoltCCL ${BOLTCCL_REQUIRED_VERSION} CONFIG REQUIRED)
find_package(Threads REQUIRED)

add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE BoltCCL::boltccl Threads::Threads)

if(BoltCCL_cuda_FOUND)
    # BoltCCL::boltccl_cuda only links CUDA::cudart for its own use; this consumer also calls the CUDA runtime directly (cudaMalloc/cudaMemcpy to hold a device buffer),
    # so it finds the toolkit itself. BoltCCL's public headers never include CUDA headers.
    find_package(CUDAToolkit REQUIRED)
    add_executable(consumer_cuda main.cpp)
    target_compile_definitions(consumer_cuda PRIVATE CONSUMER_WITH_CUDA)
    target_link_libraries(consumer_cuda PRIVATE BoltCCL::boltccl_cuda BoltCCL::boltccl CUDA::cudart Threads::Threads)
endif()
message(STATUS "BoltCCL ${BoltCCL_VERSION}; CUDA component found: ${BoltCCL_cuda_FOUND}")
