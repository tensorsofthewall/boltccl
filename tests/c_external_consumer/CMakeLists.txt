# An out-of-tree PURE-C consumer of an INSTALLED BoltCCL (C language only: no C++ compiler is enabled here, no -lstdc++/-lc++ is guessed, no source-tree header is
# used). Built by scripts/check_c_external_consumer.sh.
cmake_minimum_required(VERSION 3.20)
project(boltccl_c_external_consumer C)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

set(BOLTCCL_REQUIRED_VERSION 0.1 CACHE STRING "minimum BoltCCL version this consumer asks for")
find_package(BoltCCL ${BOLTCCL_REQUIRED_VERSION} CONFIG REQUIRED)
find_package(Threads REQUIRED)
if(NOT BoltCCL_c_FOUND)
    message(FATAL_ERROR "this BoltCCL install has no C ABI target (BoltCCL::boltccl_c)")
endif()

add_executable(c_consumer main.c)
target_compile_options(c_consumer PRIVATE -Wall -Wextra -Wpedantic -Werror)
target_link_libraries(c_consumer PRIVATE BoltCCL::boltccl_c Threads::Threads)

if(BoltCCL_cuda_FOUND)
    # The consumer includes the CUDA runtime itself and passes its cudaStream_t through native_handle; boltccl.h never includes CUDA.
    find_package(CUDAToolkit REQUIRED)
    add_executable(c_consumer_cuda main.c)
    target_compile_definitions(c_consumer_cuda PRIVATE CONSUMER_WITH_CUDA)
    target_compile_options(c_consumer_cuda PRIVATE -Wall -Wextra -Wpedantic -Werror)
    target_link_libraries(c_consumer_cuda PRIVATE BoltCCL::boltccl_c CUDA::cudart Threads::Threads)
endif()
message(STATUS "BoltCCL ${BoltCCL_VERSION}; C ABI target found: ${BoltCCL_c_FOUND}; CUDA component found: ${BoltCCL_cuda_FOUND}")
