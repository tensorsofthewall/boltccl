# Device-memory scenarios and tests (needs BOLTCCL_BUILD_VERBS_LINK and a CUDA or Metal build). The test uses the mock Verbs fabric and TCP;
# it opens no Verbs device.

include_directories(${PROJECT_SOURCE_DIR}/src/internal)  # internal (not installed) headers, see tests/CMakeLists.txt

add_library(boltccl_device_scenarios STATIC device_buffer.cpp)
target_compile_features(boltccl_device_scenarios PUBLIC cxx_std_17)
target_link_libraries(boltccl_device_scenarios PUBLIC boltccl)

if(BOLTCCL_ENABLE_CUDA)
    target_sources(boltccl_device_scenarios PRIVATE device_buffer_cuda.cu)
    target_compile_definitions(boltccl_device_scenarios PUBLIC DEVQ_CUDA)
    target_link_libraries(boltccl_device_scenarios PUBLIC boltccl_cuda CUDA::cudart)
    set_target_properties(boltccl_device_scenarios PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set_target_properties(boltccl_device_scenarios PROPERTIES CUDA_ARCHITECTURES native)
    endif()
endif()
if(BOLTCCL_ENABLE_METAL)
    target_sources(boltccl_device_scenarios PRIVATE device_buffer_metal.mm)
    set_source_files_properties(device_buffer_metal.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    target_compile_definitions(boltccl_device_scenarios PUBLIC DEVQ_METAL)
    target_link_libraries(boltccl_device_scenarios PUBLIC "-framework Metal" "-framework Foundation")
endif()

add_executable(device_memory_test device_memory_test.cpp)
target_link_libraries(device_memory_test PRIVATE boltccl_device_scenarios boltccl_verbs_test_fabric Threads::Threads)
add_test(NAME device_memory_test COMMAND device_memory_test)
# Many small chunks, and the pipelined two-rank all_reduce.
add_test(NAME device_memory_chunked_test COMMAND device_memory_test)
set_tests_properties(device_memory_chunked_test PROPERTIES ENVIRONMENT "BOLTCCL_STAGED_CHUNK_BYTES=131072;BOLTCCL_ALLREDUCE_PIPELINE_BYTES=1048576")
set_tests_properties(device_memory_test device_memory_chunked_test PROPERTIES TIMEOUT 600)
# Both tests run the same binary, which takes its loopback ports from one fixed sequence starting at 32400 (data ports +1000), so they collide with each
# other and with the tests of tests/CMakeLists.txt when ctest runs them in parallel. They take that file's port lock.
set_property(TEST device_memory_test device_memory_chunked_test APPEND PROPERTY RESOURCE_LOCK "boltccl_loopback_ports")

# The hardware qualification program (run by hand; see its header). Not a test.
add_executable(device_qualify device_qualify.cpp)
target_link_libraries(device_qualify PRIVATE boltccl_device_scenarios Threads::Threads)
