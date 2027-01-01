# Device-memory scenarios and tests (needs TBCCL_BUILD_VERBS_LINK and a CUDA or Metal build). The test uses the mock Verbs fabric and TCP;
# it opens no Verbs device.

add_library(tbccl_device_scenarios STATIC device_buffer.cpp)
target_compile_features(tbccl_device_scenarios PUBLIC cxx_std_17)
target_link_libraries(tbccl_device_scenarios PUBLIC tbccl)

if(TBCCL_ENABLE_CUDA)
    target_sources(tbccl_device_scenarios PRIVATE device_buffer_cuda.cu)
    target_compile_definitions(tbccl_device_scenarios PUBLIC DEVQ_CUDA)
    target_link_libraries(tbccl_device_scenarios PUBLIC tbccl_cuda CUDA::cudart)
    set_target_properties(tbccl_device_scenarios PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set_target_properties(tbccl_device_scenarios PROPERTIES CUDA_ARCHITECTURES native)
    endif()
endif()
if(TBCCL_ENABLE_METAL)
    target_sources(tbccl_device_scenarios PRIVATE device_buffer_metal.mm)
    set_source_files_properties(device_buffer_metal.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    target_compile_definitions(tbccl_device_scenarios PUBLIC DEVQ_METAL)
    target_link_libraries(tbccl_device_scenarios PUBLIC "-framework Metal" "-framework Foundation")
endif()

add_executable(device_memory_test device_memory_test.cpp)
target_link_libraries(device_memory_test PRIVATE tbccl_device_scenarios tbccl_verbs_test_fabric Threads::Threads)
add_test(NAME device_memory_test COMMAND device_memory_test)
# Many small chunks, and the pipelined two-rank all_reduce.
add_test(NAME device_memory_chunked_test COMMAND device_memory_test)
set_tests_properties(device_memory_chunked_test PROPERTIES ENVIRONMENT "TBCCL_STAGED_CHUNK_BYTES=131072;TBCCL_ALLREDUCE_PIPELINE_BYTES=1048576")
set_tests_properties(device_memory_test device_memory_chunked_test PROPERTIES TIMEOUT 600)

# The hardware qualification program (run by hand; see its header). Not a test.
add_executable(device_qualify device_qualify.cpp)
target_link_libraries(device_qualify PRIVATE tbccl_device_scenarios Threads::Threads)
