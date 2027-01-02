# Examples. Executables land in the top of the build tree.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")

add_executable(async_allreduce
    async_allreduce.cpp
)

target_link_libraries(async_allreduce
    PRIVATE
        boltccl
        Threads::Threads
)

if(BOLTCCL_ENABLE_CUDA)
    target_link_libraries(async_allreduce PRIVATE boltccl_tensor_backend)
    target_compile_definitions(async_allreduce PRIVATE BOLTCCL_EXAMPLE_ENABLE_CUDA)
endif()

if(BOLTCCL_ENABLE_METAL)
    target_link_libraries(async_allreduce PRIVATE "-framework Metal" "-framework Foundation")
    target_compile_definitions(async_allreduce PRIVATE BOLTCCL_EXAMPLE_ENABLE_METAL)
    set_source_files_properties(
        async_allreduce.cpp
        PROPERTIES
            LANGUAGE OBJCXX
            COMPILE_FLAGS "-fobjc-arc"
    )
endif()

if(MSVC)
    target_compile_options(async_allreduce PRIVATE /W4)
else()
    target_compile_options(async_allreduce PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()
