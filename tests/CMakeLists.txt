# Test and test-support targets (only when BUILD_TESTING is on; the root file includes CTest first). Executables land in the top of the build
# tree, as they did when these targets were defined in the root file.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")

# <boltccl/world.hpp>, tcp_world.hpp, collectives.hpp and tcp.hpp are internal (not installed); in-tree code finds them here.
include_directories(${PROJECT_SOURCE_DIR}/src/internal)

find_package(Threads REQUIRED)

add_executable(tcp_transport_test
    tcp_transport_test.cpp
)

target_link_libraries(tcp_transport_test
    PRIVATE
        boltccl
        Threads::Threads
)

if(MSVC)
    target_compile_options(tcp_transport_test PRIVATE /W4)
else()
    target_compile_options(tcp_transport_test PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_test(
    NAME tcp_transport_test
    COMMAND tcp_transport_test
)

add_executable(peer_capabilities_test
    peer_capabilities_test.cpp
)

target_link_libraries(peer_capabilities_test
    PRIVATE
        boltccl
        Threads::Threads
)

if(MSVC)
    target_compile_options(peer_capabilities_test PRIVATE /W4)
else()
    target_compile_options(peer_capabilities_test PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_test(
    NAME peer_capabilities_test
    COMMAND peer_capabilities_test
)

add_executable(async_transfer_test
    async_transfer_test.cpp
)

target_link_libraries(async_transfer_test
    PRIVATE
        boltccl
        Threads::Threads
)

if(MSVC)
    target_compile_options(async_transfer_test PRIVATE /W4)
else()
    target_compile_options(async_transfer_test PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_test(
    NAME async_transfer_test
    COMMAND async_transfer_test
)
set_tests_properties(async_transfer_test PROPERTIES TIMEOUT 60)

# StagingPool cancellation and the failure handling of the staged pipeline of TensorCommWorker (fake transport and backend, bounded scenarios).
add_executable(staging_pool_cancel_test staging_pool_cancel_test.cpp)
target_link_libraries(staging_pool_cancel_test PRIVATE boltccl Threads::Threads)
add_test(NAME staging_pool_cancel_test COMMAND staging_pool_cancel_test)
set_tests_properties(staging_pool_cancel_test PROPERTIES TIMEOUT 150)

add_executable(tensor_comm_worker_failure_test tensor_comm_worker_failure_test.cpp)
target_link_libraries(tensor_comm_worker_failure_test PRIVATE boltccl Threads::Threads)
if(NOT MSVC)
    target_compile_options(tensor_comm_worker_failure_test PRIVATE -Wall -Wextra -Wpedantic)
    target_compile_options(staging_pool_cancel_test PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME tensor_comm_worker_failure_test COMMAND tensor_comm_worker_failure_test)
set_tests_properties(tensor_comm_worker_failure_test PROPERTIES TIMEOUT 300)

add_executable(hetero_allreduce_test
    hetero_allreduce_test.cpp
)

target_link_libraries(hetero_allreduce_test
    PRIVATE
        boltccl_tensor_backend
        boltccl
        Threads::Threads
)

if(MSVC)
    target_compile_options(hetero_allreduce_test PRIVATE /W4)
else()
    target_compile_options(hetero_allreduce_test PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_test(
    NAME hetero_allreduce_test
    COMMAND hetero_allreduce_test
)
set_tests_properties(hetero_allreduce_test PROPERTIES TIMEOUT 60)

add_executable(bucket_allreduce_worker_test
    bucket_allreduce_worker_test.cpp
)

target_link_libraries(bucket_allreduce_worker_test
    PRIVATE
        boltccl_tensor_backend
        boltccl
        Threads::Threads
)

target_include_directories(bucket_allreduce_worker_test
    PRIVATE
        ${PROJECT_SOURCE_DIR}/benchmarks
)

if(MSVC)
    target_compile_options(bucket_allreduce_worker_test PRIVATE /W4)
else()
    target_compile_options(bucket_allreduce_worker_test PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_test(
    NAME bucket_allreduce_worker_test
    COMMAND bucket_allreduce_worker_test
)
set_tests_properties(bucket_allreduce_worker_test PROPERTIES TIMEOUT 60)

add_executable(raw_io_worker_test
    raw_io_worker_test.cpp
)

target_link_libraries(raw_io_worker_test
    PRIVATE
        boltccl
        Threads::Threads
)

if(MSVC)
    target_compile_options(raw_io_worker_test PRIVATE /W4)
else()
    target_compile_options(raw_io_worker_test PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_test(
    NAME raw_io_worker_test
    COMMAND raw_io_worker_test
)
set_tests_properties(raw_io_worker_test PROPERTIES TIMEOUT 60)

add_executable(tensor_comm_worker_no_staging_test
    tensor_comm_worker_no_staging_test.cpp
)

target_link_libraries(tensor_comm_worker_no_staging_test
    PRIVATE
        boltccl
        Threads::Threads
)

if(MSVC)
    target_compile_options(tensor_comm_worker_no_staging_test PRIVATE /W4)
else()
    target_compile_options(tensor_comm_worker_no_staging_test PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_test(
    NAME tensor_comm_worker_no_staging_test
    COMMAND tensor_comm_worker_no_staging_test
)
set_tests_properties(tensor_comm_worker_no_staging_test PROPERTIES TIMEOUT 60)

add_executable(world_test
    world_test.cpp
)

target_link_libraries(world_test
    PRIVATE
        boltccl
        Threads::Threads
)

if(MSVC)
    target_compile_options(world_test PRIVATE /W4)
else()
    target_compile_options(world_test PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_test(
    NAME world_test
    COMMAND world_test
)

add_executable(barrier_test
    barrier_test.cpp
)

target_link_libraries(barrier_test
    PRIVATE
        boltccl
        Threads::Threads
)

if(MSVC)
    target_compile_options(barrier_test PRIVATE /W4)
else()
    target_compile_options(barrier_test PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_test(
    NAME barrier_test
    COMMAND barrier_test
)

add_executable(broadcast_test
    broadcast_test.cpp
)

target_link_libraries(broadcast_test
    PRIVATE
        boltccl
        Threads::Threads
)

if(MSVC)
    target_compile_options(broadcast_test PRIVATE /W4)
else()
    target_compile_options(broadcast_test PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_test(
    NAME broadcast_test
    COMMAND broadcast_test
)

add_executable(all_gather_test
    all_gather_test.cpp
)

target_link_libraries(all_gather_test
    PRIVATE
        boltccl
        Threads::Threads
)

if(MSVC)
    target_compile_options(all_gather_test PRIVATE /W4)
else()
    target_compile_options(all_gather_test PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_test(
    NAME all_gather_test
    COMMAND all_gather_test
)

add_executable(reduce_test
    reduce_test.cpp
)

target_link_libraries(reduce_test
    PRIVATE
        boltccl
        Threads::Threads
)

if(MSVC)
    target_compile_options(reduce_test PRIVATE /W4)
else()
    target_compile_options(reduce_test PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_test(
    NAME reduce_test
    COMMAND reduce_test
)

add_executable(all_reduce_test
    all_reduce_test.cpp
)

target_link_libraries(all_reduce_test
    PRIVATE
        boltccl
        Threads::Threads
)

if(MSVC)
    target_compile_options(all_reduce_test PRIVATE /W4)
else()
    target_compile_options(all_reduce_test PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_test(
    NAME all_reduce_test
    COMMAND all_reduce_test
)

add_executable(rank_directory_test
    rank_directory_test.cpp
)
target_link_libraries(rank_directory_test PRIVATE boltccl Threads::Threads)
if(MSVC)
    target_compile_options(rank_directory_test PRIVATE /W4)
else()
    target_compile_options(rank_directory_test PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME rank_directory_test COMMAND rank_directory_test)

add_executable(wire_protocol_test
    wire_protocol_test.cpp
)
target_include_directories(wire_protocol_test PRIVATE ${PROJECT_SOURCE_DIR}/src/core)
target_link_libraries(wire_protocol_test PRIVATE boltccl Threads::Threads)
if(MSVC)
    target_compile_options(wire_protocol_test PRIVATE /W4)
else()
    target_compile_options(wire_protocol_test PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME wire_protocol_test COMMAND wire_protocol_test)

add_executable(bootstrap_config_test
    bootstrap_config_test.cpp
)
target_include_directories(bootstrap_config_test PRIVATE ${PROJECT_SOURCE_DIR}/src/core)
target_link_libraries(bootstrap_config_test PRIVATE boltccl Threads::Threads)
if(MSVC)
    target_compile_options(bootstrap_config_test PRIVATE /W4)
else()
    target_compile_options(bootstrap_config_test PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME bootstrap_config_test COMMAND bootstrap_config_test)

add_executable(legacy_environment_test legacy_environment_test.cpp)
target_include_directories(legacy_environment_test PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/tests)
target_link_libraries(legacy_environment_test PRIVATE boltccl boltccl_c Threads::Threads)
if(MSVC)
    target_compile_options(legacy_environment_test PRIVATE /W4)
else()
    target_compile_options(legacy_environment_test PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME legacy_environment_test COMMAND legacy_environment_test)

# The N-rank runtime work multi-rank tests: dynamic ports only (kernel-assigned, pre-bound listeners), so they need no
# shared-port lock.
add_executable(communicator_mesh_test
    communicator_mesh_test.cpp
)
target_link_libraries(communicator_mesh_test PRIVATE boltccl Threads::Threads)
if(MSVC)
    target_compile_options(communicator_mesh_test PRIVATE /W4)
else()
    target_compile_options(communicator_mesh_test PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME communicator_mesh_test COMMAND communicator_mesh_test)
list(APPEND boltccl_dynamic_port_tests communicator_mesh_test)

# boltccl-info reads the installed version and capabilities and opens no socket.
add_test(NAME boltccl_info_test COMMAND boltccl_info --json)
set_tests_properties(boltccl_info_test PROPERTIES PASS_REGULAR_EXPRESSION "\"c_abi\": 2, \"wire_protocol\": 4")
list(APPEND boltccl_dynamic_port_tests boltccl_info_test)

add_executable(mesh_world_test
    mesh_world_test.cpp
)
target_link_libraries(mesh_world_test PRIVATE boltccl Threads::Threads)
if(MSVC)
    target_compile_options(mesh_world_test PRIVATE /W4)
else()
    target_compile_options(mesh_world_test PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME mesh_world_test COMMAND mesh_world_test)
list(APPEND boltccl_dynamic_port_tests mesh_world_test)

add_executable(communicator_p2p_nrank_test
    communicator_p2p_nrank_test.cpp
)
target_link_libraries(communicator_p2p_nrank_test PRIVATE boltccl Threads::Threads)
if(MSVC)
    target_compile_options(communicator_p2p_nrank_test PRIVATE /W4)
else()
    target_compile_options(communicator_p2p_nrank_test PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME communicator_p2p_nrank_test COMMAND communicator_p2p_nrank_test)
set_tests_properties(communicator_p2p_nrank_test PROPERTIES TIMEOUT 240)
list(APPEND boltccl_dynamic_port_tests communicator_p2p_nrank_test)

# Direct mixed P2P + collective probe (reports; --gate makes a non-PASS scenario fail).
add_executable(mixed_domain_probe
    ${PROJECT_SOURCE_DIR}/tools/mixed_domain_probe.cpp
)
target_link_libraries(mixed_domain_probe PRIVATE boltccl Threads::Threads)
if(NOT MSVC)
    target_compile_options(mixed_domain_probe PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(mixed_domain_ordering_test
    mixed_domain_ordering_test.cpp
)
target_include_directories(mixed_domain_ordering_test PRIVATE ${PROJECT_SOURCE_DIR}/src/core)
target_link_libraries(mixed_domain_ordering_test PRIVATE boltccl Threads::Threads)
if(NOT MSVC)
    target_compile_options(mixed_domain_ordering_test PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME mixed_domain_ordering_test COMMAND mixed_domain_ordering_test)
set_tests_properties(mixed_domain_ordering_test PROPERTIES TIMEOUT 1500)
list(APPEND boltccl_dynamic_port_tests mixed_domain_ordering_test)
# The W2 ordering matrix (4 collective families x sizes x 11 relative orders, seeded jitter); fails on any non-PASS scenario.
add_test(NAME mixed_domain_matrix_test COMMAND mixed_domain_probe --gate --seed 7 --bytes 4096 --bytes 1048576 --bytes 16777216)
set_tests_properties(mixed_domain_matrix_test PROPERTIES TIMEOUT 900)
list(APPEND boltccl_dynamic_port_tests mixed_domain_matrix_test)

add_executable(single_domain_bench ${PROJECT_SOURCE_DIR}/tools/single_domain_bench.cpp)
target_link_libraries(single_domain_bench PRIVATE boltccl Threads::Threads)

add_executable(communicator_nrank_collectives_test
    communicator_nrank_collectives_test.cpp
)
target_link_libraries(communicator_nrank_collectives_test PRIVATE boltccl Threads::Threads)
if(MSVC)
    target_compile_options(communicator_nrank_collectives_test PRIVATE /W4)
else()
    target_compile_options(communicator_nrank_collectives_test PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME communicator_nrank_collectives_test COMMAND communicator_nrank_collectives_test)
set_tests_properties(communicator_nrank_collectives_test PROPERTIES TIMEOUT 300)
list(APPEND boltccl_dynamic_port_tests communicator_nrank_collectives_test)

add_executable(communicator_nrank_failure_test
    communicator_nrank_failure_test.cpp
)
target_link_libraries(communicator_nrank_failure_test PRIVATE boltccl Threads::Threads)
if(MSVC)
    target_compile_options(communicator_nrank_failure_test PRIVATE /W4)
else()
    target_compile_options(communicator_nrank_failure_test PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME communicator_nrank_failure_test COMMAND communicator_nrank_failure_test)
set_tests_properties(communicator_nrank_failure_test PROPERTIES TIMEOUT 320 ENVIRONMENT "TSAN_OPTIONS=die_after_fork=0")
list(APPEND boltccl_dynamic_port_tests communicator_nrank_failure_test)

add_executable(communicator_sparse_test
    communicator_sparse_test.cpp
)
target_include_directories(communicator_sparse_test PRIVATE ${PROJECT_SOURCE_DIR}/src/core)
target_link_libraries(communicator_sparse_test PRIVATE boltccl Threads::Threads)
if(MSVC)
    target_compile_options(communicator_sparse_test PRIVATE /W4)
else()
    target_compile_options(communicator_sparse_test PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME communicator_sparse_test COMMAND communicator_sparse_test)
set_tests_properties(communicator_sparse_test PROPERTIES TIMEOUT 180)
list(APPEND boltccl_dynamic_port_tests communicator_sparse_test)

add_executable(error_codes_test
    error_codes_test.cpp
)
target_include_directories(error_codes_test PRIVATE ${PROJECT_SOURCE_DIR}/src/core)
target_link_libraries(error_codes_test PRIVATE boltccl Threads::Threads)
if(MSVC)
    target_compile_options(error_codes_test PRIVATE /W4)
else()
    target_compile_options(error_codes_test PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME error_codes_test COMMAND error_codes_test)

# The probe's opt-in full verification (BOLTCCL_BENCH_VERIFY_ALL): the checker itself, and two probe processes over TCP loopback.
add_executable(probe_verify_test probe_verify_test.cpp)
target_compile_features(probe_verify_test PRIVATE cxx_std_17)
target_compile_options(probe_verify_test PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME probe_verify_test COMMAND probe_verify_test)
find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    add_test(NAME probe_verify_e2e COMMAND ${Python3_EXECUTABLE} -I ${PROJECT_SOURCE_DIR}/tests/probe_verify_e2e.py $<TARGET_FILE:communicator_probe>)
    set_tests_properties(probe_verify_e2e PROPERTIES TIMEOUT 600)
endif()
set_tests_properties(error_codes_test PROPERTIES TIMEOUT 180)
list(APPEND boltccl_dynamic_port_tests error_codes_test)

add_executable(communicator_submission_test
    communicator_submission_test.cpp
)
target_include_directories(communicator_submission_test PRIVATE ${PROJECT_SOURCE_DIR}/src/core)
target_link_libraries(communicator_submission_test PRIVATE boltccl Threads::Threads)
if(MSVC)
    target_compile_options(communicator_submission_test PRIVATE /W4)
else()
    target_compile_options(communicator_submission_test PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME communicator_submission_test COMMAND communicator_submission_test)
set_tests_properties(communicator_submission_test PROPERTIES TIMEOUT 600)
list(APPEND boltccl_dynamic_port_tests communicator_submission_test)

# N=2 all_gather: both directions in flight together. The unit test drives the exchange over a controlled transport (deterministic duplex proof, failure
# injection, partial admission); the integration test runs real two-rank worlds. Each runs unset and with a small staged chunk setting.
add_executable(n2_exchange_unit_test n2_exchange_unit_test.cpp)
target_include_directories(n2_exchange_unit_test PRIVATE ${PROJECT_SOURCE_DIR}/src/core)
target_link_libraries(n2_exchange_unit_test PRIVATE boltccl Threads::Threads)
add_executable(communicator_n2_all_gather_exchange_test communicator_n2_all_gather_exchange_test.cpp)
target_include_directories(communicator_n2_all_gather_exchange_test PRIVATE ${PROJECT_SOURCE_DIR}/src/core)
target_link_libraries(communicator_n2_all_gather_exchange_test PRIVATE boltccl Threads::Threads)
if(NOT MSVC)
    target_compile_options(n2_exchange_unit_test PRIVATE -Wall -Wextra -Wpedantic)
    target_compile_options(communicator_n2_all_gather_exchange_test PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME n2_exchange_unit_test COMMAND n2_exchange_unit_test)
add_test(NAME n2_exchange_unit_test_chunk4096 COMMAND n2_exchange_unit_test)
set_tests_properties(n2_exchange_unit_test_chunk4096 PROPERTIES ENVIRONMENT "BOLTCCL_STAGED_CHUNK_BYTES=4096")
# N=2 all_reduce, chunk-pipelined root: controlled transport, causal overlap gates, failure injection (see the file comment).
add_executable(n2_pipeline_unit_test n2_pipeline_unit_test.cpp)
target_include_directories(n2_pipeline_unit_test PRIVATE ${PROJECT_SOURCE_DIR}/src/core)
target_link_libraries(n2_pipeline_unit_test PRIVATE boltccl Threads::Threads)
if(NOT MSVC)
    target_compile_options(n2_pipeline_unit_test PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_executable(communicator_n2_all_reduce_pipeline_test communicator_n2_all_reduce_pipeline_test.cpp)
target_include_directories(communicator_n2_all_reduce_pipeline_test PRIVATE ${PROJECT_SOURCE_DIR}/src/core)
target_link_libraries(communicator_n2_all_reduce_pipeline_test PRIVATE boltccl Threads::Threads)
add_executable(n2_pipeline_mixed_test n2_pipeline_mixed_test.cpp)
target_link_libraries(n2_pipeline_mixed_test PRIVATE boltccl Threads::Threads)
if(NOT MSVC)
    target_compile_options(communicator_n2_all_reduce_pipeline_test PRIVATE -Wall -Wextra -Wpedantic)
    target_compile_options(n2_pipeline_mixed_test PRIVATE -Wall -Wextra -Wpedantic)
endif()
# real two-rank worlds with the pipeline on: a chunk that divides the payloads, an odd-multiple one, and a size where most test payloads are a single (sequential) chunk
add_test(NAME communicator_n2_all_reduce_pipeline_test_chunk65536 COMMAND communicator_n2_all_reduce_pipeline_test)
set_tests_properties(communicator_n2_all_reduce_pipeline_test_chunk65536 PROPERTIES ENVIRONMENT "BOLTCCL_ALLREDUCE_PIPELINE_BYTES=65536")
add_test(NAME communicator_n2_all_reduce_pipeline_test_chunk4160 COMMAND communicator_n2_all_reduce_pipeline_test)
set_tests_properties(communicator_n2_all_reduce_pipeline_test_chunk4160 PROPERTIES ENVIRONMENT "BOLTCCL_ALLREDUCE_PIPELINE_BYTES=4160")
add_test(NAME communicator_n2_all_reduce_pipeline_test_off COMMAND communicator_n2_all_reduce_pipeline_test)
set_tests_properties(communicator_n2_all_reduce_pipeline_test_off PROPERTIES ENVIRONMENT "BOLTCCL_ALLREDUCE_PIPELINE_BYTES=0")
add_test(NAME n2_pipeline_mixed_test COMMAND n2_pipeline_mixed_test)
set_tests_properties(communicator_n2_all_reduce_pipeline_test_chunk65536 communicator_n2_all_reduce_pipeline_test_chunk4160 communicator_n2_all_reduce_pipeline_test_off PROPERTIES TIMEOUT 900)
set_tests_properties(n2_pipeline_mixed_test PROPERTIES TIMEOUT 1500)
list(APPEND boltccl_dynamic_port_tests communicator_n2_all_reduce_pipeline_test_chunk65536 communicator_n2_all_reduce_pipeline_test_chunk4160 communicator_n2_all_reduce_pipeline_test_off)
add_test(NAME n2_pipeline_unit_test COMMAND n2_pipeline_unit_test)
add_test(NAME n2_pipeline_unit_test_chunk4096 COMMAND n2_pipeline_unit_test)
set_tests_properties(n2_pipeline_unit_test_chunk4096 PROPERTIES ENVIRONMENT "BOLTCCL_STAGED_CHUNK_BYTES=4096")
set_tests_properties(n2_pipeline_unit_test n2_pipeline_unit_test_chunk4096 PROPERTIES TIMEOUT 600)
# R1 (BOLTCCL_ALLREDUCE_RECV_AHEAD=1): the staged root receives the contribution as one request with per-chunk progress; every scenario above must still hold.
add_test(NAME n2_pipeline_unit_test_recv_ahead2 COMMAND n2_pipeline_unit_test)
set_tests_properties(n2_pipeline_unit_test_recv_ahead2 PROPERTIES ENVIRONMENT "BOLTCCL_ALLREDUCE_RECV_AHEAD=2" TIMEOUT 600)
add_test(NAME n2_pipeline_unit_test_recv_ahead2_chunk4096 COMMAND n2_pipeline_unit_test)
set_tests_properties(n2_pipeline_unit_test_recv_ahead2_chunk4096 PROPERTIES ENVIRONMENT "BOLTCCL_ALLREDUCE_RECV_AHEAD=2;BOLTCCL_STAGED_CHUNK_BYTES=4096" TIMEOUT 600)
# R1 and R1+P at the worker level (buffer ownership, FIFO, abort, commit failure under outstanding receives).
add_executable(recv_ahead_worker_test recv_ahead_worker_test.cpp)
target_link_libraries(recv_ahead_worker_test PRIVATE boltccl Threads::Threads)
add_test(NAME recv_ahead_worker_test COMMAND recv_ahead_worker_test)
set_tests_properties(recv_ahead_worker_test PROPERTIES TIMEOUT 300)
add_test(NAME n2_pipeline_unit_test_recv_ahead1 COMMAND n2_pipeline_unit_test)
set_tests_properties(n2_pipeline_unit_test_recv_ahead1 PROPERTIES ENVIRONMENT "BOLTCCL_ALLREDUCE_RECV_AHEAD=1" TIMEOUT 600)
add_test(NAME n2_pipeline_unit_test_recv_ahead1_chunk4096 COMMAND n2_pipeline_unit_test)
set_tests_properties(n2_pipeline_unit_test_recv_ahead1_chunk4096 PROPERTIES ENVIRONMENT "BOLTCCL_ALLREDUCE_RECV_AHEAD=1;BOLTCCL_STAGED_CHUNK_BYTES=4096" TIMEOUT 600)
# Send-ahead (BOLTCCL_ALLREDUCE_SEND_AHEAD=1, on top of R1): the root sends the result as one gated request. The worker-level test (gate, ownership, abort, shutdown, failures) and the whole
# scenario matrix above under each receive level; "send_ahead1_alone" has no R1, so send-ahead must decline (the per-chunk path, and the overlap's negative control passes).
add_executable(send_ahead_worker_test send_ahead_worker_test.cpp)
target_link_libraries(send_ahead_worker_test PRIVATE boltccl Threads::Threads)
add_test(NAME send_ahead_worker_test COMMAND send_ahead_worker_test)
set_tests_properties(send_ahead_worker_test PROPERTIES TIMEOUT 300)
add_test(NAME n2_pipeline_unit_test_send_ahead_r1 COMMAND n2_pipeline_unit_test)
set_tests_properties(n2_pipeline_unit_test_send_ahead_r1 PROPERTIES ENVIRONMENT "BOLTCCL_ALLREDUCE_RECV_AHEAD=1;BOLTCCL_ALLREDUCE_SEND_AHEAD=1" TIMEOUT 900)
add_test(NAME n2_pipeline_unit_test_send_ahead_r1_chunk4096 COMMAND n2_pipeline_unit_test)
set_tests_properties(n2_pipeline_unit_test_send_ahead_r1_chunk4096 PROPERTIES ENVIRONMENT "BOLTCCL_ALLREDUCE_RECV_AHEAD=1;BOLTCCL_ALLREDUCE_SEND_AHEAD=1;BOLTCCL_STAGED_CHUNK_BYTES=4096" TIMEOUT 900)
add_test(NAME n2_pipeline_unit_test_send_ahead_r2 COMMAND n2_pipeline_unit_test)
set_tests_properties(n2_pipeline_unit_test_send_ahead_r2 PROPERTIES ENVIRONMENT "BOLTCCL_ALLREDUCE_RECV_AHEAD=2;BOLTCCL_ALLREDUCE_SEND_AHEAD=1" TIMEOUT 900)
add_test(NAME n2_pipeline_unit_test_send_ahead_r2_chunk4096 COMMAND n2_pipeline_unit_test)
set_tests_properties(n2_pipeline_unit_test_send_ahead_r2_chunk4096 PROPERTIES ENVIRONMENT "BOLTCCL_ALLREDUCE_RECV_AHEAD=2;BOLTCCL_ALLREDUCE_SEND_AHEAD=1;BOLTCCL_STAGED_CHUNK_BYTES=4096" TIMEOUT 900)
add_test(NAME n2_pipeline_unit_test_send_ahead_alone COMMAND n2_pipeline_unit_test)
set_tests_properties(n2_pipeline_unit_test_send_ahead_alone PROPERTIES ENVIRONMENT "BOLTCCL_ALLREDUCE_RECV_AHEAD=0;BOLTCCL_ALLREDUCE_SEND_AHEAD=1" TIMEOUT 900)
add_test(NAME n2_pipeline_unit_test_send_ahead_alone_chunk4096 COMMAND n2_pipeline_unit_test)
set_tests_properties(n2_pipeline_unit_test_send_ahead_alone_chunk4096 PROPERTIES ENVIRONMENT "BOLTCCL_ALLREDUCE_RECV_AHEAD=0;BOLTCCL_ALLREDUCE_SEND_AHEAD=1;BOLTCCL_STAGED_CHUNK_BYTES=4096" TIMEOUT 900)
add_test(NAME communicator_n2_all_gather_exchange_test COMMAND communicator_n2_all_gather_exchange_test)
add_test(NAME communicator_n2_all_gather_exchange_test_chunk131072 COMMAND communicator_n2_all_gather_exchange_test)
set_tests_properties(communicator_n2_all_gather_exchange_test_chunk131072 PROPERTIES ENVIRONMENT "BOLTCCL_STAGED_CHUNK_BYTES=131072")
set_tests_properties(n2_exchange_unit_test n2_exchange_unit_test_chunk4096 PROPERTIES TIMEOUT 300)
set_tests_properties(communicator_n2_all_gather_exchange_test communicator_n2_all_gather_exchange_test_chunk131072 PROPERTIES TIMEOUT 900)
list(APPEND boltccl_dynamic_port_tests communicator_n2_all_gather_exchange_test communicator_n2_all_gather_exchange_test_chunk131072)

# pure-C ABI tests (C11, strict warnings), linked through the C shim target only.
add_executable(c_api_functional_test c_api/c_api_functional_test.c)
target_link_libraries(c_api_functional_test PRIVATE boltccl_c Threads::Threads)
target_include_directories(c_api_functional_test PRIVATE ${PROJECT_SOURCE_DIR}/tests/c_api)
if(NOT MSVC)
    target_compile_options(c_api_functional_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()
add_test(NAME c_api_functional_test COMMAND c_api_functional_test)
set_tests_properties(c_api_functional_test PROPERTIES TIMEOUT 300)

# Collectives and P2P from separate application threads through the C ABI, and a mixed abort.
add_executable(c_api_mixed_domain_test c_api/c_api_mixed_domain_test.c)
target_link_libraries(c_api_mixed_domain_test PRIVATE boltccl_c Threads::Threads)
target_include_directories(c_api_mixed_domain_test PRIVATE ${PROJECT_SOURCE_DIR}/tests/c_api)
if(NOT MSVC)
    target_compile_options(c_api_mixed_domain_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()
add_test(NAME c_api_mixed_domain_test COMMAND c_api_mixed_domain_test)
set_tests_properties(c_api_mixed_domain_test PROPERTIES TIMEOUT 120)

# The documented quickstart (docs/guides/c-api-quickstart.md) is a real program: built strictly and run as a test.
add_executable(c_quickstart ${PROJECT_SOURCE_DIR}/examples/c_quickstart.c)
target_link_libraries(c_quickstart PRIVATE boltccl_c Threads::Threads)
if(NOT MSVC)
    target_compile_options(c_quickstart PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()
add_test(NAME c_quickstart COMMAND c_quickstart)
set_tests_properties(c_quickstart PROPERTIES TIMEOUT 60)

# Diagnostic: caller-side submission cost (C++ API vs the C wrapper), not
# a ctest.
add_executable(communicator_submit_bench ${PROJECT_SOURCE_DIR}/benchmarks/communicator_submit_bench.cpp)
target_include_directories(communicator_submit_bench PRIVATE ${PROJECT_SOURCE_DIR}/tests)
target_link_libraries(communicator_submit_bench PRIVATE boltccl_c Threads::Threads)

# Test-only access to the private progress-pause hook for the pure-C submission test (never installed).
add_library(boltccl_c_test_hooks STATIC c_api/c_test_hooks.cpp)
target_include_directories(boltccl_c_test_hooks PRIVATE ${PROJECT_SOURCE_DIR}/src/c_api ${PROJECT_SOURCE_DIR}/src/core)
target_link_libraries(boltccl_c_test_hooks PUBLIC boltccl_c)
add_executable(c_api_submission_test c_api/c_api_submission_test.c)
target_link_libraries(c_api_submission_test PRIVATE boltccl_c_test_hooks boltccl_c Threads::Threads)
target_include_directories(c_api_submission_test PRIVATE ${PROJECT_SOURCE_DIR}/tests/c_api)
if(NOT MSVC)
    target_compile_options(c_api_submission_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()
add_test(NAME c_api_submission_test COMMAND c_api_submission_test)
set_tests_properties(c_api_submission_test PROPERTIES TIMEOUT 400)

add_executable(c_abi_layout_test c_api/c_abi_layout_test.c)
target_link_libraries(c_abi_layout_test PRIVATE boltccl_c Threads::Threads)
target_include_directories(c_abi_layout_test PRIVATE ${PROJECT_SOURCE_DIR}/tests/c_api)
if(NOT MSVC)
    target_compile_options(c_abi_layout_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()
add_test(NAME c_abi_layout_test COMMAND c_abi_layout_test)
set_tests_properties(c_abi_layout_test PROPERTIES TIMEOUT 120)

add_executable(c_abi_header_cxx_test c_api/c_abi_header_cxx_test.cpp)
target_link_libraries(c_abi_header_cxx_test PRIVATE boltccl_c Threads::Threads)
if(NOT MSVC)
    target_compile_options(c_abi_header_cxx_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()
add_test(NAME c_abi_header_cxx_test COMMAND c_abi_header_cxx_test)

find_program(BOLTCCL_NM_PROGRAM NAMES nm llvm-nm)
if(BOLTCCL_NM_PROGRAM)
    add_test(NAME c_abi_symbols_test COMMAND ${CMAKE_COMMAND}
        -DNM=${BOLTCCL_NM_PROGRAM} -DLIB=$<TARGET_FILE:boltccl_c>
        -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/c_api/abi_symbols_v1.txt
        -P ${PROJECT_SOURCE_DIR}/tests/c_api/check_symbols.cmake)
endif()

add_executable(communicator_algorithms_test
    communicator_algorithms_test.cpp
)
target_include_directories(communicator_algorithms_test PRIVATE ${PROJECT_SOURCE_DIR}/src/core)
target_link_libraries(communicator_algorithms_test PRIVATE boltccl Threads::Threads)
if(MSVC)
    target_compile_options(communicator_algorithms_test PRIVATE /W4)
else()
    target_compile_options(communicator_algorithms_test PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME communicator_algorithms_test COMMAND communicator_algorithms_test)
set_tests_properties(communicator_algorithms_test PROPERTIES TIMEOUT 300)
list(APPEND boltccl_dynamic_port_tests communicator_algorithms_test)

add_executable(communicator_algorithm_failure_test
    communicator_algorithm_failure_test.cpp
)
target_include_directories(communicator_algorithm_failure_test PRIVATE ${PROJECT_SOURCE_DIR}/src/core)
target_link_libraries(communicator_algorithm_failure_test PRIVATE boltccl Threads::Threads)
if(MSVC)
    target_compile_options(communicator_algorithm_failure_test PRIVATE /W4)
else()
    target_compile_options(communicator_algorithm_failure_test PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME communicator_algorithm_failure_test COMMAND communicator_algorithm_failure_test)
set_tests_properties(communicator_algorithm_failure_test PROPERTIES TIMEOUT 700 ENVIRONMENT "TSAN_OPTIONS=die_after_fork=0")
list(APPEND boltccl_dynamic_port_tests communicator_algorithm_failure_test)

add_executable(communicator_allreduce_algorithms_test
    communicator_allreduce_algorithms_test.cpp
)
target_include_directories(communicator_allreduce_algorithms_test PRIVATE ${PROJECT_SOURCE_DIR}/src/core)
target_link_libraries(communicator_allreduce_algorithms_test PRIVATE boltccl Threads::Threads)
if(MSVC)
    target_compile_options(communicator_allreduce_algorithms_test PRIVATE /W4)
else()
    target_compile_options(communicator_allreduce_algorithms_test PRIVATE -Wall -Wextra -Wpedantic)
endif()
# One run per forced algorithm (the algorithm names are accepted by BOLTCCL_ALLREDUCE_ALGORITHM).
foreach(algo reference tree recursive ring)
    add_test(NAME communicator_allreduce_${algo}_test COMMAND communicator_allreduce_algorithms_test ${algo})
    set_tests_properties(communicator_allreduce_${algo}_test PROPERTIES TIMEOUT 900)
    list(APPEND boltccl_dynamic_port_tests communicator_allreduce_${algo}_test)
endforeach()

add_executable(collective_protocol_test
    collective_protocol_test.cpp
)
target_include_directories(collective_protocol_test PRIVATE ${PROJECT_SOURCE_DIR}/src/core)
target_link_libraries(collective_protocol_test PRIVATE boltccl Threads::Threads)
if(MSVC)
    target_compile_options(collective_protocol_test PRIVATE /W4)
else()
    target_compile_options(collective_protocol_test PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME collective_protocol_test COMMAND collective_protocol_test)

add_executable(collective_plan_test
    collective_plan_test.cpp
)
target_include_directories(collective_plan_test PRIVATE ${PROJECT_SOURCE_DIR}/src/core)
target_link_libraries(collective_plan_test PRIVATE boltccl Threads::Threads)
if(MSVC)
    target_compile_options(collective_plan_test PRIVATE /W4)
else()
    target_compile_options(collective_plan_test PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME collective_plan_test COMMAND collective_plan_test)

add_executable(collective_topology_test
    collective_topology_test.cpp
)
target_include_directories(collective_topology_test PRIVATE ${PROJECT_SOURCE_DIR}/src/core)
target_link_libraries(collective_topology_test PRIVATE boltccl Threads::Threads)
add_test(NAME collective_topology_test COMMAND collective_topology_test)

add_executable(datatype_metadata_test
    datatype_metadata_test.cpp
)

target_link_libraries(datatype_metadata_test
    PRIVATE
        boltccl
        Threads::Threads
)

if(MSVC)
    target_compile_options(datatype_metadata_test PRIVATE /W4)
else()
    target_compile_options(datatype_metadata_test PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_test(
    NAME datatype_metadata_test
    COMMAND datatype_metadata_test
)

add_executable(collective_rejection_test collective_rejection_test.cpp)
target_link_libraries(collective_rejection_test PRIVATE boltccl Threads::Threads)
target_include_directories(collective_rejection_test PRIVATE ${PROJECT_SOURCE_DIR}/tests)
if(NOT MSVC)
    target_compile_options(collective_rejection_test PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME collective_rejection_test COMMAND collective_rejection_test)
set_tests_properties(collective_rejection_test PROPERTIES TIMEOUT 300)

add_executable(core_correctness_test core_correctness_test.cpp)
target_link_libraries(core_correctness_test PRIVATE boltccl Threads::Threads)
target_include_directories(core_correctness_test PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/src/collectives ${PROJECT_SOURCE_DIR}/tests)
if(NOT MSVC)
    target_compile_options(core_correctness_test PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME core_correctness_test COMMAND core_correctness_test)
add_test(NAME core_correctness_pipelined_test COMMAND core_correctness_test)
set_tests_properties(core_correctness_pipelined_test PROPERTIES ENVIRONMENT "BOLTCCL_ALLREDUCE_PIPELINE_BYTES=4096")

add_executable(reduction_low_precision_test
    reduction_low_precision_test.cpp
)

target_link_libraries(reduction_low_precision_test
    PRIVATE
        boltccl
        Threads::Threads
)

# low_precision.hpp / reduction_internal.hpp / all_reduce_internal.hpp are not part of the public API; this path is private to
# this one test target (not installed/exported).
target_include_directories(reduction_low_precision_test
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src/collectives
        ${PROJECT_SOURCE_DIR}/tests
)

if(MSVC)
    target_compile_options(reduction_low_precision_test PRIVATE /W4)
else()
    target_compile_options(reduction_low_precision_test PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_test(
    NAME reduction_low_precision_test
    COMMAND reduction_low_precision_test
)
set_tests_properties(reduction_low_precision_test PROPERTIES TIMEOUT 300)

add_executable(reduction_int8_test
    reduction_int8_test.cpp
)

target_link_libraries(reduction_int8_test
    PRIVATE
        boltccl
        Threads::Threads
)

target_include_directories(reduction_int8_test
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src/collectives
        ${PROJECT_SOURCE_DIR}/tests
)

if(MSVC)
    target_compile_options(reduction_int8_test PRIVATE /W4)
else()
    target_compile_options(reduction_int8_test PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_test(
    NAME reduction_int8_test
    COMMAND reduction_int8_test
)
set_tests_properties(reduction_int8_test PROPERTIES TIMEOUT 300)

add_executable(byte_transport_formats_test
    byte_transport_formats_test.cpp
)

target_link_libraries(byte_transport_formats_test
    PRIVATE
        boltccl
        Threads::Threads
)

if(MSVC)
    target_compile_options(byte_transport_formats_test PRIVATE /W4)
else()
    target_compile_options(byte_transport_formats_test PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_test(
    NAME byte_transport_formats_test
    COMMAND byte_transport_formats_test
)
set_tests_properties(byte_transport_formats_test PROPERTIES TIMEOUT 300)

add_executable(reduce_scatter_test
    reduce_scatter_test.cpp
)

target_link_libraries(reduce_scatter_test
    PRIVATE
        boltccl
        Threads::Threads
)

if(MSVC)
    target_compile_options(reduce_scatter_test PRIVATE /W4)
else()
    target_compile_options(reduce_scatter_test PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_test(
    NAME reduce_scatter_test
    COMMAND reduce_scatter_test
)

add_executable(all_gather_ring_test
    all_gather_ring_test.cpp
)

target_link_libraries(all_gather_ring_test
    PRIVATE
        boltccl
        Threads::Threads
)

# all_gather_internal.hpp is not part of the public API — this
# path is private to this one test target, not installed/exported.
target_include_directories(all_gather_ring_test
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src/collectives
)

if(MSVC)
    target_compile_options(all_gather_ring_test PRIVATE /W4)
else()
    target_compile_options(all_gather_ring_test PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_test(
    NAME all_gather_ring_test
    COMMAND all_gather_ring_test
)

add_executable(reduce_scatter_ring_test
    reduce_scatter_ring_test.cpp
)

target_link_libraries(reduce_scatter_ring_test
    PRIVATE
        boltccl
        Threads::Threads
)

# reduce_scatter_internal.hpp / all_gather_internal.hpp are not
# part of the public API — this path is private to this one test
# target, not installed/exported.
target_include_directories(reduce_scatter_ring_test
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src/collectives
)

if(MSVC)
    target_compile_options(reduce_scatter_ring_test PRIVATE /W4)
else()
    target_compile_options(reduce_scatter_ring_test PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_test(
    NAME reduce_scatter_ring_test
    COMMAND reduce_scatter_ring_test
)

add_executable(all_reduce_ring_test
    all_reduce_ring_test.cpp
)

target_link_libraries(all_reduce_ring_test
    PRIVATE
        boltccl
        Threads::Threads
)

# all_reduce_internal.hpp / all_gather_internal.hpp /
# reduce_scatter_internal.hpp are not part of the public API — this
# path is private to this one test target, not installed/exported.
target_include_directories(all_reduce_ring_test
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src/collectives
)

if(MSVC)
    target_compile_options(all_reduce_ring_test PRIVATE /W4)
else()
    target_compile_options(all_reduce_ring_test PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_test(
    NAME all_reduce_ring_test
    COMMAND all_reduce_ring_test
)

add_executable(algorithm_selector_test
    algorithm_selector_test.cpp
)

target_link_libraries(algorithm_selector_test
    PRIVATE
        boltccl
        Threads::Threads
)

# algorithm_selector.hpp is not part of the public API — this path
# is private to this one test target, not installed/exported.
target_include_directories(algorithm_selector_test
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src/collectives
)

if(MSVC)
    target_compile_options(algorithm_selector_test PRIVATE /W4)
else()
    target_compile_options(algorithm_selector_test PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_test(
    NAME algorithm_selector_test
    COMMAND algorithm_selector_test
)

add_executable(ring_executor_test
    ring_executor_test.cpp
)

target_link_libraries(ring_executor_test
    PRIVATE
        boltccl
        Threads::Threads
)

# ring_executor.hpp / all_gather_internal.hpp / all_reduce_internal
# .hpp / reduce_scatter_internal.hpp are not part of the public API
# — this path is private to this one test target, not
# installed/exported.
target_include_directories(ring_executor_test
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src/collectives
)

if(MSVC)
    target_compile_options(ring_executor_test PRIVATE /W4)
else()
    target_compile_options(ring_executor_test PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_test(
    NAME ring_executor_test
    COMMAND ring_executor_test
)

add_executable(ring_pipeline_session_test
    ring_pipeline_session_test.cpp
)

target_link_libraries(ring_pipeline_session_test
    PRIVATE
        boltccl
        Threads::Threads
)

# ring_pipeline_session.hpp is not part of the public API — this
# path is private to this one test target, not installed/exported.
target_include_directories(ring_pipeline_session_test
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src/collectives
)

if(MSVC)
    target_compile_options(ring_pipeline_session_test PRIVATE /W4)
else()
    target_compile_options(ring_pipeline_session_test PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_test(
    NAME ring_pipeline_session_test
    COMMAND ring_pipeline_session_test
)

add_executable(all_gather_pipelined_test
    all_gather_pipelined_test.cpp
)

target_link_libraries(all_gather_pipelined_test
    PRIVATE
        boltccl
        Threads::Threads
)

# all_gather_internal.hpp / ring_executor.hpp are not part of the
# public API — this path is private to this one test target, not
# installed/exported.
target_include_directories(all_gather_pipelined_test
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src/collectives
)

if(MSVC)
    target_compile_options(all_gather_pipelined_test PRIVATE /W4)
else()
    target_compile_options(all_gather_pipelined_test PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_test(
    NAME all_gather_pipelined_test
    COMMAND all_gather_pipelined_test
)

add_executable(reduce_scatter_pipelined_test
    reduce_scatter_pipelined_test.cpp
)

target_link_libraries(reduce_scatter_pipelined_test
    PRIVATE
        boltccl
        Threads::Threads
)

target_include_directories(reduce_scatter_pipelined_test
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src/collectives
)

if(MSVC)
    target_compile_options(reduce_scatter_pipelined_test PRIVATE /W4)
else()
    target_compile_options(reduce_scatter_pipelined_test PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_test(
    NAME reduce_scatter_pipelined_test
    COMMAND reduce_scatter_pipelined_test
)

add_executable(all_reduce_pipelined_test
    all_reduce_pipelined_test.cpp
)

target_link_libraries(all_reduce_pipelined_test
    PRIVATE
        boltccl
        Threads::Threads
)

target_include_directories(all_reduce_pipelined_test
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src/collectives
)

if(MSVC)
    target_compile_options(all_reduce_pipelined_test PRIVATE /W4)
else()
    target_compile_options(all_reduce_pipelined_test PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_test(
    NAME all_reduce_pipelined_test
    COMMAND all_reduce_pipelined_test
)

add_executable(tensor_host_test
    tensor_host_test.cpp
)

target_link_libraries(tensor_host_test
    PRIVATE
        boltccl_tensor_backend
        boltccl
        Threads::Threads
)

if(MSVC)
    target_compile_options(tensor_host_test PRIVATE /W4)
else()
    target_compile_options(tensor_host_test PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_test(
    NAME tensor_host_test
    COMMAND tensor_host_test
)

add_executable(tensor_backend_async_adapter_test
    tensor_backend_async_adapter_test.cpp
)

target_link_libraries(tensor_backend_async_adapter_test
    PRIVATE
        boltccl_tensor_backend
        boltccl
        Threads::Threads
)

if(MSVC)
    target_compile_options(tensor_backend_async_adapter_test PRIVATE /W4)
else()
    target_compile_options(tensor_backend_async_adapter_test PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_test(
    NAME tensor_backend_async_adapter_test
    COMMAND tensor_backend_async_adapter_test
)
set_tests_properties(tensor_backend_async_adapter_test PROPERTIES TIMEOUT 60)

add_executable(communicator_abort_test communicator_abort_test.cpp)
target_link_libraries(communicator_abort_test PRIVATE boltccl Threads::Threads)
add_test(NAME communicator_abort_test COMMAND communicator_abort_test)
set_tests_properties(communicator_abort_test PROPERTIES TIMEOUT 120)

add_executable(communicator_staged_chunk_test communicator_staged_chunk_test.cpp)
target_link_libraries(communicator_staged_chunk_test PRIVATE boltccl Threads::Threads)
add_test(NAME communicator_staged_chunk_test COMMAND communicator_staged_chunk_test)
set_tests_properties(communicator_staged_chunk_test PROPERTIES TIMEOUT 120)
add_test(NAME communicator_staged_chunk_test_chunked COMMAND communicator_staged_chunk_test)
set_tests_properties(communicator_staged_chunk_test_chunked PROPERTIES TIMEOUT 120 ENVIRONMENT "BOLTCCL_STAGED_CHUNK_BYTES=131072")
add_test(NAME communicator_staged_chunk_test_chunked_odd COMMAND communicator_staged_chunk_test)
set_tests_properties(communicator_staged_chunk_test_chunked_odd PROPERTIES TIMEOUT 120 ENVIRONMENT "BOLTCCL_STAGED_CHUNK_BYTES=100003")

# Self-test of the CUDA stream-ordering test driver (port selection, failure propagation, cleanup). It uses a fake rank program, so it needs no GPU.
add_test(NAME communicator_cuda_stream_chunk_driver_test
         COMMAND bash ${PROJECT_SOURCE_DIR}/tests/communicator_cuda_stream_chunk_driver_test.sh ${PROJECT_SOURCE_DIR}/tests/communicator_cuda_stream_chunk_test.sh)
set_tests_properties(communicator_cuda_stream_chunk_driver_test PROPERTIES TIMEOUT 120)

add_executable(communicator_direct_path_test communicator_direct_path_test.cpp)
target_link_libraries(communicator_direct_path_test PRIVATE boltccl Threads::Threads)
add_test(NAME communicator_direct_path_test COMMAND communicator_direct_path_test)
set_tests_properties(communicator_direct_path_test PROPERTIES TIMEOUT 120)
add_test(NAME communicator_direct_path_test_chunked COMMAND communicator_direct_path_test)
set_tests_properties(communicator_direct_path_test_chunked PROPERTIES TIMEOUT 120 ENVIRONMENT "BOLTCCL_STAGED_CHUNK_BYTES=131072")
add_test(NAME communicator_direct_path_test_chunked_odd COMMAND communicator_direct_path_test)
set_tests_properties(communicator_direct_path_test_chunked_odd PROPERTIES TIMEOUT 120 ENVIRONMENT "BOLTCCL_STAGED_CHUNK_BYTES=4096")

add_executable(communicator_staged_chunk_config_test communicator_staged_chunk_config_test.cpp)
target_link_libraries(communicator_staged_chunk_config_test PRIVATE boltccl Threads::Threads)
# The setting is read once per process: one ctest entry per value. "unset" and "empty" use the unmodified environment / an empty value.
foreach(case IN ITEMS "valid:0:0" "valid:4096:4096" "valid:131072:131072" "valid:100003:100003" "valid:max:18446744073709551615"
                      "invalid:text:abc" "invalid:suffix:128K" "invalid:negative:-1" "invalid:plus:+8192" "invalid:fraction:1.5" "invalid:hex:0x20000"
                      "invalid:below_min:4095" "invalid:one:1" "invalid:overflow:18446744073709551616" "invalid:huge:99999999999999999999999")
    string(REPLACE ":" ";" parts "${case}")
    list(GET parts 0 expect)
    list(GET parts 1 label)
    list(GET parts 2 value)
    add_test(NAME communicator_staged_chunk_config_${expect}_${label} COMMAND communicator_staged_chunk_config_test ${expect})
    set_tests_properties(communicator_staged_chunk_config_${expect}_${label} PROPERTIES TIMEOUT 60 ENVIRONMENT "BOLTCCL_STAGED_CHUNK_BYTES=${value}")
endforeach()
add_test(NAME communicator_staged_chunk_config_invalid_space COMMAND communicator_staged_chunk_config_test invalid)
set_tests_properties(communicator_staged_chunk_config_invalid_space PROPERTIES TIMEOUT 60 ENVIRONMENT "BOLTCCL_STAGED_CHUNK_BYTES= 8192")
add_test(NAME communicator_staged_chunk_config_late_ignored COMMAND communicator_staged_chunk_config_test late-ignored)
set_tests_properties(communicator_staged_chunk_config_late_ignored PROPERTIES TIMEOUT 60 ENVIRONMENT_MODIFICATION "BOLTCCL_STAGED_CHUNK_BYTES=unset:")
add_test(NAME communicator_staged_chunk_config_late_recovers COMMAND communicator_staged_chunk_config_test late-recovers)
set_tests_properties(communicator_staged_chunk_config_late_recovers PROPERTIES TIMEOUT 60 ENVIRONMENT_MODIFICATION "BOLTCCL_STAGED_CHUNK_BYTES=unset:")
add_test(NAME communicator_staged_chunk_config_valid_unset COMMAND communicator_staged_chunk_config_test valid)
set_tests_properties(communicator_staged_chunk_config_valid_unset PROPERTIES TIMEOUT 60 ENVIRONMENT_MODIFICATION "BOLTCCL_STAGED_CHUNK_BYTES=unset:")
add_test(NAME communicator_staged_chunk_config_valid_empty COMMAND communicator_staged_chunk_config_test valid)
set_tests_properties(communicator_staged_chunk_config_valid_empty PROPERTIES TIMEOUT 60 ENVIRONMENT "BOLTCCL_STAGED_CHUNK_BYTES=")

# The overlap mechanism against a paced fake transport, a stage delay and a lock shared with a paced receive commit (timing checks skipped under a sanitizer).
add_executable(send_ahead_paced_test send_ahead_paced_test.cpp)
target_include_directories(send_ahead_paced_test PRIVATE ${PROJECT_SOURCE_DIR}/src/core)
target_link_libraries(send_ahead_paced_test PRIVATE boltccl Threads::Threads)
add_test(NAME send_ahead_paced_test COMMAND send_ahead_paced_test)
set_tests_properties(send_ahead_paced_test PROPERTIES TIMEOUT 300 RUN_SERIAL TRUE)
add_executable(communicator_send_ahead_config_test communicator_send_ahead_config_test.cpp)
target_link_libraries(communicator_send_ahead_config_test PRIVATE boltccl Threads::Threads)
# BOLTCCL_ALLREDUCE_SEND_AHEAD is read once per process: one ctest entry per value (0, 1 and empty are valid; anything else is invalid_argument at creation).
foreach(case IN ITEMS "valid:zero:0" "valid:one:1" "valid:empty:" "invalid:two:2" "invalid:text:yes" "invalid:negative:-1" "invalid:space: 1" "invalid:true:true")
    string(REPLACE ":" ";" parts "${case}")
    list(GET parts 0 expect)
    list(GET parts 1 label)
    list(LENGTH parts nparts)
    set(value "")
    if(nparts GREATER 2)
        list(GET parts 2 value)
    endif()
    add_test(NAME communicator_send_ahead_config_${expect}_${label} COMMAND communicator_send_ahead_config_test ${expect})
    set_tests_properties(communicator_send_ahead_config_${expect}_${label} PROPERTIES TIMEOUT 60 ENVIRONMENT "BOLTCCL_ALLREDUCE_SEND_AHEAD=${value}")
endforeach()
add_test(NAME communicator_send_ahead_config_late_recovers COMMAND communicator_send_ahead_config_test late-recovers)
set_tests_properties(communicator_send_ahead_config_late_recovers PROPERTIES TIMEOUT 60 ENVIRONMENT_MODIFICATION "BOLTCCL_ALLREDUCE_SEND_AHEAD=unset:")
add_test(NAME communicator_send_ahead_config_valid_unset COMMAND communicator_send_ahead_config_test valid)
set_tests_properties(communicator_send_ahead_config_valid_unset PROPERTIES TIMEOUT 60 ENVIRONMENT_MODIFICATION "BOLTCCL_ALLREDUCE_SEND_AHEAD=unset:")

add_executable(communicator_collectives_test
    communicator_collectives_test.cpp
)
target_link_libraries(communicator_collectives_test PRIVATE boltccl Threads::Threads)
if(MSVC)
    target_compile_options(communicator_collectives_test PRIVATE /W4)
else()
    target_compile_options(communicator_collectives_test PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME communicator_collectives_test COMMAND communicator_collectives_test)
set_tests_properties(communicator_collectives_test PROPERTIES TIMEOUT 120)

add_executable(communicator_test
    communicator_test.cpp
)

target_link_libraries(communicator_test
    PRIVATE
        boltccl
        Threads::Threads
)

if(MSVC)
    target_compile_options(communicator_test PRIVATE /W4)
else()
    target_compile_options(communicator_test PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_test(
    NAME communicator_test
    COMMAND communicator_test
)
set_tests_properties(communicator_test PROPERTIES TIMEOUT 60)

# The internal latency trace (on: ordered events per operation; `off` argument: nothing recorded).
add_executable(latency_trace_test latency_trace_test.cpp)
target_link_libraries(latency_trace_test PRIVATE boltccl Threads::Threads)
add_test(NAME latency_trace_test COMMAND latency_trace_test)
add_test(NAME latency_trace_off_test COMMAND latency_trace_test off)
set_tests_properties(latency_trace_test latency_trace_off_test PROPERTIES TIMEOUT 60)

add_executable(metal_shared_direct_async_backend_test
    metal_shared_direct_async_backend_test.cpp
)

target_link_libraries(metal_shared_direct_async_backend_test
    PRIVATE
        boltccl_tensor_backend
        boltccl
        Threads::Threads
)

if(MSVC)
    target_compile_options(metal_shared_direct_async_backend_test PRIVATE /W4)
else()
    target_compile_options(metal_shared_direct_async_backend_test PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_test(
    NAME metal_shared_direct_async_backend_test
    COMMAND metal_shared_direct_async_backend_test
)
set_tests_properties(metal_shared_direct_async_backend_test PROPERTIES TIMEOUT 60)

# Exercises boltccl_tensor_transfer_bench's --timing-scope
# ready/produce CLI behavior by spawning the actual compiled
# binary -- its logic lives in that .cpp's anonymous namespace, so
# this is the CLI's real testable surface. Host backend only, so
# no CUDA/Metal dependency.
add_executable(tensor_timing_scope_test
    tensor_timing_scope_test.cpp
)

target_compile_definitions(tensor_timing_scope_test
    PRIVATE
        BOLTCCL_TENSOR_BENCH_PATH="$<TARGET_FILE:boltccl_tensor_transfer_bench>"
)

# $<TARGET_FILE:...> only supplies the path; it does not itself
# make `cmake --build` build that target first, so this test could
# otherwise run against a stale or missing binary.
add_dependencies(tensor_timing_scope_test boltccl_tensor_transfer_bench)

if(MSVC)
    target_compile_options(tensor_timing_scope_test PRIVATE /W4)
else()
    target_compile_options(tensor_timing_scope_test PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_test(
    NAME tensor_timing_scope_test
    COMMAND tensor_timing_scope_test
)

if(BOLTCCL_ENABLE_CUDA)
    add_executable(tensor_cuda_test
        tensor_cuda_test.cpp
    )

    target_link_libraries(tensor_cuda_test
        PRIVATE
            boltccl_tensor_backend
            boltccl
            Threads::Threads
    )

    if(MSVC)
        target_compile_options(tensor_cuda_test PRIVATE /W4)
    else()
        target_compile_options(tensor_cuda_test PRIVATE
            -Wall
            -Wextra
            -Wpedantic
        )
    endif()

    add_test(
        NAME tensor_cuda_test
        COMMAND tensor_cuda_test
    )

    add_executable(cuda_chunked_async_backend_test
        cuda_chunked_async_backend_test.cpp
    )

    target_link_libraries(cuda_chunked_async_backend_test
        PRIVATE
            boltccl_tensor_backend
            boltccl
            Threads::Threads
    )

    if(MSVC)
        target_compile_options(cuda_chunked_async_backend_test PRIVATE /W4)
    else()
        target_compile_options(cuda_chunked_async_backend_test PRIVATE
            -Wall
            -Wextra
            -Wpedantic
        )
    endif()

    add_test(
        NAME cuda_chunked_async_backend_test
        COMMAND cuda_chunked_async_backend_test
    )

    add_executable(cuda_bucket_compute_test
        cuda_bucket_compute_test.cpp
    )

    target_link_libraries(cuda_bucket_compute_test
        PRIVATE
            boltccl_tensor_backend
            boltccl
            Threads::Threads
    )

    if(MSVC)
        target_compile_options(cuda_bucket_compute_test PRIVATE /W4)
    else()
        target_compile_options(cuda_bucket_compute_test PRIVATE
            -Wall
            -Wextra
            -Wpedantic
        )
    endif()

    add_test(
        NAME cuda_bucket_compute_test
        COMMAND cuda_bucket_compute_test
    )

    add_executable(communicator_cuda_staging_test communicator_cuda_staging_test.cpp)
    target_include_directories(communicator_cuda_staging_test PRIVATE ${PROJECT_SOURCE_DIR}/src/cuda)
    target_link_libraries(communicator_cuda_staging_test PRIVATE boltccl_tensor_backend CUDA::cudart Threads::Threads)
    add_test(NAME communicator_cuda_staging_test COMMAND communicator_cuda_staging_test)
    set_tests_properties(communicator_cuda_staging_test PROPERTIES TIMEOUT 300)

    # Producer/consumer ordering of CUDA memory, two processes (one rank each) so each rank can have its own BOLTCCL_STAGED_CHUNK_BYTES ("-" = unset).
    add_executable(communicator_cuda_stream_chunk_test communicator_cuda_stream_chunk_test.cu)
    target_include_directories(communicator_cuda_stream_chunk_test PRIVATE ${PROJECT_SOURCE_DIR}/src/cuda)
    target_link_libraries(communicator_cuda_stream_chunk_test PRIVATE boltccl_tensor_backend boltccl CUDA::cudart Threads::Threads)
    foreach(pair IN ITEMS "-:-" "131072:131072" "262144:262144" "100003:100003" "131072:-" "-:262144" "4096:524288")
        string(REPLACE ":" ";" settings "${pair}")
        list(GET settings 0 chunk0)
        list(GET settings 1 chunk1)
        string(REPLACE "-" "unset" label0 "${chunk0}")
        string(REPLACE "-" "unset" label1 "${chunk1}")
        add_test(NAME communicator_cuda_stream_chunk_test_${label0}_${label1}
                 COMMAND ${PROJECT_SOURCE_DIR}/tests/communicator_cuda_stream_chunk_test.sh $<TARGET_FILE:communicator_cuda_stream_chunk_test> ${chunk0} ${chunk1})
        set_tests_properties(communicator_cuda_stream_chunk_test_${label0}_${label1} PROPERTIES TIMEOUT 300)
    endforeach()

    add_executable(cuda_submit_bench ${PROJECT_SOURCE_DIR}/benchmarks/tensor/cuda_submit_bench.cpp)
    target_link_libraries(cuda_submit_bench PRIVATE boltccl_tensor_backend CUDA::cudart Threads::Threads ${CMAKE_DL_LIBS})
    add_library(cuda_alloc_interpose SHARED ${PROJECT_SOURCE_DIR}/benchmarks/tensor/cuda_alloc_interpose.cpp)
    target_link_libraries(cuda_alloc_interpose PRIVATE ${CMAKE_DL_LIBS})

    add_executable(communicator_collectives_cuda_test
        communicator_collectives_cuda_test.cpp
    )
    target_link_libraries(communicator_collectives_cuda_test PRIVATE boltccl_tensor_backend CUDA::cudart Threads::Threads)
    add_test(NAME communicator_collectives_cuda_test COMMAND communicator_collectives_cuda_test)
    set_tests_properties(communicator_collectives_cuda_test PROPERTIES TIMEOUT 120)

    add_executable(mixed_domain_cuda_test
        mixed_domain_cuda_test.cpp
    )
    target_link_libraries(mixed_domain_cuda_test PRIVATE boltccl_tensor_backend boltccl CUDA::cudart Threads::Threads)
    add_test(NAME mixed_domain_cuda_test COMMAND mixed_domain_cuda_test)
    set_tests_properties(mixed_domain_cuda_test PROPERTIES TIMEOUT 600)
    list(APPEND boltccl_dynamic_port_tests mixed_domain_cuda_test)

    add_executable(communicator_nrank_cuda_test
        communicator_nrank_cuda_test.cpp
    )
    target_link_libraries(communicator_nrank_cuda_test PRIVATE boltccl_tensor_backend boltccl CUDA::cudart Threads::Threads)
    add_test(NAME communicator_nrank_cuda_test COMMAND communicator_nrank_cuda_test)
    set_tests_properties(communicator_nrank_cuda_test PROPERTIES TIMEOUT 300)
    list(APPEND boltccl_dynamic_port_tests communicator_nrank_cuda_test)

    # N=2 all_gather with device memory: contents, abort, peer exit, destruction, no access to the buffers after a terminal Work. Unset and two staged chunk settings.
    add_executable(communicator_n2_all_gather_cuda_test communicator_n2_all_gather_cuda_test.cpp)
    target_include_directories(communicator_n2_all_gather_cuda_test PRIVATE ${PROJECT_SOURCE_DIR}/src/core)
    target_link_libraries(communicator_n2_all_gather_cuda_test PRIVATE boltccl_tensor_backend boltccl CUDA::cudart Threads::Threads)
    add_test(NAME communicator_n2_all_gather_cuda_test COMMAND communicator_n2_all_gather_cuda_test)
    add_test(NAME communicator_n2_all_gather_cuda_test_chunk131072 COMMAND communicator_n2_all_gather_cuda_test)
    add_test(NAME communicator_n2_all_gather_cuda_test_chunk100003 COMMAND communicator_n2_all_gather_cuda_test)
    set_tests_properties(communicator_n2_all_gather_cuda_test communicator_n2_all_gather_cuda_test_chunk131072 communicator_n2_all_gather_cuda_test_chunk100003 PROPERTIES TIMEOUT 900)
    set_tests_properties(communicator_n2_all_gather_cuda_test_chunk131072 PROPERTIES ENVIRONMENT "BOLTCCL_STAGED_CHUNK_BYTES=131072")
    set_tests_properties(communicator_n2_all_gather_cuda_test_chunk100003 PROPERTIES ENVIRONMENT "BOLTCCL_STAGED_CHUNK_BYTES=100003")
    list(APPEND boltccl_dynamic_port_tests communicator_n2_all_gather_cuda_test communicator_n2_all_gather_cuda_test_chunk131072 communicator_n2_all_gather_cuda_test_chunk100003)

    # N=2 all_reduce with the chunk pipeline on and device memory: contents of every datatype, abort, peer exit, destruction and the no-late-access sentinel.
    # Pipeline chunk x staged chunk: the pipeline's chunk is itself the staged transfer size unless the staged setting splits it further.
    add_executable(communicator_n2_all_reduce_cuda_test communicator_n2_all_reduce_cuda_test.cpp)
    target_include_directories(communicator_n2_all_reduce_cuda_test PRIVATE ${PROJECT_SOURCE_DIR}/src/core)
    target_link_libraries(communicator_n2_all_reduce_cuda_test PRIVATE boltccl_tensor_backend boltccl CUDA::cudart Threads::Threads)
    add_test(NAME communicator_n2_all_reduce_cuda_test_pipe65536 COMMAND communicator_n2_all_reduce_cuda_test)
    add_test(NAME communicator_n2_all_reduce_cuda_test_pipe65536_chunk131072 COMMAND communicator_n2_all_reduce_cuda_test)
    add_test(NAME communicator_n2_all_reduce_cuda_test_pipe4160_chunk100003 COMMAND communicator_n2_all_reduce_cuda_test)
    add_test(NAME communicator_n2_all_reduce_cuda_test_off COMMAND communicator_n2_all_reduce_cuda_test)
    set_tests_properties(communicator_n2_all_reduce_cuda_test_pipe65536 PROPERTIES ENVIRONMENT "BOLTCCL_ALLREDUCE_PIPELINE_BYTES=65536")
    set_tests_properties(communicator_n2_all_reduce_cuda_test_pipe65536_chunk131072 PROPERTIES ENVIRONMENT "BOLTCCL_ALLREDUCE_PIPELINE_BYTES=65536;BOLTCCL_STAGED_CHUNK_BYTES=131072")
    set_tests_properties(communicator_n2_all_reduce_cuda_test_pipe4160_chunk100003 PROPERTIES ENVIRONMENT "BOLTCCL_ALLREDUCE_PIPELINE_BYTES=4160;BOLTCCL_STAGED_CHUNK_BYTES=100003")
    set_tests_properties(communicator_n2_all_reduce_cuda_test_off PROPERTIES ENVIRONMENT "BOLTCCL_ALLREDUCE_PIPELINE_BYTES=0")
    set_tests_properties(communicator_n2_all_reduce_cuda_test_pipe65536 communicator_n2_all_reduce_cuda_test_pipe65536_chunk131072 communicator_n2_all_reduce_cuda_test_pipe4160_chunk100003 communicator_n2_all_reduce_cuda_test_off PROPERTIES TIMEOUT 900)
    list(APPEND boltccl_dynamic_port_tests communicator_n2_all_reduce_cuda_test_pipe65536 communicator_n2_all_reduce_cuda_test_pipe65536_chunk131072 communicator_n2_all_reduce_cuda_test_pipe4160_chunk100003 communicator_n2_all_reduce_cuda_test_off)

    add_executable(reduction_low_precision_cuda_test
        reduction_low_precision_cuda_test.cpp
    )
    target_link_libraries(reduction_low_precision_cuda_test PRIVATE boltccl_tensor_backend boltccl CUDA::cudart Threads::Threads)
    target_include_directories(reduction_low_precision_cuda_test
        PRIVATE
            ${PROJECT_SOURCE_DIR}/src/collectives
            ${PROJECT_SOURCE_DIR}/tests
    )
    add_test(NAME reduction_low_precision_cuda_test COMMAND reduction_low_precision_cuda_test)
    set_tests_properties(reduction_low_precision_cuda_test PROPERTIES TIMEOUT 300)

    add_executable(byte_transport_formats_cuda_test
        byte_transport_formats_test.cpp
    )
    target_compile_definitions(byte_transport_formats_cuda_test PRIVATE BYTE_TEST_WITH_CUDA)
    target_link_libraries(byte_transport_formats_cuda_test PRIVATE boltccl_tensor_backend boltccl CUDA::cudart Threads::Threads)
    add_test(NAME byte_transport_formats_cuda_test COMMAND byte_transport_formats_cuda_test)
    set_tests_properties(byte_transport_formats_cuda_test PROPERTIES TIMEOUT 300)

    add_executable(communicator_cuda_test
        communicator_cuda_test.cpp
    )

    target_link_libraries(communicator_cuda_test
        PRIVATE
            boltccl_tensor_backend
            boltccl
            Threads::Threads
    )

    if(MSVC)
        target_compile_options(communicator_cuda_test PRIVATE /W4)
    else()
        target_compile_options(communicator_cuda_test PRIVATE
            -Wall
            -Wextra
            -Wpedantic
        )
    endif()

    add_test(
        NAME communicator_cuda_test
        COMMAND communicator_cuda_test
    )
    set_tests_properties(communicator_cuda_test PROPERTIES TIMEOUT 180)

    add_executable(cuda_reduce_backend_test
        cuda_reduce_backend_test.cpp
    )

    target_link_libraries(cuda_reduce_backend_test
        PRIVATE
            boltccl_tensor_backend
            boltccl
            Threads::Threads
    )

    if(MSVC)
        target_compile_options(cuda_reduce_backend_test PRIVATE /W4)
    else()
        target_compile_options(cuda_reduce_backend_test PRIVATE
            -Wall
            -Wextra
            -Wpedantic
        )
    endif()

    add_test(
        NAME cuda_reduce_backend_test
        COMMAND cuda_reduce_backend_test
    )

    # Exercises cuda_sync_bench's synchronization- mode/H2D/D2H
    # correctness and CLI validation by spawning the actual compiled
    # binary -- it is a standalone diagnostic tool (a plain main(),
    # not a library), so this is its real testable surface, exactly
    # as tensor_timing_scope_test does for
    # boltccl_tensor_transfer_bench.
    add_executable(cuda_sync_bench_test
        cuda_sync_bench_test.cpp
    )

    target_compile_definitions(cuda_sync_bench_test
        PRIVATE
            BOLTCCL_CUDA_SYNC_BENCH_PATH="$<TARGET_FILE:cuda_sync_bench>"
    )

    add_dependencies(cuda_sync_bench_test cuda_sync_bench)

    if(MSVC)
        target_compile_options(cuda_sync_bench_test PRIVATE /W4)
    else()
        target_compile_options(cuda_sync_bench_test PRIVATE
            -Wall
            -Wextra
            -Wpedantic
        )
    endif()

    add_test(
        NAME cuda_sync_bench_test
        COMMAND cuda_sync_bench_test
    )
endif()

if(BOLTCCL_ENABLE_METAL)
    add_executable(tensor_metal_test
        tensor_metal_test.mm
    )

    target_link_libraries(tensor_metal_test
        PRIVATE
            boltccl_tensor_backend
            boltccl
            Threads::Threads
    )

    target_compile_options(tensor_metal_test PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )

    add_test(
        NAME tensor_metal_test
        COMMAND tensor_metal_test
    )

    add_executable(communicator_metal_test
        communicator_metal_test.mm
    )

    target_link_libraries(communicator_metal_test
        PRIVATE
            boltccl
            Threads::Threads
            "-framework Metal"
            "-framework Foundation"
    )

    target_compile_options(communicator_metal_test PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )

    add_test(
        NAME communicator_metal_test
        COMMAND communicator_metal_test
    )
    set_tests_properties(communicator_metal_test PROPERTIES TIMEOUT 60)

    add_executable(metal_reduce_backend_test
        metal_reduce_backend_test.cpp
    )

    target_link_libraries(metal_reduce_backend_test
        PRIVATE
            boltccl_tensor_backend
            boltccl
            Threads::Threads
    )

    target_compile_options(metal_reduce_backend_test PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )

    add_test(
        NAME metal_reduce_backend_test
        COMMAND metal_reduce_backend_test
    )
endif()

# the TB4 latency work scripts and opt-in benchmark telemetry; no physical
# TB4 required.
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
    add_test(NAME tb4_sweep_test
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/tb4_sweep_test.py)
    add_test(NAME tb4_health_test
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/tb4_health_test.py)
    add_test(NAME tensor_diagnostics_test
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/tensor_diagnostics_test.py
                $<TARGET_FILE:boltccl_tensor_transfer_bench>)
    add_test(NAME tb4_trace_analysis_test
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/tb4_trace_analysis_test.py)
    add_test(NAME tb4_receive_trace_test
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/tb4_receive_trace_test.py)
    add_test(NAME tb4_runtime_state_test
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/tb4_runtime_state_test.py)
    add_test(NAME analyze_training_interference_test
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/analyze_training_interference_test.py)
    add_test(NAME analyze_async_transport_test
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/analyze_async_transport_test.py)
    set_tests_properties(tb4_sweep_test tb4_health_test tensor_diagnostics_test tb4_trace_analysis_test tb4_receive_trace_test tb4_runtime_state_test analyze_training_interference_test analyze_async_transport_test
        PROPERTIES TIMEOUT 90)
endif()

# Every test binds fixed loopback ports (and the Python harness tests spawn tools on dynamic ones), and the ranges are dense: pairs of tests hard-code the
# SAME base (28820, 28900, 29100, 29550, 32100), and Communicator-based tests also bind a data port at control port + 1000 that lands inside other tests'
# ranges (e.g. communicator_test 29100 -> 30100 vs reduce_test 30100). Run in parallel they intermittently fail with "bind failed ... Address already in
# use" (seen as a Mac hetero_allreduce_test failure in vLLM pipeline-parallel study, tensor_backend_async_adapter_test and, in low-precision datatype,
# reduce_test on Linux). One shared RESOURCE_LOCK makes ctest run them one at a time whatever -j says, and covers tests added later automatically. The
# N-rank runtime work tests allocate every port dynamically (listed in boltccl_dynamic_port_tests) and are left out of the lock.
# Tests that need a Metal GPU report this text when the machine has none (a hosted macOS runner is a virtual machine without one); ctest then lists them as
# skipped instead of failed, and on a Mac with a GPU they run normally.
foreach(t tensor_backend_async_adapter_test metal_shared_direct_async_backend_test communicator_metal_test metal_reduce_backend_test)
    if(TEST ${t})
        set_tests_properties(${t} PROPERTIES SKIP_REGULAR_EXPRESSION "no Metal device available")
    endif()
endforeach()

get_property(boltccl_all_tests DIRECTORY PROPERTY TESTS)
foreach(t IN LISTS boltccl_all_tests)
    if(NOT t IN_LIST boltccl_dynamic_port_tests)
        set_property(TEST ${t} APPEND PROPERTY RESOURCE_LOCK "boltccl_loopback_ports")
    endif()
endforeach()
