# Tests of the VerbsLink core and the native transport (opt-in: BOLTCCL_BUILD_VERBS_LINK). The code under test is part of libboltccl; these
# targets add the mock Verbs fabric. None of them opens a device: the adapter test drives the adapter through a fake call table.

find_package(Threads REQUIRED)
# Internal (not installed) headers such as <boltccl/tcp.hpp>, see tests/CMakeLists.txt.
include_directories(${PROJECT_SOURCE_DIR}/src/internal)

add_library(boltccl_verbs_test_fabric STATIC ${CMAKE_CURRENT_SOURCE_DIR}/mock_fabric.cpp)
target_compile_features(boltccl_verbs_test_fabric PUBLIC cxx_std_17)
target_compile_options(boltccl_verbs_test_fabric PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(boltccl_verbs_test_fabric PUBLIC boltccl)

set(verbs_tests verbs_link_test verbs_link_adversarial_test verbs_lease_test verbs_transport_test verbs_link_close_drain_test native_transport_test
    native_qualify_scenarios_test native_multi_test ring_admission_test k01_coalesce_test)
if(BOLTCCL_ENABLE_NATIVE_VERBS)
    list(APPEND verbs_tests verbs_adapter_test verbs_event_probe_test)
endif()

foreach(t ${verbs_tests})
    add_executable(${t} ${CMAKE_CURRENT_SOURCE_DIR}/${t}.cpp)
    target_link_libraries(${t} PRIVATE boltccl_verbs_test_fabric boltccl Threads::Threads)
    target_compile_options(${t} PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME ${t} COMMAND ${t})
endforeach()

# These tests bind fixed loopback ports (and data ports at control + 1000) that overlap the ranges of tests in tests/CMakeLists.txt, so they share that
# file's RESOURCE_LOCK; run in parallel (ctest -j) they failed intermittently with a refused or crossed connection (r.ok() false, a point-to-point
# size mismatch that belonged to another test's traffic). The mock-only tests bind nothing and stay parallel.
foreach(t native_transport_test native_multi_test native_qualify_scenarios_test)
    set_property(TEST ${t} APPEND PROPERTY RESOURCE_LOCK "boltccl_loopback_ports")
endforeach()

# Send-ahead together with R1+P over the mock fabric: the switches are read once per process, so the test has its own process and environment.
add_test(NAME verbs_transport_send_ahead COMMAND verbs_transport_test all_reduce_send_ahead_over_link)
set_tests_properties(verbs_transport_send_ahead PROPERTIES ENVIRONMENT "BOLTCCL_ALLREDUCE_SEND_AHEAD=1")

target_compile_definitions(ring_admission_test PRIVATE BOLTCCL_RING_CONTRACT_FILE="${CMAKE_CURRENT_SOURCE_DIR}/ring_contract.txt")
# The BoltCCL side of the BCCL-7I ring contract against its pinned copy (the driver comparison is run by hand with --driver).
find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    add_test(NAME ring_contract_drift COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/check_ring_contract.py --repo ${CMAKE_SOURCE_DIR})
endif()

# The hardware qualification program (run by hand; see its header). Not a test.
add_executable(native_qualify ${CMAKE_CURRENT_SOURCE_DIR}/native_qualify.cpp)
target_link_libraries(native_qualify PRIVATE boltccl Threads::Threads)
target_compile_options(native_qualify PRIVATE -Wall -Wextra -Wpedantic)
