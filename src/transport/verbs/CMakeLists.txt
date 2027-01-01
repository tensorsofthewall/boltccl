# Tests of the VerbsLink core and the native transport (opt-in: TBCCL_BUILD_VERBS_LINK). The code under test is part of libtbccl; these
# targets add the mock Verbs fabric. None of them opens a device: the adapter test drives the adapter through a fake call table.

find_package(Threads REQUIRED)

add_library(tbccl_verbs_test_fabric STATIC ${CMAKE_SOURCE_DIR}/tests/verbs/mock_fabric.cpp)
target_compile_features(tbccl_verbs_test_fabric PUBLIC cxx_std_17)
target_compile_options(tbccl_verbs_test_fabric PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(tbccl_verbs_test_fabric PUBLIC tbccl)

set(verbs_tests verbs_link_test verbs_link_adversarial_test verbs_lease_test verbs_transport_test verbs_link_close_drain_test)
if(EXISTS ${CMAKE_SOURCE_DIR}/tests/verbs/native_transport_test.cpp)
    list(APPEND verbs_tests native_transport_test)
endif()
list(APPEND verbs_tests native_qualify_scenarios_test native_multi_test ring_admission_test k01_coalesce_test)
if(TBCCL_ENABLE_NATIVE_VERBS AND EXISTS ${CMAKE_SOURCE_DIR}/tests/verbs/verbs_adapter_test.cpp)
    list(APPEND verbs_tests verbs_adapter_test)
endif()

if(TBCCL_ENABLE_NATIVE_VERBS AND EXISTS ${CMAKE_SOURCE_DIR}/tests/verbs/verbs_event_probe_test.cpp)
    list(APPEND verbs_tests verbs_event_probe_test)
endif()

foreach(t ${verbs_tests})
    add_executable(${t} ${CMAKE_SOURCE_DIR}/tests/verbs/${t}.cpp)
    target_link_libraries(${t} PRIVATE tbccl_verbs_test_fabric tbccl Threads::Threads)
    target_compile_options(${t} PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME ${t} COMMAND ${t})
endforeach()

# Send-ahead together with R1+P over the mock fabric: the switches are read once per process, so the test has its own process and environment.
add_test(NAME verbs_transport_send_ahead COMMAND verbs_transport_test all_reduce_send_ahead_over_link)
set_tests_properties(verbs_transport_send_ahead PROPERTIES ENVIRONMENT "TBCCL_ALLREDUCE_SEND_AHEAD=1")

target_compile_definitions(ring_admission_test PRIVATE TBCCL_RING_CONTRACT_FILE="${CMAKE_SOURCE_DIR}/tests/verbs/ring_contract.txt")
# The BoltCCL side of the BCCL-7I ring contract against its pinned copy (the driver comparison is run by hand with --driver).
find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    add_test(NAME ring_contract_drift COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/check_ring_contract.py --repo ${CMAKE_SOURCE_DIR})
endif()

# The hardware qualification program (run by hand; see its header). Not a test.
add_executable(native_qualify ${CMAKE_SOURCE_DIR}/tests/verbs/native_qualify.cpp)
target_link_libraries(native_qualify PRIVATE tbccl Threads::Threads)
target_compile_options(native_qualify PRIVATE -Wall -Wextra -Wpedantic)
