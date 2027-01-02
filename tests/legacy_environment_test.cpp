// BoltCCL 0.9.0 reads no pre-rename environment variable and must not ignore one silently: an old explicit TCP restriction (TBCCL_TRANSPORT=tcp) can
// otherwise leave a host with RDMA activated free to select native. No sockets to a peer, no hardware: single-rank bootstrap only.

#include <boltccl/boltccl.h>
#include <boltccl/error.hpp>

#include "test_utils.hpp"
#include "transport/verbs/native_config.hpp"
#include "core/legacy_environment.hpp"

#include <cstdlib>
#include <iostream>
#include <string>

using boltccl_test::expect;

namespace
{

std::string refusal()
{
    try
    {
        boltccl::reject_legacy_environment();
    }
    catch (const boltccl::Error &e)
    {
        return e.what();
    }
    return "";
}

bool has(const std::string &text, const std::string &needle) { return text.find(needle) != std::string::npos; }

// A one-rank communicator through the public C API. Returns the result of boltcclBootstrapComplete.
boltcclResult_t single_rank_complete()
{
    boltcclUniqueId id;
    if (boltcclGetUniqueId(&id) != BOLTCCL_SUCCESS) return BOLTCCL_INTERNAL_ERROR;
    boltcclBootstrap_t bootstrap = nullptr;
    boltcclResult_t r = boltcclBootstrapBegin(0, 1, &id, nullptr, &bootstrap);
    if (r != BOLTCCL_SUCCESS) return r;
    boltcclEndpointBlob blob{};
    blob.struct_size = sizeof(blob);
    r = boltcclBootstrapGetEndpoint(bootstrap, &blob);
    boltcclComm_t comm = nullptr;
    if (r == BOLTCCL_SUCCESS) r = boltcclBootstrapComplete(bootstrap, &blob, 1, &comm);
    if (comm != nullptr) boltcclCommDestroy(comm);
    boltcclBootstrapDestroy(bootstrap);
    return r;
}

void clean()
{
    for (const char *name : {"TBCCL_TRANSPORT", "TBCCL_VERBS_DEVICE", "TORCH_TBCCL_TRACE", "VLLM_TBCCL_ENABLE", "EXO_TBCCL_TRACE", "BOLTCCL_TRANSPORT"}) unsetenv(name);
}

} // namespace

int main()
{
    clean();

    // Nothing legacy is set: no refusal, and an explicit new TCP restriction is honoured (no native setup is produced).
    expect(refusal().empty(), "a clean environment is accepted");
    setenv("BOLTCCL_TRANSPORT", "tcp", 1);
    expect(!boltccl::detail::verbs::native_setup_from_environment().factory, "BOLTCCL_TRANSPORT=tcp selects no native transport");
    expect(single_rank_complete() == BOLTCCL_SUCCESS, "a communicator is created with the new explicit TCP setting");
    clean();

    // The old explicit TCP restriction alone: refused, naming the replacement, by the setup parser and by communicator creation. It must never be read as "unset".
    setenv("TBCCL_TRANSPORT", "tcp", 1);
    const std::string message = refusal();
    expect(has(message, "TBCCL_TRANSPORT -> BOLTCCL_TRANSPORT"), "the message names the replacement: " + message);
    expect(has(message, "no aliases") || has(message, "no longer read"), "the message says the name is not read");
    bool threw = false;
    try
    {
        (void)boltccl::detail::verbs::native_setup_from_environment();
    }
    catch (const boltccl::Error &e)
    {
        threw = e.code() == boltccl::ErrorCode::InvalidArgument;
    }
    expect(threw, "the native setup parser refuses the old TBCCL_TRANSPORT=tcp instead of treating the transport as unset");
    expect(single_rank_complete() == BOLTCCL_INVALID_ARGUMENT, "communicator creation is refused, for every world size, while an old variable is set");

    // Every old prefix of the family is refused, several at once are all listed, and the new names beside them do not excuse them.
    unsetenv("TBCCL_TRANSPORT");
    setenv("TORCH_TBCCL_TRACE", "1", 1);
    setenv("VLLM_TBCCL_ENABLE", "1", 1);
    setenv("EXO_TBCCL_TRACE", "1", 1);
    setenv("BOLTCCL_TRANSPORT", "tcp", 1);
    const std::string many = refusal();
    expect(has(many, "TORCH_TBCCL_TRACE -> TORCH_BOLTCCL_TRACE"), "torch prefix: " + many);
    expect(has(many, "VLLM_TBCCL_ENABLE -> VLLM_BOLTCCL_ENABLE"), "vllm prefix: " + many);
    expect(has(many, "EXO_TBCCL_TRACE -> EXO_BOLTCCL_TRACE"), "exo prefix: " + many);
    clean();

    expect(refusal().empty(), "once the old variables are unset the process is accepted again");
    std::cout << "legacy_environment_test: OK\n";
    return 0;
}
