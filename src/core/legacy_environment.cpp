#include "legacy_environment.hpp"

#include <boltccl/error.hpp>

#include <cstring>
#include <string>
#include <vector>

#if defined(__APPLE__)
#include <crt_externs.h>
#else
extern char **environ;
#endif

namespace boltccl {
namespace {

char **process_environment()
{
#if defined(__APPLE__)
    return *_NSGetEnviron();
#else
    return environ;
#endif
}

// The old prefixes, each with the prefix that replaces it.
struct Prefix
{
    const char *legacy;
    const char *current;
};
constexpr Prefix kPrefixes[] = {
    {"TBCCL_", "BOLTCCL_"},
    {"TORCH_TBCCL_", "TORCH_BOLTCCL_"},
    {"VLLM_TBCCL_", "VLLM_BOLTCCL_"},
    {"EXO_TBCCL_", "EXO_BOLTCCL_"},
};

} // namespace

void reject_legacy_environment()
{
    char **env = process_environment();
    if (env == nullptr) return;
    std::string found;
    for (char **entry = env; *entry != nullptr; ++entry)
    {
        const char *eq = std::strchr(*entry, '=');
        const std::string name = eq != nullptr ? std::string(*entry, static_cast<std::size_t>(eq - *entry)) : std::string(*entry);
        for (const Prefix &p : kPrefixes)
        {
            const std::size_t n = std::strlen(p.legacy);
            if (name.compare(0, n, p.legacy) != 0) continue;
            if (!found.empty()) found += "; ";
            found += name + " -> " + p.current + name.substr(n);
            break;
        }
    }
    if (found.empty()) return;
    throw Error(ErrorCode::InvalidArgument,
                "invalid_argument: the environment sets variables of the names used before BoltCCL 0.9.0, which are no longer read (there are no aliases): " + found +
                    ". Unset each one, or set the new name with the same value. An old TBCCL_TRANSPORT=tcp is not honoured any more: without BOLTCCL_TRANSPORT=tcp a host with RDMA "
                    "activated can select native RDMA.");
}

} // namespace boltccl
