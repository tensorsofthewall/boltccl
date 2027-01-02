#include "native_verbs.hpp"

#ifdef BOLTCCL_HAVE_NATIVE_VERBS
#include "verbs_adapter.hpp"
#endif

namespace boltccl::detail::verbs
{

std::shared_ptr<NativeFactory> default_native_factory()
{
#ifdef BOLTCCL_HAVE_NATIVE_VERBS
    return make_verbs_factory(system_verbs_calls());
#else
    return nullptr;
#endif
}

} // namespace boltccl::detail::verbs
