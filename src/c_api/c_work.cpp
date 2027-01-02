// BoltCCL C ABI v2: Work queries. The API return value is the status of the QUERY; the operation's own terminal result is an out-parameter. See docs/reference/c-abi.md.

#include "c_internal.hpp"

#include <chrono>
#include <limits>

using namespace boltccl;
using namespace boltccl::capi;

namespace
{
boltcclResult_t terminal_result(const Work &work) noexcept { return work.has_error() ? to_c(work.error_code()) : BOLTCCL_SUCCESS; }
} // namespace

extern "C"
{

boltcclResult_t BOLTCCL_CALL boltcclWorkTest(boltcclWork_t work, int32_t *done, boltcclResult_t *operation_result)
{
    return guard([&]() -> boltcclResult_t {
        if (work == nullptr || done == nullptr || operation_result == nullptr) return BOLTCCL_INVALID_ARGUMENT;
        *done = 0;
        *operation_result = BOLTCCL_SUCCESS;
        if (work->work.is_completed())
        {
            *done = 1;
            *operation_result = terminal_result(work->work);
        }
        return BOLTCCL_SUCCESS;
    });
}

boltcclResult_t BOLTCCL_CALL boltcclWorkWait(boltcclWork_t work, boltcclResult_t *operation_result)
{
    return guard([&]() -> boltcclResult_t {
        if (work == nullptr || operation_result == nullptr) return BOLTCCL_INVALID_ARGUMENT;
        *operation_result = BOLTCCL_SUCCESS;
        work->work.wait();
        *operation_result = terminal_result(work->work);
        return BOLTCCL_SUCCESS;
    });
}

boltcclResult_t BOLTCCL_CALL boltcclWorkWaitFor(boltcclWork_t work, uint64_t timeout_ms, int32_t *done, boltcclResult_t *operation_result)
{
    return guard([&]() -> boltcclResult_t {
        if (work == nullptr || done == nullptr || operation_result == nullptr) return BOLTCCL_INVALID_ARGUMENT;
        *done = 0;
        *operation_result = BOLTCCL_SUCCESS;
        // clamp: a duration this long can overflow the clock arithmetic inside the wait
        constexpr std::uint64_t kMaxMs = 365ull * 24 * 3600 * 1000;
        const auto timeout = std::chrono::milliseconds(static_cast<std::int64_t>(timeout_ms < kMaxMs ? timeout_ms : kMaxMs));
        if (work->work.wait_for(timeout))
        {
            *done = 1;
            *operation_result = terminal_result(work->work);
        }
        return BOLTCCL_SUCCESS; // an expired caller timeout is not an error and does not touch the Work
    });
}

boltcclResult_t BOLTCCL_CALL boltcclWorkGetErrorString(boltcclWork_t work, char *buf, size_t capacity, size_t *required)
{
    return guard([&]() -> boltcclResult_t {
        if (work == nullptr) return BOLTCCL_INVALID_ARGUMENT;
        return copy_text(work->work.error(), buf, capacity, required);
    });
}

boltcclResult_t BOLTCCL_CALL boltcclWorkDestroy(boltcclWork_t work)
{
    return guard([&]() -> boltcclResult_t {
        delete work; // drops only the caller's handle; the operation continues against the shared state
        return BOLTCCL_SUCCESS;
    });
}

} // extern "C"
