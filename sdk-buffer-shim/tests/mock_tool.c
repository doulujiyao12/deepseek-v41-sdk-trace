#include <rocprofiler-sdk/buffer.h>
#include <errno.h>
#include <stdint.h>
#include <stdlib.h>

extern void mock_expect(rocprofiler_buffer_tracing_cb_t, void *, rocprofiler_buffer_id_t *,
                        size_t, size_t, rocprofiler_buffer_policy_t, rocprofiler_status_t);
extern int mock_ok(void);
static void callback(rocprofiler_context_id_t ctx, rocprofiler_buffer_id_t buf,
                     rocprofiler_record_header_t **headers, size_t count, void *data,
                     uint64_t drop)
{
    *(int *)data = ctx.handle == UINT64_C(0x123456789abcdef0) &&
                   buf.handle == UINT64_C(0xfedcba9876543210) && !headers && !count &&
                   drop == UINT64_C(0x987654321);
}
int run_case(int variant, int enabled)
{
    size_t size = variant == 1 ? 131072 : 65536;
    size_t watermark = variant == 2 ? 32768 : 61440;
    rocprofiler_buffer_policy_t policy = variant == 3 ? ROCPROFILER_BUFFER_POLICY_DISCARD :
                                                      ROCPROFILER_BUFFER_POLICY_LOSSLESS;
    rocprofiler_status_t expect_status = variant == 4 ? ROCPROFILER_STATUS_ERROR_CONTEXT_NOT_FOUND :
                                                       ROCPROFILER_STATUS_SUCCESS;
    const char *expected_size_text = getenv("DSV41_SDK_BUFFER_BYTES");
    const char *expected_watermark_text = getenv("DSV41_SDK_BUFFER_WATERMARK");
    size_t effective_size = enabled && (variant == 0 || variant == 4) ?
        strtoull(expected_size_text ? expected_size_text : "0", NULL, 10) : size;
    size_t effective_watermark = enabled && (variant == 0 || variant == 4) ?
        strtoull(expected_watermark_text ? expected_watermark_text : "0", NULL, 10) : watermark;
    int called = 0;
    rocprofiler_buffer_id_t out = {0};
    mock_expect(callback, &called, &out, effective_size, effective_watermark, policy, expect_status);
    errno = EDOM;
    volatile rocprofiler_status_t status = rocprofiler_create_buffer(
        (rocprofiler_context_id_t){UINT64_C(0x123456789abcdef0)},
        size, watermark, policy, callback, &called, &out);
    return status == expect_status && errno == ERANGE && mock_ok() &&
           (expect_status != ROCPROFILER_STATUS_SUCCESS || called == 1);
}
