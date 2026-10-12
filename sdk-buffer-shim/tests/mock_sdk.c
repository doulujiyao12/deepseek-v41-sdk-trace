#include <rocprofiler-sdk/buffer.h>
#include <errno.h>
#include <stdint.h>

static rocprofiler_buffer_tracing_cb_t expected_cb;
static void *expected_data;
static rocprofiler_buffer_id_t *expected_out;
static size_t expected_size, expected_watermark;
static rocprofiler_status_t expected_status;
static rocprofiler_buffer_policy_t expected_policy;
static int ok;
void mock_expect(rocprofiler_buffer_tracing_cb_t cb, void *data,
                 rocprofiler_buffer_id_t *out, size_t size, size_t watermark,
                 rocprofiler_buffer_policy_t policy, rocprofiler_status_t status)
{
    expected_cb = cb; expected_data = data; expected_out = out;
    expected_size = size; expected_watermark = watermark;
    expected_policy = policy; expected_status = status; ok = 0;
}
int mock_ok(void) { return ok; }
rocprofiler_status_t rocprofiler_create_buffer(
    rocprofiler_context_id_t ctx, size_t size, size_t watermark,
    rocprofiler_buffer_policy_t policy, rocprofiler_buffer_tracing_cb_t cb,
    void *data, rocprofiler_buffer_id_t *out)
{
    ok = ctx.handle == UINT64_C(0x123456789abcdef0) &&
         size == expected_size && watermark == expected_watermark &&
         policy == expected_policy && cb == expected_cb && data == expected_data &&
         out == expected_out && errno == EDOM;
    if (expected_status == ROCPROFILER_STATUS_SUCCESS) {
        out->handle = UINT64_C(0xfedcba9876543210);
        cb(ctx, *out, 0, 0, data, UINT64_C(0x987654321));
    }
    errno = ERANGE;
    return expected_status;
}
