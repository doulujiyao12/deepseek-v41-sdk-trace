#define _GNU_SOURCE
#include <rocprofiler-sdk/buffer.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/* CPU tests override these at compilation; the experimental build pins them. */
#ifndef DSV41_EXPECT_TOOL
#define DSV41_EXPECT_TOOL "/opt/rocm-7.2.4/lib/rocprofiler-sdk/librocprofiler-sdk-tool.so.1.1.0"
#endif
#ifndef DSV41_EXPECT_SDK
#define DSV41_EXPECT_SDK "/opt/rocm-7.2.4/lib/librocprofiler-sdk.so.1.1.0"
#endif

_Static_assert(sizeof(rocprofiler_context_id_t) == 8, "context ABI changed");
_Static_assert(sizeof(rocprofiler_buffer_id_t) == 8, "buffer ABI changed");
_Static_assert(sizeof(rocprofiler_buffer_policy_t) == 4, "policy ABI changed");
_Static_assert(sizeof(rocprofiler_status_t) == 4, "status ABI changed");
_Static_assert(sizeof(size_t) == 8, "only audited x86_64 ABI supported");
_Static_assert(sizeof(rocprofiler_record_header_t) == 16, "record header ABI changed");
_Static_assert(ROCPROFILER_BUFFER_POLICY_LOSSLESS == 2, "policy value changed");

typedef __typeof__(&rocprofiler_create_buffer) create_fn;
static create_fn next_create;
static pthread_once_t once = PTHREAD_ONCE_INIT;
static _Atomic uint64_t next_sequence;
static int enabled;
static size_t new_size = 16UL * 1024 * 1024;
static size_t new_watermark = 15UL * 1024 * 1024;
static char log_dir[PATH_MAX];
static char sdk_path[PATH_MAX];

static void die(const char *why)
{
    dprintf(STDERR_FILENO, "DSV41 SDK buffer shim FATAL: %s\n", why);
    _exit(125);
}

static size_t read_bytes(const char *key, size_t fallback)
{
    const char *v = getenv(key);
    if (!v) return fallback;
    if (!*v || strspn(v, "0123456789") != strlen(v)) die("invalid decimal size");
    errno = 0;
    char *end;
    unsigned long long n = strtoull(v, &end, 10);
    if (errno || *end || n > SIZE_MAX) die("size overflows");
    return (size_t)n;
}

static void object_path(void *address, char out[PATH_MAX])
{
    Dl_info info;
    out[0] = 0;
    if (dladdr(address, &info) && info.dli_fname)
        if (!realpath(info.dli_fname, out)) out[0] = 0;
}

static void initialize(void)
{
    const char *v = getenv("DSV41_SDK_BUFFER_ENABLE");
    if (v && strcmp(v, "0") && strcmp(v, "1")) die("ENABLE must be 0 or 1");
    enabled = v && !strcmp(v, "1"); /* Default off; no implicit opt-in. */
    if (enabled && (!getenv("DSV41_SDK_BUFFER_BYTES") ||
                    !getenv("DSV41_SDK_BUFFER_WATERMARK")))
        die("ON requires explicit capacity and watermark after memory audit");
    new_size = read_bytes("DSV41_SDK_BUFFER_BYTES", new_size);
    new_watermark = read_bytes("DSV41_SDK_BUFFER_WATERMARK", new_watermark);
    if (sysconf(_SC_PAGESIZE) != 4096) die("unaudited page size");
    if (new_size < 1024UL * 1024 || new_size > 512UL * 1024 * 1024 ||
        new_size % 4096 || !new_watermark || new_watermark >= new_size ||
        new_watermark % 4096) die("invalid buffer/watermark bounds");
    v = getenv("DSV41_SDK_BUFFER_LOG_DIR");
    if (!v || v[0] != '/' || !realpath(v, log_dir)) die("existing absolute LOG_DIR required");
    struct stat st;
    if (stat(log_dir, &st) || !S_ISDIR(st.st_mode)) die("LOG_DIR is not a directory");
    dlerror();
    void *sym = dlsym(RTLD_NEXT, "rocprofiler_create_buffer");
    if (dlerror() || !sym) die("RTLD_NEXT symbol absent");
    _Static_assert(sizeof(sym) == sizeof(next_create), "function pointer ABI changed");
    memcpy(&next_create, &sym, sizeof(sym));
    object_path(sym, sdk_path);
    if (strcmp(sdk_path, DSV41_EXPECT_SDK)) die("RTLD_NEXT resolved to an unexpected SDK");
}

static void json_string(const char *s, char *out, size_t capacity)
{
    size_t j = 0;
    for (size_t i = 0; s[i]; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (j + 7 >= capacity) die("JSON string too long");
        if (c == '"' || c == '\\') { out[j++] = '\\'; out[j++] = (char)c; }
        else if (c < 32) { snprintf(out + j, 7, "\\u%04x", c); j += 6; }
        else out[j++] = (char)c;
    }
    out[j] = 0;
}

static void emit(const char *line, size_t length)
{
    char path[PATH_MAX];
    int n = snprintf(path, sizeof(path), "%s/create-buffer.%ld.jsonl", log_dir, (long)getpid());
    if (n < 0 || (size_t)n >= sizeof(path)) die("log path too long");
    int fd = open(path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) die("cannot open audit log");
    /* One append per row; fail rather than silently accepting a partial audit. */
    ssize_t wrote;
    do { wrote = write(fd, line, length); } while (wrote < 0 && errno == EINTR);
    int saved = errno;
    close(fd);
    errno = saved;
    if (wrote < 0 || (size_t)wrote != length) die("incomplete audit write");
}

__attribute__((visibility("default"), noinline))
rocprofiler_status_t rocprofiler_create_buffer(
    rocprofiler_context_id_t context, size_t size, size_t watermark,
    rocprofiler_buffer_policy_t policy, rocprofiler_buffer_tracing_cb_t callback,
    void *callback_data, rocprofiler_buffer_id_t *buffer_id)
{
    const int saved_errno = errno;
    if (pthread_once(&once, initialize)) die("pthread_once failed");
    char caller_path[PATH_MAX], callback_path[PATH_MAX];
    object_path(__builtin_extract_return_addr(__builtin_return_address(0)), caller_path);
    object_path((void *)(uintptr_t)callback, callback_path);
    int shape_match = size == 65536 && watermark == 61440 &&
                      policy == ROCPROFILER_BUFFER_POLICY_LOSSLESS;
    int origin_match = !strcmp(caller_path, DSV41_EXPECT_TOOL) &&
                       !strcmp(callback_path, DSV41_EXPECT_TOOL);
    int changed = enabled && shape_match && origin_match;
    size_t effective_size = changed ? new_size : size;
    size_t effective_watermark = changed ? new_watermark : watermark;
    uint64_t seq = atomic_fetch_add(&next_sequence, 1) + 1;
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    char caller_json[PATH_MAX * 6], callback_json[PATH_MAX * 6], sdk_json[PATH_MAX * 6];
    json_string(caller_path, caller_json, sizeof(caller_json));
    json_string(callback_path, callback_json, sizeof(callback_json));
    json_string(sdk_path, sdk_json, sizeof(sdk_json));
    char line[PATH_MAX * 20];
    int n = snprintf(line, sizeof(line),
        "{\"event\":\"before\",\"pid\":%ld,\"ppid\":%ld,\"sequence\":%" PRIu64
        ",\"monotonic_ns\":%" PRIu64 ",\"enabled\":%d,\"changed\":%d,"
        "\"shape_match\":%d,\"origin_match\":%d,\"context\":%" PRIu64
        ",\"size\":%zu,\"watermark\":%zu,\"effective_size\":%zu,"
        "\"effective_watermark\":%zu,\"policy\":%d,\"callback\":\"%p\","
        "\"callback_data\":\"%p\",\"buffer_id_pointer\":\"%p\","
        "\"caller_object\":\"%s\",\"callback_object\":\"%s\",\"sdk_object\":\"%s\"}\n",
        (long)getpid(), (long)getppid(), seq,
        (uint64_t)now.tv_sec * UINT64_C(1000000000) + (uint64_t)now.tv_nsec,
        enabled, changed, shape_match, origin_match, context.handle, size, watermark,
        effective_size, effective_watermark, (int)policy, (void *)(uintptr_t)callback,
        callback_data, (void *)buffer_id, caller_json, callback_json, sdk_json);
    if (n < 0 || (size_t)n >= sizeof(line)) die("audit row overflow");
    emit(line, (size_t)n);
    /* No callback wrapper, no thread reassignment, no sync/flush interception. */
    errno = saved_errno;
    rocprofiler_status_t status = next_create(context, effective_size, effective_watermark,
                                             policy, callback, callback_data, buffer_id);
    int sdk_errno = errno;
    n = snprintf(line, sizeof(line),
        "{\"event\":\"after\",\"pid\":%ld,\"sequence\":%" PRIu64
        ",\"status\":%d,\"buffer_id\":%" PRIu64 "}\n",
        (long)getpid(), seq, (int)status,
        status == ROCPROFILER_STATUS_SUCCESS ? buffer_id->handle : UINT64_C(0));
    if (n < 0 || (size_t)n >= sizeof(line)) die("audit row overflow");
    emit(line, (size_t)n);
    errno = sdk_errno;
    return status;
}
