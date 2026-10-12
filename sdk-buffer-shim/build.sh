#!/usr/bin/env bash
set -euo pipefail
shim_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
shim_out=${1:-"$shim_root/build"}
mkdir -p "$shim_out"
cc -std=gnu11 -O2 -Wall -Wextra -Werror -fPIC -fvisibility=hidden \
  -I"$shim_root/include" -shared "$shim_root/buffer_shim.c" \
  -o "$shim_out/libdsv41_sdk_buffer.so" -Wl,-z,relro,-z,now -ldl -pthread
sha256sum "$shim_out/libdsv41_sdk_buffer.so"
readelf -Ws "$shim_out/libdsv41_sdk_buffer.so" | grep 'GLOBAL.*rocprofiler_create_buffer'
python3 "$shim_root/record_build.py" "$shim_out/libdsv41_sdk_buffer.so"
