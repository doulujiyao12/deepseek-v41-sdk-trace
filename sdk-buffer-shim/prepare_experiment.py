#!/usr/bin/env python3
"""CPU-only preparation inside the pinned container. Does not launch any service.

Emits an explicit env/--preload fragment for an independently reviewed SDK driver.
The existing v3 capture driver and production launcher are never edited here.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

ROOT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["off", "on"], required=True)
    p.add_argument("--phase-dir", type=Path, required=True)
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--bytes", type=int, default=16 * 1024**2)
    p.add_argument("--watermark", type=int, default=15 * 1024**2)
    args = p.parse_args()
    assert 1024**2 <= args.bytes <= 512 * 1024**2 and args.bytes % 4096 == 0
    assert 0 < args.watermark < args.bytes and args.watermark % 4096 == 0
    evidence = json.loads((ROOT / "abi/installed-abi-elf.json").read_text())
    for name, info in evidence["headers"].items():
        assert sha(Path("/opt/rocm/include") / name) == info["sha256"], name
    for name, info in evidence["elf"].items():
        assert sha(Path(name)) == info["sha256"], name
    library = args.library.resolve(strict=True)
    build = json.loads((library.parent / "build-manifest.json").read_text())
    assert build["library_sha256"] == sha(library)
    assert build["source_sha256"] == sha(ROOT / "buffer_shim.c")
    assert build["build_script_sha256"] == sha(ROOT / "build.sh")
    assert build["headers"] == {name: info["sha256"] for name, info in evidence["headers"].items()}
    exports = subprocess.check_output(["nm", "--defined-only", "-D", str(library)], text=True)
    assert [line.split()[-1] for line in exports.splitlines()] == ["rocprofiler_create_buffer"]
    phase = args.phase_dir.resolve(strict=True)
    audit = phase / "shim-audit"
    audit.mkdir(exist_ok=False)
    env = dict(DSV41_SDK_BUFFER_ENABLE=str(int(args.mode == "on")),
               DSV41_SDK_BUFFER_BYTES=str(args.bytes),
               DSV41_SDK_BUFFER_WATERMARK=str(args.watermark),
               DSV41_SDK_BUFFER_LOG_DIR=str(audit))
    # The tool creates kernel and HIP buffers. Marker tracing is callback-based.
    capacity = args.bytes if args.mode == "on" else 65536
    nominal_per_buffer = 2 * capacity * (1 + 16)
    data = dict(schema="sdk-buffer-shim-experiment-v1", created_ns=time.time_ns(),
                mode=args.mode, environment=env, rocprof_preload_args=["--preload", str(library)],
                library=str(library), library_sha256=sha(library),
                build_source_sha256=sha(ROOT / "buffer_shim.c"),
                pinned_sdk_evidence_sha256=sha(ROOT / "abi/installed-abi-elf.json"),
                expected_rank_count=8, expected_buffers_per_rank=2,
                nominal_bytes_per_successful_buffer=nominal_per_buffer,
                nominal_bytes_for_8_scheduler_ranks=nominal_per_buffer * 2 * 8,
                memory_estimate_note="payload plus 16-byte header per payload byte, doubled for LOSSLESS; excludes allocator overhead and other instrumented processes",
                meminfo=Path("/proc/meminfo").read_text(), cgroup={})
    for name in ("memory.max", "memory.current", "memory.swap.max", "memory.events"):
        path = Path("/sys/fs/cgroup") / name
        if path.exists(): data["cgroup"][name] = path.read_text()
    with (phase / "shim-config.json").open("x") as f:
        json.dump(data, f, indent=2); f.write("\n")
    print(json.dumps(data, indent=2))
    print("\n# Insert only into the new experiment driver's rocprof invocation:")
    print(shlex.join(["env", *[f"{k}={v}" for k, v in env.items()], "rocprofv3",
                      "--preload", str(library)]) + " <UNCHANGED SDK v3 arguments>")


if __name__ == "__main__":
    main()
