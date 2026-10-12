#!/usr/bin/env python3
"""Compile/run CPU mock DSOs; never load ROCm, HIP, HSA, or a GPU library."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "cpu-test-output"


def run(*args, **kwargs):
    return subprocess.run(list(args), check=True, text=True, capture_output=True, **kwargs)


class CPUAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        OUT.mkdir(exist_ok=True)
        cls.sdk = OUT / "librocprofiler-sdk.so.1.1.0"
        cls.tool = OUT / "librocprofiler-sdk-tool.so.1.1.0"
        cls.shim = OUT / "test-shim.so"
        cls.main = OUT / "mock-main"
        flags = ["cc", "-std=gnu11", "-O2", "-Wall", "-Wextra", "-Werror", "-fPIC",
                 "-I" + str(ROOT / "include")]
        run(*flags, "-shared", str(ROOT / "tests/mock_sdk.c"), "-o", str(cls.sdk))
        run(*flags, "-shared", str(ROOT / "tests/mock_tool.c"), str(cls.sdk), "-o", str(cls.tool))
        run(*flags, "-shared", "-fvisibility=hidden",
            '-DDSV41_EXPECT_TOOL="' + str(cls.tool) + '"',
            '-DDSV41_EXPECT_SDK="' + str(cls.sdk) + '"',
            str(ROOT / "buffer_shim.c"), "-o", str(cls.shim), "-ldl", "-pthread")
        run(*flags, str(ROOT / "tests/mock_main.c"), "-o", str(cls.main), "-ldl")

    def case(self, mode, variant=0, preload_tool=False, deepbind=False, envextra=None, other_tool=False):
        label = f"{self._testMethodName}-{mode}-{variant}-{int(preload_tool)}-{int(deepbind)}"
        directory = OUT / label
        directory.mkdir(exist_ok=True)
        # Preserve old runs; each subprocess has a distinct PID log.
        env = os.environ.copy()
        env.update(DSV41_SDK_BUFFER_ENABLE=str(mode), DSV41_SDK_BUFFER_LOG_DIR=str(directory),
                   DSV41_SDK_BUFFER_BYTES="134217728", DSV41_SDK_BUFFER_WATERMARK="125829120")
        preload = [self.shim, self.tool, self.sdk] if preload_tool else [self.shim, self.sdk]
        env["LD_PRELOAD"] = ":".join(map(str, preload))
        for key, value in (envextra or {}).items():
            if value is None: env.pop(key, None)
            else: env[key] = value
        expected_enabled = int(mode) if not deepbind and not other_tool else 0
        tool = self.tool
        if other_tool:
            tool = OUT / "different-tool.so"
            tool.write_bytes(self.tool.read_bytes())
        proc = subprocess.run([str(self.main), str(tool), str(variant), str(expected_enabled),
                               "deepbind" if deepbind else "normal"], env=env,
                              capture_output=True, text=True)
        (directory / "last-process.json").write_text(json.dumps({"returncode": proc.returncode,
            "stdout": proc.stdout, "stderr": proc.stderr}, indent=2) + "\n")
        logs = [json.loads(line) for f in directory.glob("*.jsonl") for line in f.read_text().splitlines()]
        return proc, logs

    def test_pass_through_and_enlarge(self):
        for mode in (0, 1):
            for variant in range(5):
                with self.subTest(mode=mode, variant=variant):
                    proc, logs = self.case(mode, variant)
                    self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
                    self.assertTrue(logs)
                    before = [x for x in logs if x["event"] == "before"][-1]
                    after = [x for x in logs if x["event"] == "after"][-1]
                    self.assertEqual(before["changed"], int(mode == 1 and variant in (0, 4)))
                    self.assertEqual(before["sequence"], after["sequence"])
                    self.assertEqual(after["status"], 2 if variant == 4 else 0)
                    self.assertEqual(before["context"], 0x123456789ABCDEF0)

    def test_preloaded_tool_and_local_dlopen(self):
        for preload in (False, True):
            proc, logs = self.case(1, preload_tool=preload)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual([x for x in logs if x["event"] == "before"][-1]["changed"], 1)

    def test_recommended_16_15_mib(self):
        proc, logs = self.case(1, envextra={"DSV41_SDK_BUFFER_BYTES": "16777216",
                                           "DSV41_SDK_BUFFER_WATERMARK": "15728640"})
        self.assertEqual(proc.returncode, 0, proc.stderr)
        before = [x for x in logs if x["event"] == "before"][-1]
        self.assertEqual(before["effective_size"], 16777216)
        self.assertEqual(before["effective_watermark"], 15728640)

    def test_deepbind_is_negative_control(self):
        proc, logs = self.case(1, deepbind=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(logs, [])  # Real pinned loader does not use DEEPBIND.

    def test_invalid_size_fails(self):
        proc, _ = self.case(1, envextra={"DSV41_SDK_BUFFER_BYTES": "-1"})
        self.assertEqual(proc.returncode, 125)

    def test_on_requires_explicit_capacity(self):
        proc, _ = self.case(1, envextra={"DSV41_SDK_BUFFER_BYTES": None})
        self.assertEqual(proc.returncode, 125)

    def test_default_off(self):
        proc, logs = self.case(0, envextra={"DSV41_SDK_BUFFER_ENABLE": None})
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual([x for x in logs if x["event"] == "before"][-1]["changed"], 0)

    def test_unexpected_caller_is_unchanged(self):
        proc, logs = self.case(1, other_tool=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        before = [x for x in logs if x["event"] == "before"][-1]
        self.assertEqual(before["shape_match"], 1)
        self.assertEqual(before["origin_match"], 0)
        self.assertEqual(before["changed"], 0)

    def test_invalid_watermark_fails(self):
        proc, _ = self.case(1, envextra={"DSV41_SDK_BUFFER_WATERMARK": "134217728"})
        self.assertEqual(proc.returncode, 125)

    def test_missing_log_fails(self):
        proc, _ = self.case(1, envextra={"DSV41_SDK_BUFFER_LOG_DIR": "/definitely-absent-DSV41"})
        self.assertEqual(proc.returncode, 125)

    def test_only_target_symbol_exported(self):
        symbols = run("nm", "--defined-only", "-D", str(self.shim)).stdout.splitlines()
        self.assertEqual([x.split()[-1] for x in symbols], ["rocprofiler_create_buffer"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
