#!/usr/bin/env python3
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("audit", ROOT / "audit_logs.py")
audit_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit_module)


class AuditValidation(unittest.TestCase):
    def build(self, directory, enabled):
        config = {"environment": {"DSV41_SDK_BUFFER_ENABLE": str(enabled),
                    "DSV41_SDK_BUFFER_LOG_DIR": str(directory),
                    "DSV41_SDK_BUFFER_BYTES": str(16 * 1024**2),
                    "DSV41_SDK_BUFFER_WATERMARK": str(15 * 1024**2)}}
        ranks = {str(rank): 900 + rank for rank in range(8)}
        for pid in ranks.values():
            lines = []
            for seq in (1, 2):
                lines.append(dict(event="before", pid=pid, sequence=seq, enabled=enabled,
                    changed=enabled, shape_match=1, origin_match=1, size=65536, watermark=61440,
                    effective_size=16 * 1024**2 if enabled else 65536,
                    effective_watermark=15 * 1024**2 if enabled else 61440, policy=2))
                lines.append(dict(event="after", pid=pid, sequence=seq, status=0, buffer_id=seq))
            (directory / f"create-buffer.{pid}.jsonl").write_text("\n".join(map(json.dumps, lines)) + "\n")
        return config, ranks

    def test_off_on_memory_and_ranks(self):
        for enabled in (0, 1):
            with tempfile.TemporaryDirectory() as td:
                config, ranks = self.build(Path(td), enabled)
                result = audit_module.audit(config, ranks)
                self.assertEqual(result["hook_audit"], "PASS")
                self.assertEqual(result["nominal_memory_bytes_all_recorded_lossless_buffers"],
                                 (16 * 1024**2 if enabled else 65536) * 34 * 16)
                self.assertEqual(result["trace_completeness"], "NOT_ASSESSED_REQUIRE_ORIGINAL_STRICT_ANALYZER")

    def test_missing_pid_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            config, ranks = self.build(Path(td), 1)
            (Path(td) / "create-buffer.907.jsonl").unlink()
            with self.assertRaises(AssertionError): audit_module.audit(config, ranks)

    def test_unpaired_record_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            config, ranks = self.build(Path(td), 1)
            path = Path(td) / "create-buffer.900.jsonl"
            path.write_text("\n".join(path.read_text().splitlines()[:-1]) + "\n")
            with self.assertRaises(AssertionError): audit_module.audit(config, ranks)

    def test_false_enabled_capture_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            config, ranks = self.build(Path(td), 0)
            config["environment"]["DSV41_SDK_BUFFER_ENABLE"] = "1"
            with self.assertRaises(AssertionError): audit_module.audit(config, ranks)


if __name__ == "__main__":
    unittest.main(verbosity=2)
