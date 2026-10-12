#!/usr/bin/env python3
"""Validate actual create_buffer interception; this does NOT validate trace completeness."""
import argparse
import json
from pathlib import Path


def audit(config, rank_pids):
    assert set(rank_pids) == set(map(str, range(8))), "Need exactly ranks 0..7"
    pids = [int(v) for v in rank_pids.values()]
    assert len(set(pids)) == 8 and all(v > 0 for v in pids)
    env = config["environment"]
    enabled = int(env["DSV41_SDK_BUFFER_ENABLE"])
    directory = Path(env["DSV41_SDK_BUFFER_LOG_DIR"])
    records = {}
    for f in sorted(directory.glob("create-buffer.*.jsonl")):
        file_pid = int(f.name.split(".")[1])
        for line in f.read_text().splitlines():
            row = json.loads(line)
            assert row["pid"] == file_pid
            key = (row["pid"], row["sequence"])
            assert row["event"] in ("before", "after")
            assert row["event"] not in records.setdefault(key, {}), (key, "duplicate event")
            records[key][row["event"]] = row
    assert records, "No hook records: preload absent, bypassed, or SDK did not initialize"
    per_pid = {}
    nominal_total_bytes = 0
    for key, pair in records.items():
        assert set(pair) == {"before", "after"}, (key, "incomplete create call")
        b, a = pair["before"], pair["after"]
        assert a["status"] == 0 and a["buffer_id"] > 0, (key, "SDK failure")
        assert b["enabled"] == enabled
        expected_change = enabled and b["shape_match"] and b["origin_match"]
        assert b["changed"] == int(expected_change)
        assert b["effective_size"] == (int(env["DSV41_SDK_BUFFER_BYTES"]) if expected_change else b["size"])
        assert b["effective_watermark"] == (int(env["DSV41_SDK_BUFFER_WATERMARK"]) if expected_change else b["watermark"])
        if b["policy"] == 2:
            nominal_total_bytes += 2 * b["effective_size"] * 17
        rows = per_pid.setdefault(str(key[0]), [])
        assert a["buffer_id"] not in [x["buffer_id"] for x in rows], (key, "buffer reused")
        rows.append(dict(buffer_id=a["buffer_id"], **b))
    rank_stats = {}
    for rank, pid in rank_pids.items():
        rows = per_pid.get(str(pid), [])
        assert len(rows) == 2, (rank, pid, "Expected only kernel and HIP buffers", len(rows))
        for row in rows:
            assert row["shape_match"] == 1 and row["origin_match"] == 1, (rank, row)
            assert row["size"] == 65536 and row["watermark"] == 61440 and row["policy"] == 2
            assert row["changed"] == enabled
        rank_stats[rank] = dict(pid=int(pid), calls=len(rows), changed=sum(x["changed"] for x in rows))
    return dict(schema="sdk-buffer-shim-hook-audit-v1", hook_audit="PASS",
                trace_completeness="NOT_ASSESSED_REQUIRE_ORIGINAL_STRICT_ANALYZER",
                drop_count="NOT_OBSERVABLE_WITH_UNCHANGED_CALLBACK",
                ranks=rank_stats, all_processes=per_pid,
                nominal_memory_bytes_all_recorded_lossless_buffers=nominal_total_bytes,
                other_process_pids=sorted(int(pid) for pid in per_pid if int(pid) not in pids))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--rank-pids", type=Path, required=True,
                   help="Explicit rank 0..7 to actual scheduler PID mapping from runtime records")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = audit(json.loads(args.config.read_text()), json.loads(args.rank_pids.read_text()))
    with args.output.open("x") as f:
        json.dump(result, f, indent=2); f.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k != "all_processes"}, indent=2))


if __name__ == "__main__":
    main()
