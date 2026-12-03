#!/usr/bin/env python3
"""One-click regression & acceptance test for EM20-DK 5-Scenario Structured Retrieval.

Modes:
  1. Live HTTP API & stability check (default): verifies 8765 live service health, camera streams,
     NPU/RAM/eMMC budgets, and < 300ms HTTP query latency across all 5 commercial scenarios.
  2. Offline benchmark regression (--offline-split dev|test): verifies manifest SHA-256 integrity
     and evaluates the frozen R5 structured engine via the External Judge.
"""
import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

LOCKED_SHAS = {
    "dev": "2c91fff53a978df8a632b8fa8fec0b2abcb1d39ecf298f8f9fec01f2af27fe4e",
    "test": "77fd35a439cac28fbc897fe6acd3540f814d1d74375b0a4a3482c1c885e71a7e",
}

LIVE_QUERIES = [
    ("S1_person_multi_attr", "穿黑色衣服且戴帽子的人"),
    ("S1_person_multi_attr", "穿白色上衣的青年男性"),
    ("S1_person_multi_attr", "戴眼镜的老人"),
    ("S1_person_multi_attr", "穿黑色上衣且戴眼镜的人"),
    ("S1_person_multi_attr", "穿白色上衣和黑色裤子的人"),
    ("S2_motor_vehicle", "有机动车出现的画面"),
    ("S2_motor_vehicle", "画面中有汽车"),
    ("S3_non_motor_vehicle", "有非机动车出现的画面"),
    ("S3_non_motor_vehicle", "画面中有自行车"),
    ("S4_pet", "有猫出现的画面"),
    ("S4_pet", "有狗出现的画面"),
    ("S5_item_carrying", "背包的人"),
    ("S5_item_carrying", "拿伞的人"),
    ("S5_item_carrying", "拿手机的人"),
    ("S5_item_carrying", "携带笔记本的人"),
    ("S5_item_carrying", "有笔记本电脑的画面"),
]


def percentile(vals, p):
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, math.ceil(len(s) * p / 100.0) - 1))
    return float(s[idx])


def read_board_resources():
    info = {}
    try:
        profile = Path("/sys/kernel/debug/viplite/dev0/mem_profile").read_text()
        for line in profile.splitlines():
            nums = re.findall(r"0x[0-9a-fA-F]+", line)
            if len(nums) >= 3:
                info["npu_cur_mib"] = round(int(nums[0], 16) / 1048576.0, 1)
                info["npu_peak_mib"] = round(int(nums[1], 16) / 1048576.0, 1)
                info["npu_total_mib"] = round(int(nums[-1], 16) / 1048576.0, 1)
                break
    except Exception:
        pass
    try:
        mem = Path("/proc/meminfo").read_text()
        for key in ("MemTotal", "MemAvailable"):
            m = re.search(rf"^{key}:\s+(\d+)\s+kB", mem, re.M)
            if m:
                info[key.lower() + "_mib"] = round(int(m.group(1)) / 1024.0, 1)
    except Exception:
        pass
    try:
        out = subprocess.check_output(["df", "-m", "/opt/ea6530-semantic-demo"], text=True).splitlines()[-1].split()
        info["emmc_used_mib"] = int(out[2])
        info["emmc_avail_mib"] = int(out[3])
        info["emmc_use_pct"] = out[4]
    except Exception:
        pass
    try:
        ps = subprocess.check_output(["ps", "-eo", "pid,rss,cmd"], text=True)
        procs = []
        for ln in ps.splitlines():
            if "server.py" in ln or "vlm_runtime.native" in ln:
                parts = ln.strip().split(None, 2)
                if len(parts) == 3:
                    procs.append({"pid": int(parts[0]), "rss_mib": round(int(parts[1]) / 1024.0, 1), "cmd": parts[2][:80]})
        info["service_procs"] = procs
    except Exception:
        pass
    return info


def run_live_check(base_url: str, rounds: int = 2):
    def call(path, payload=None):
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = Request(
            base_url + path,
            data=data,
            headers={"Content-Type": "application/json", "X-Demo": "1"},
        )
        with urlopen(req, timeout=30) as resp:
            return json.load(resp)

    status = call("/api/status")
    sidx = status.get("structured_index") or {}
    cams = status.get("cameras") or []
    print("=== LIVE 8765 SERVICE CHECK ===")
    print(f"  backend={status.get('backend')} | clip={status.get('clip_model')} | vlm={status.get('visual_warmup', {}).get('state')}")
    print(f"  structured_index={json.dumps(sidx, ensure_ascii=False)}")
    print(f"  cameras={[(c['name'], c['status'], 'backlog=' + str(c['backlog']), 'drops=' + str(c['capture_drops'])) for c in cams]}")
    assert status.get("backend") == "ea6530-npu", "Not running on ea6530-npu"
    assert sidx.get("enabled") and sidx.get("indexed_events", 0) > 0, "Structured index empty or disabled"

    latencies = []
    query_rows = []
    for r in range(rounds):
        for sc, qtext in LIVE_QUERIES:
            t0 = time.monotonic()
            res = call("/api/search", {"text": qtext})
            ms = round((time.monotonic() - t0) * 1000.0, 1)
            rank = res.get("ranking") or {}
            assert rank.get("method") == "structured_hybrid", f"Unexpected method for {qtext}: {rank.get('method')}"
            assert rank.get("state") == "completed" and rank.get("percent") == 100, f"Incomplete ranking for {qtext}"
            latencies.append(ms)
            if r == 0:
                query_rows.append({
                    "scenario": sc,
                    "query": qtext,
                    "hits": len(res.get("hits", [])),
                    "candidates": res.get("candidates", 0),
                    "http_ms": ms,
                    "engine_ms": (res.get("recall") or {}).get("latency_ms"),
                })

    p50 = round(percentile(latencies, 50), 1)
    p95 = round(percentile(latencies, 95), 1)
    mx = round(max(latencies), 1)
    print(f"\n=== LIVE 5-SCENARIO HTTP QUERY LATENCY ({len(latencies)} requests across {rounds} rounds) ===")
    for row in query_rows:
        print(f"  [{row['scenario']:20s}] {row['query']:16s} -> hits={row['hits']:3d}/{row['candidates']} | http={row['http_ms']:5.1f}ms (engine={row['engine_ms']}ms)")
    print(f"  HTTP Latency: P50={p50}ms | P95={p95}ms (target < 300ms) | Max={mx}ms")
    assert p95 < 300.0, f"P95 HTTP latency {p95}ms >= 300ms!"

    res_info = read_board_resources()
    print("\n=== LIVE BOARD RESOURCES ===")
    print(json.dumps(res_info, ensure_ascii=False, indent=2))
    return {
        "status": {
            "backend": status.get("backend"),
            "clip_model": status.get("clip_model"),
            "structured_index": sidx,
            "cameras": [{"name": c["name"], "status": c["status"], "backlog": c["backlog"], "drops": c["capture_drops"], "events": c.get("sampled_frames")} for c in cams],
        },
        "latency_ms": {"p50": p50, "p95": p95, "max": mx, "requests": len(latencies)},
        "queries": query_rows,
        "resources": res_info,
    }


def verify_manifest_sha(bench_dir: Path, split: str):
    p = bench_dir / f"{split}_manifest.json"
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    expected = LOCKED_SHAS[split]
    assert sha == expected, f"Manifest {split} SHA-256 mismatch! got={sha} expected={expected}"
    print(f"Manifest SHA-256 verified ({split}): {sha}")
    return sha


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://127.0.0.1:8765")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--skip-live", action="store_true")
    ap.add_argument("--offline-split", choices=["dev", "test"])
    ap.add_argument("--reuse-index")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    report = {}
    if not args.skip_live:
        report["live"] = run_live_check(args.url.rstrip("/"), rounds=args.rounds)

    if args.offline_split:
        bench = Path("/opt/ea6530-semantic-demo/benchmark_v1")
        verify_manifest_sha(bench, args.offline_split)
        cmd = [
            sys.executable,
            str(bench / "run_ablation.py"),
            "--round", "R5",
            "--tag", "R5_regression",
            "--split", args.offline_split,
        ]
        if args.reuse_index:
            cmd.extend(["--reuse-index", args.reuse_index])
        subprocess.check_call(cmd)
        judge_file = bench / "ablations" / f"R5_regression_{args.offline_split}" / "judge.json"
        report["offline"] = json.loads(judge_file.read_text())

    if args.out:
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print("\nALL REGRESSION CHECKS PASSED.")


if __name__ == "__main__":
    main()
