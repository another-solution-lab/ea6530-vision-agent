"""Measure one side of the EA6530 live-capture / Qwen contention comparison."""
import argparse
import json
import math
from pathlib import Path
import shlex
import subprocess
import time
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


DEFAULT_PROMPT = "办公室里有黑色办公椅持续三秒时提醒我"
IRQ_IDS = ("65", "66", "70", "71")
BOARD_SNAPSHOT = """
import json, re
from pathlib import Path
counters = {}
for row in Path('/proc/interrupts').read_text().splitlines():
    fields = row.split()
    if fields and fields[0] in ('65:', '66:', '70:', '71:'):
        numbers = []
        for token in fields[1:]:
            if not token.isdecimal():
                break
            numbers.append(int(token))
        counters[fields[0][:-1]] = sum(numbers)
memory = Path('/sys/kernel/debug/viplite/dev0/mem_profile').read_text()
current = re.search(r'^\\s*\\|\\s*(0x[0-9a-fA-F]+)\\s*\\|', memory, re.M)
print(json.dumps({'irq': counters, 'npu_bytes': int(current.group(1), 16) if current else None}))
"""
BOARD_FRAMES = """
import json, sqlite3, sys
from pathlib import Path
db = sqlite3.connect(Path(sys.argv[1]).as_uri() + '?mode=ro', uri=True)
with db:
    frames = db.execute('SELECT off, kind, enc_ms FROM frames WHERE run=? ORDER BY off, id',
                        (sys.argv[2],)).fetchall()
print(json.dumps(frames))
"""


def api(base, endpoint, body=None):
    request = Request(base + "/api/" + endpoint,
                      data=json.dumps(body, ensure_ascii=False).encode() if body is not None else None,
                      headers={"X-HomeBase": "demo", "Content-Type": "application/json"})
    with urlopen(request, timeout=180) as response:
        return json.load(response)


def board(ssh, script, *args):
    command = shlex.join(["python3", "-", *args])
    raw = subprocess.check_output(["ssh", "-oBatchMode=yes", "-oConnectTimeout=8", "--", ssh, command],
                                  input=script, text=True, timeout=45)
    return json.loads(raw)


def timed_intent(base, prompt):
    started = time.monotonic()
    result = api(base, "intent", {"text": prompt})
    elapsed = round(1000 * (time.monotonic() - started), 2)
    keys = ("model", "mode", "executed", "cache_hit", "load_ms", "inference_ms",
            "queue_ms", "total_ms", "task", "parser", "origin_mode")
    return elapsed, {key: result[key] for key in keys if key in result}


def measure(args):
    base = args.url.rstrip("/")
    ssh = args.ssh or ("root@" + urlsplit(base).hostname)
    status = api(base, "status")
    if status["backend"] != "ea6530-npu" or not status.get("has_camera_preset"):
        raise ValueError("需要已配置板端预设摄像头的 EA6530 NPU Demo")
    if status["job"].get("status") == "running":
        raise ValueError("当前存在采集任务，请在任务结束后测试")
    limit = status.get("live_queue_limit")
    if limit is None or (limit > 0) != (args.phase == "after"):
        raise ValueError(f"当前 live_queue_limit={limit} 与 {args.phase} 不匹配，请先选定对应配置")
    if not status["language"].get("intent_cache_enabled"):
        raise ValueError("本实验需要启用意图缓存以测量相同查询的缓存命中")
    before = board(ssh, BOARD_SNAPSHOT)
    started = time.monotonic()
    job = api(base, "start", {"kind": "preset", "max_seconds": args.seconds})
    run = job["id"]

    def current_job():
        current = api(base, "status")["job"]
        if current.get("id") != run:
            raise RuntimeError("采集任务已被替换，当前对照无效")
        return current

    time.sleep(max(0.0, args.delay - (time.monotonic() - started)))
    if current_job()["status"] != "running":
        raise RuntimeError("采集在冷请求发起前已经结束")
    cold_offset = time.monotonic() - started
    cold_ms, cold = timed_intent(base, args.prompt)
    cold_end_offset = time.monotonic() - started
    current = current_job()
    deadline = started + args.seconds + 180
    while current["status"] == "running":
        if time.monotonic() > deadline:
            raise TimeoutError("等待本次限时采集封存、完成入库超时")
        time.sleep(0.6)
        current = current_job()
    wall = round(time.monotonic() - started, 2)
    if current["status"] != "done":
        raise RuntimeError("采集未正常完成，状态为 " + str(current["status"]))

    hot = [timed_intent(base, args.prompt) for _ in range(args.repeats)]
    after = board(ssh, BOARD_SNAPSHOT)
    rows = board(ssh, BOARD_FRAMES, args.db, run)
    reasons = []
    if not cold.get("executed") or cold.get("cache_hit") or cold.get("mode") != "ea6530_npu":
        reasons.append("首个请求未执行 Qwen NPU 冷推理；请用未缓存的相同对照指令重测")
    if not cold.get("load_ms", 0) > 0:
        reasons.append("首个请求未报告模型加载时间")
    if not all(result.get("cache_hit") and not result.get("executed") for _, result in hot):
        reasons.append("相同指令重复请求中存在未命中缓存的结果")
    if not rows or len(rows) != current.get("count"):
        reasons.append("SQLite 帧数与结束状态中的有效帧数不一致或为零")
    keys = ("id", "status", "started", "ended", "count", "capture_drops",
            "index_backlog", "peak_index_backlog")
    return {
        "phase": args.phase, "run": run, "live_queue_limit": limit, "camera_window_s": args.seconds,
        "instruction": args.prompt, "cold_start_offset_s": round(cold_offset, 3),
        "cold_end_offset_s": round(cold_end_offset, 3), "cold_client_ms": cold_ms, "cold": cold,
        "job": {key: current[key] for key in keys if key in current}, "wall_s": wall,
        "same_query_ms": [elapsed for elapsed, _ in hot], "cache_repeat": hot[-1][1],
        "irq_delta": {key: after["irq"][key] - before["irq"][key] for key in IRQ_IDS
                      if key in before["irq"] and key in after["irq"]},
        "npu_bytes_before": before["npu_bytes"], "npu_bytes_after": after["npu_bytes"],
        "frames": [dict(pts=at, kind=kind, encode_and_queue_ms=ms) for at, kind, ms in rows],
        "periodic": sum(kind == "periodic" for _, kind, _ in rows),
        "motion": sum(kind == "motion" for _, kind, _ in rows),
        "max_frame_gap_s": max((b[0] - a[0] for a, b in zip(rows, rows[1:])), default=None),
        "valid": not reasons, "invalid_reasons": reasons,
    }


def main():
    parser = argparse.ArgumentParser(
        description="在已选定的缓冲配置下测量一次真实摄像头与 Qwen 冷推理争用，随后测相同请求缓存。",
        epilog="before 对应 DEMO_BUFFER_LIVE=0，after 对应 DEMO_BUFFER_LIVE=1。两阶段使用同一条未缓存指令。")
    parser.add_argument("--phase", choices=("before", "after"), required=True)
    parser.add_argument("--out", type=Path, required=True, help="保存本次 JSON 结果的路径")
    parser.add_argument("--url", default="http://192.0.2.105:8765", help="板端 Demo HTTP 根地址")
    parser.add_argument("--ssh", help="只读采集 IRQ 与 SQLite 的 SSH 目标，默认 root@HTTP主机")
    parser.add_argument("--db", default="/opt/ea6530-semantic-demo/data/semantic.sqlite3",
                        help="板端 SQLite 绝对路径")
    parser.add_argument("--seconds", type=int, default=45, help="采集窗口秒数，默认 45")
    parser.add_argument("--delay", type=float, default=7, help="冷请求相对采集开始的目标秒数，默认 7")
    parser.add_argument("--repeats", type=int, default=5, help="采集结束后相同请求缓存采样次数，默认 5")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="两阶段共用的自然语言指令")
    args = parser.parse_args()
    base = urlsplit(args.url)
    if (base.scheme not in ("http", "https") or not base.hostname or base.username is not None
            or base.password is not None or base.query or base.fragment or base.path not in ("", "/")):
        parser.error("--url 需要仅含主机和可选端口的 HTTP(S) 地址")
    if "://" in args.prompt or not args.prompt.strip():
        parser.error("--prompt 需要不包含地址的自然语言指令")
    if not (1 <= args.seconds <= 300 and math.isfinite(args.delay) and 0 <= args.delay < args.seconds):
        parser.error("--seconds 应在 1 至 300 之间，--delay 应在采集窗口内")
    if args.repeats < 1 or not Path(args.db).is_absolute():
        parser.error("--repeats 至少为 1，--db 需要绝对路径")
    report = measure(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{args.phase}  有效={report['valid']}  帧={len(report['frames'])}  "
          f"丢帧={report['job'].get('capture_drops')}  最大间隔={report['max_frame_gap_s']}s  {args.out}")
    if not report["valid"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
