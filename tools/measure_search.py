"""Measure LAN HTTP latency using the live board gallery and genuine image uploads."""

import argparse
import json
import math
from pathlib import Path
from time import monotonic_ns
from urllib.request import Request, urlopen


def main():
    options = argparse.ArgumentParser()
    options.add_argument("--url", default="http://192.0.2.105:8765")
    options.add_argument("--out", type=Path, required=True)
    args = options.parse_args()
    base = args.url.rstrip("/")
    with urlopen(base + "/api/status", timeout=10) as response:
        status = json.load(response)
    if (
        status["backend"] != "ea6530-npu"
        or status.get("sample", {}).get("status") == "running"
    ):
        raise ValueError("需要真实板端和本次静态图库")
    image = (
        Path(__file__).resolve().parents[1] / "samples/query-independent-parcel.jpg"
    ).read_bytes()
    records = {}
    for name, endpoint, body, media in (
        (
            "warm_text",
            "search",
            json.dumps({"text": "穿深色短袖的人拿着纸箱"}).encode(),
            "application/json",
        ),
        ("reuploaded_image", "upload-image", image, "application/octet-stream"),
    ):
        ms = []
        for run in range(22):
            req = Request(
                base + "/api/" + endpoint,
                data=body,
                headers={"X-Demo": "1", "Content-Type": media},
            )
            begin = monotonic_ns()
            with urlopen(req, timeout=100) as resp:
                out = json.load(resp)
            if run >= 2:
                ms.append(round((monotonic_ns() - begin) / 1e6, 3))
        ordered = sorted(ms)
        records[name] = {
            "n": len(ms),
            "warmup": 2,
            "raw_ms": ms,
            "p50_ms": ordered[math.ceil(0.5 * len(ms)) - 1],
            "p95_ms": ordered[math.ceil(0.95 * len(ms)) - 1],
            "candidate_events": out["candidates"],
            "top3": out["hits"][:3],
        }
    args.out.write_text(
        json.dumps(
            {
                "platform": "EA6530 at " + base,
                "client": "Mac LAN",
                "method": "monotonic HTTP request to decoded JSON, nearest-rank percentiles, text vectors cached, every JPEG upload re-encoded",
                "index_events": len(status["events"]),
                "series": records,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    print({k: (v["p50_ms"], v["p95_ms"]) for k, v in records.items()})


if __name__ == "__main__":
    main()
