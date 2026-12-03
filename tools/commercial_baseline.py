#!/usr/bin/env python3
"""Record real user-path initial and full-search timing without altering tasks/cameras."""
import argparse
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://192.0.2.105:8765")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []

    def call(path, body=None, image=False):
        payload = body if image else None if body is None else json.dumps(body).encode()
        req = Request(args.base + path, data=payload, headers={
            "X-Demo": "1", "Content-Type": "image/jpeg" if image else "application/json"})
        with urlopen(req, timeout=90) as response:
            return json.load(response)

    status = call("/api/status")
    event = status["events"][min(5, len(status["events"]) - 1)]
    with urlopen(args.base + event["image"], timeout=10) as response:
        reference = response.read()
    for name, route, payload, is_image in (
        ("structured", "/api/search", {"text": "穿黑色衣服且戴帽子的人"}, False),
        ("open_text", "/api/search", {"text": "拿箱子的人"}, False),
        ("image", "/api/upload-image", reference, True),
    ):
        start = time.monotonic()
        result = call(route, payload, image=is_image)
        ranking = result.get("ranking", {})
        row = {"name": name, "reference_event": event["id"] if is_image else None,
               "first_response_ms": round((time.monotonic() - start) * 1000, 1),
               "initial": ranking, "progress": []}
        rows.append(row)
        print(json.dumps({"name": name, "first_response_ms": row["first_response_ms"],
                          "state": ranking.get("state"), "method": ranking.get("method")}), flush=True)
        try:
            while ranking.get("id") and ranking.get("state") in ("queued", "running", "pending"):
                if time.monotonic() - start > 300:
                    row["timed_out"] = True
                    ranking = call("/api/search/ranking/" + ranking["id"] + "/cancel", {})
                    break
                time.sleep(1)
                ranking = call("/api/search/ranking/" + ranking["id"])
                row["progress"].append({k: ranking.get(k) for k in
                                        ("state", "percent", "screened_count", "accepted_count")})
                args.out.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
            row["final"] = ranking
            row["full_ms"] = round((time.monotonic() - start) * 1000, 1)
            print(json.dumps({"name": name, "full_ms": row["full_ms"],
                              "accepted": ranking.get("accepted_count"), "state": ranking.get("state")}), flush=True)
        finally:
            args.out.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
