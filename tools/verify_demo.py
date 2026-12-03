"""Check a running EA6530 event workbench via its normal public endpoints."""

import argparse
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen


def check(base, wait_seconds=1200):
    def call(path, body=None, mime="application/json"):
        req = Request(
            base + path, data=body, headers={"Content-Type": mime, "X-Demo": "1"}
        )
        with urlopen(req, timeout=60) as resp:
            return json.load(resp)

    status = call("/api/status")
    model = status["language"].get("model") or ""
    if status["backend"] != "ea6530-npu" or not (
        model.startswith("InternVL3.5-1B/") and status["language"]["models"].get(model)
    ):
        raise ValueError("板端模型未就绪")
    online = [c for c in status["cameras"] if c["status"] == "online"]
    if not online:
        raise ValueError("请先接入摄像头")
    with urlopen(base + online[0]["preview_url"], timeout=8) as stream:
        if not stream.read(2) == b"\xff\xd8":
            raise ValueError("无实时 JPEG")
    streams = call("/api/live")
    cid = online[0]["id"]
    stream = streams[cid]
    if not stream["ready"]:
        raise ValueError("实时预览尚未就绪")
    prefix = base + f"/api/camera/{cid}/live/{stream['epoch']}/"
    for resource, signature in (
        ("init.mp4", b"ftyp"),
        (str(stream["key"]) + ".m4s", b"moof"),
    ):
        with urlopen(prefix + resource, timeout=8) as src:
            if signature not in src.read(512):
                raise ValueError("实时预览分片校验失败")
    query = "拿箱子的人"
    text = call("/api/search", json.dumps({"text": query}).encode())
    if not status["events"] and not text["hits"]:
        if text["candidates"] or text["ranking"]["hits"]:
            raise ValueError("空库返回了查询候选")
        return {
            "backend": status["backend"],
            "events": 0,
            "preview": stream["mime"],
            "text_hits": 0,
        }
    first = (text["hits"] or status["events"])[0]
    detail = call("/api/event/" + str(first["id"]))
    reference = detail["evidence"][0]
    with urlopen(
        base + (reference.get("model_image") or reference["image"]), timeout=8
    ) as src:
        image = src.read()
    uploaded = call("/api/upload-image", image, "image/jpeg")
    hits = uploaded["hits"]
    video = Request(base + detail["video"], headers={"Range": "bytes=0-31"})
    with urlopen(video, timeout=8) as src:
        if src.status != 206 or b"ftyp" not in src.read():
            raise ValueError("关联 MP4 无法读取")
    rankings = {}
    for kind, response in (("text", text), ("image", uploaded)):
        original = [hit["id"] for hit in response["hits"]]
        job = response["ranking"]
        if (
            not job.get("id")
            or job["candidate_count"] != response["candidates"]
            or job["hits"] != response["hits"]
            or job["order"] != original
            or job["batch_end"] != min(20, job["candidate_count"])
        ):
            raise ValueError(f"{kind} 首批应最多20条，且可见候选须与筛选状态一致")
        deadline = time.monotonic() + wait_seconds
        while job["state"] in ("queued", "running"):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"{kind} 排序等待超时，当前进度 {job['percent']}%")
            job = call("/api/search/ranking/" + job["id"])
            if job["state"] in ("queued", "running"):
                time.sleep(0.25)
        ordered = job["order"]
        final_ids = [hit["id"] for hit in job["hits"]]
        if (
            job["state"] != "completed"
            or job["percent"] != 100
            or len(set(ordered)) != len(ordered)
            or ordered != final_ids
            or job["screened_count"] != job["batch_end"]
            or not 0 <= len(final_ids) == job["accepted_count"] <= job["screened_count"]
            or job["batch_added"] != job["accepted_count"]
            or any(not 1 <= hit["clip_rank"] <= job["batch_end"] for hit in job["hits"])
        ):
            raise ValueError(
                f"{kind} 首批筛选状态或匹配数量无效：{job.get('reason') or job['state']}"
            )
        rankings[kind] = dict(
            candidates=job["candidate_count"],
            screened=job["screened_count"],
            accepted=job["accepted_count"],
            initial_visible=original,
            final_order=ordered,
            method=job["method"],
            has_more=job["has_more"],
        )
    alerts = call("/api/alerts?limit=1")["items"]
    if any(
        "review" in a or not a.get("alert_id") or not a.get("event_id") for a in alerts
    ):
        raise ValueError("告警接口未返回原始事件告警")
    return {
        "backend": status["backend"],
        "agent_model": model,
        "rankings": rankings,
        "raw_alerts_checked": len(alerts),
        "online_cameras": [c["name"] for c in online],
        "active_tasks": [t["camera_name"] for t in status["tasks"] if t["active"]],
        "events": len(status["events"]),
        "text_query": query,
        "text_top": text["hits"][0]["camera_name"] if text["hits"] else None,
        "image_top": hits[0]["camera_name"] if hits else None,
        "image_cosine": hits[0]["score"] if hits else None,
        "clip_range_ok": True,
        "preview": stream["mime"],
        "limits": status["capacity"],
        "query_logged": bool(call("/api/logs?kind=query&limit=1")["items"]),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://127.0.0.1:8765")
    ap.add_argument("--out", type=Path)
    ap.add_argument(
        "--wait-seconds", type=int, default=1200, help="每组排序等待时限（秒）"
    )
    args = ap.parse_args()
    result = json.dumps(
        check(args.url.rstrip("/"), args.wait_seconds), ensure_ascii=False, indent=2
    )
    if args.out:
        args.out.write_text(result + "\n")
    print(result)
