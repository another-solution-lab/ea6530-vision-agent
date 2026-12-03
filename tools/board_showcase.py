"""Capture real Board API search/event evidence in a standalone offline HTML page."""
import argparse
import base64
from datetime import datetime
import hashlib
from html import escape
from io import BytesIO
import json
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
BOARD = "ea6530-npu"
LANGUAGE = "ea6530_npu"
REVIEW_METHOD = "temporal_full_frame_and_paired_motion_roi"
STATES = {"confirmed": "成立", "pending": "待确认", "filtered": "已过滤"}
DECISION = {
    "full_positive": "整帧关键帧一致支持规则",
    "full_counter": "整帧关键帧一致支持反证",
    "roi_corrob_positive": "运动区域及其对应整帧共同补足正证",
    "roi_corrob_counter": "运动区域及其对应整帧共同补足反证",
    "needs_video": "动作或人、物关系需查看录像",
    "insufficient_time": "独立时刻数、连续性或持续时长不足",
    "conflicting_full_frames": "整帧强正证和强反证冲突",
    "insufficient": "时序或视觉证据不足",
}
ROI_VOTE = {"paired_positive": "区域与原始整帧共同支持正证",
            "paired_counter": "区域与原始整帧共同支持反证",
            "unpaired_or_weak": "同一时刻的区域与整帧未共同达到判据",
            "unavailable": "没有可用运动区域"}


class Capture:
    def __init__(self, url):
        self.url = url.rstrip("/")
        self.bytes = {}
        self.movies = {}

    def api(self, path, body=None):
        upload = isinstance(body, bytes)
        data = body if upload or body is None else json.dumps(body, ensure_ascii=False).encode()
        req = Request(self.url + "/api/" + path, data=data, headers={
            "X-HomeBase": "demo", "Content-Type": "image/jpeg" if upload else "application/json"})
        with urlopen(req, timeout=240) as resp:
            return json.load(resp)

    def media(self, path):
        if not path.startswith("/media/") or ".." in Path(path).parts:
            raise ValueError("Unexpected media location")
        if path not in self.bytes:
            with urlopen(self.url + path, timeout=90) as resp:
                self.bytes[path] = resp.read()
        return self.bytes[path]

    def movie(self, path):
        if path not in self.movies:
            data = self.media(path)
            if b"ftyp" not in data[:64]:
                raise ValueError("Expected finalized MP4")
            self.movies[path] = (str(len(self.movies)), base64.b64encode(data).decode())
        return self.movies[path][0]

    def card(self, frame, label, caption=""):
        image = thumbnail(self.media(frame["image"]))
        movie = self.movie(frame["video"])
        return (f'<figure><img alt="{escape(label, quote=True)}" src="{image}"><figcaption>'
                f'<strong>{escape(label)}</strong><span>{frame["off"]:.3f} 秒</span>'
                f'<small>{escape(caption)}</small><button type="button" data-movie="{movie}" '
                f'data-seek="{frame["seek"]:.6f}">回放此刻</button></figcaption></figure>')


def thumbnail(data, box=None):
    with Image.open(BytesIO(data)) as im:
        image = im.convert("RGB")
        if box is not None:
            width, height = image.size
            rect = tuple(round(max(0, min(1, value)) * size)
                         for value, size in zip(box, (width, height, width, height)))
            image = image.crop(rect)
        image.thumbnail((520, 320), Image.Resampling.LANCZOS)
        buf = BytesIO()
        image.save(buf, "JPEG", quality=80, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def check_language(result):
    if not result or result.get("model") != "Qwen3-0.6B":
        raise RuntimeError("Board API returned no Qwen evidence")
    if result.get("mode") == LANGUAGE and result.get("executed"):
        return
    if result.get("cache_hit") and result.get("origin_mode") == LANGUAGE:
        return
    raise RuntimeError("Qwen evidence did not originate on the board")


def events(client, status, event_ids):
    selected = []
    candidates = event_ids or [row["id"] for row in sorted(status["events"], key=lambda r: -r["hits"])]
    for eid in candidates[:24]:
        detail = client.api(f"event/{eid}")
        if not event_ids and (detail["hits"] < 2 or detail["end"] - detail["start"] < detail["seconds"]):
            continue
        review = detail.get("review")
        if not review or review.get("review_version") != 2 or review.get("method") != REVIEW_METHOD:
            detail = client.api("review", {"id": eid})
            review = detail.get("review")
        if not (review and review.get("model") == "CNCLIP FP16" and review.get("mode") == BOARD
                and review.get("review_version") == 2 and review.get("method") == REVIEW_METHOD and review.get("executed")):
            raise RuntimeError("Missing board CNCLIP review")
        if not selected or event_ids or not any(e["state"] == detail["state"] for e in selected):
            selected.append(detail)
        elif review.get("roi") and not any(e["review"].get("roi") for e in selected):
            selected.append(detail)
        if not event_ids and len(selected) >= 2 and any(e["review"].get("roi") for e in selected):
            break
    if not selected:
        raise RuntimeError("No completed multi-frame review is available")
    preferred = [i for i, item in enumerate(selected) if item["state"] == "confirmed"] or [0]
    for pos in preferred:
        detail = selected[pos]
        if not detail.get("summary"):
            detail = client.api("describe", {"id": detail["id"]})
        check_language(detail["summary"])
        selected[pos] = detail
    return selected


def event_html(client, event):
    rev = event["review"]
    by_id = {f["id"]: f for f in event["context"]}
    timing = event["temporal_evidence"]
    branch = rev["decision_rule"]
    content = [f'<article><h3>{escape(event["rule_name"])} · {STATES[event["state"]]}</h3><p class="meta">'
               f'{escape(event["name"])} · {event["start"]:.3f} 至 {event["end"]:.3f} 秒 · 命中 {event["hits"]} 帧'
               f' · 进入阈值 {rev["entry_threshold"]:.3f} · 维持阈值 {rev["hold_threshold"]:.3f}</p>'
               f'<p><b>最终判据</b>　{escape(DECISION.get(branch, branch))}（{escape(branch)}）</p>'
               f'<p>{escape(event["reason"])}</p><p class="meta">独立采样时刻 {rev["independent_times"]} 个'
               f' · 连续区间 {rev["duration_s"]:.3f} 秒，规则要求 {rev["required_duration_s"]:.3f} 秒'
               f' · 最大帧间隔 {rev["max_frame_gap_s"]:.3f} 秒，允许上限 {rev["continuity_limit_s"]:.3f} 秒</p>'
               f'<p class="meta">事件前缓存 {len(timing["before"])} 帧 · 事件后缓存 {len(timing["after"])} 帧'
               f' · 窗内周期 {timing["periodic_frames"]} 帧、运动补充 {timing["motion_frames"]} 帧</p>'
               f'<p class="meta">整帧强正证 {rev["strong_hits"]} 个时刻 · 复核关键帧 {rev["frames_reviewed"]} 张，'
               f'其中强正证 {rev["strong_keyframes"]} 张、强反证 {rev["strong_counter_keyframes"]} 张</p><div class="grid">']
    for obs in rev["frames"]:
        frame = by_id[obs["frame_id"]]
        score = f'规则余弦 {obs["cosine"]:.3f}'
        if obs.get("counter_cosine") is not None:
            score += f' · 反向描述 {obs["counter_cosine"]:.3f}'
        content.append(client.card(frame, "复核关键帧", score))
    content.append("</div>")
    if event.get("counter_prompt"):
        content.append('<p class="meta">反向描述　' + escape(event["counter_prompt"]) + "</p>")
    roi = rev.get("roi")
    if roi:
        frame = by_id[roi["frame_id"]]
        crop = thumbnail(client.media(frame["image"]), roi["box"])
        local_neg = "—" if roi["counter_cosine"] is None else f'{roi["counter_cosine"]:.3f}'
        full_neg = "—" if roi["full_counter_cosine"] is None else f'{roi["full_counter_cosine"]:.3f}'
        vote = rev["roi_vote"]
        content.append(f'<div class="input"><img alt="运动区域裁剪" src="{crop}"><div><b>运动区域复核</b>'
                       f'<p class="meta">{roi["offset"]:.3f} 秒 · 局部正 / 反余弦 {roi["cosine"]:.3f} / {local_neg}'
                       f' · 同帧正 / 反余弦 {roi["full_cosine"]:.3f} / {full_neg}</p>'
                       f'<p class="meta">{escape(ROI_VOTE.get(vote, vote))}。局部与原始整帧共同计为一个采样时刻。</p></div></div>')
    else:
        content.append('<p class="meta">本事件没有可用运动区域。</p>')
    if event.get("summary"):
        summary = event["summary"]
        title = "Qwen3-0.6B 摘要" if summary.get("source") == "qwen" else "事件摘要（使用结构化记录）"
        content.append(f'<p class="quote"><b>{title}</b>　{escape(summary["description"])}</p>')
    return "".join(content) + "</article>"


CSS = """
*{box-sizing:border-box}body{margin:0;background:#f2f5f4;color:#182d30;font:16px/1.55 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif}
main{max-width:1050px;margin:auto;padding:40px 20px 64px}header{border-bottom:2px solid #204a49;padding-bottom:20px}
h1{font-size:clamp(2rem,4vw,3.2rem);letter-spacing:-.05em;margin:0 0 8px}h2{margin:34px 0 9px}h3{margin:0;font-size:1.13rem}
p{margin:6px 0}.meta,small,figcaption span{color:#4e6163}.meta,small{font-size:.87rem}
article{margin:12px 0;padding:19px;background:white;border:1px solid #cbd7d5;border-radius:10px}
.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin:14px 0 4px}figure{border:1px solid #d4ddda;border-radius:6px;margin:0;overflow:hidden}
figure img{width:100%;display:block;aspect-ratio:16/9;object-fit:contain;background:#e4ebe9}figcaption{padding:8px 10px;font-size:.88rem}
figcaption span{float:right}small{display:block}button{border:1px solid #9bb5af;background:#f0f6f3;padding:4px 10px;margin-top:5px;color:#20584e;border-radius:4px;cursor:pointer}
.input{display:flex;gap:14px;align-items:center;margin:12px 0}.input img{width:125px;height:77px;object-fit:contain;background:#e4ebe9}.quote{padding:9px 12px;border-left:3px solid #51887e;background:#f4f7f5}
dialog{width:min(860px,95vw);padding:16px;border:0;border-radius:10px}dialog::backdrop{background:#111b1bba}video{width:100%;max-height:70vh;background:black}
@media(max-width:650px){main{padding:20px 12px}.grid{grid-template-columns:repeat(auto-fit,minmax(185px,1fr))}article{padding:12px}.input{flex-wrap:wrap}}
"""

PLAYER = """
const media=JSON.parse(document.getElementById('recordings').textContent);
const modal=document.getElementById('playback'), player=document.getElementById('player');
let current=null;
document.addEventListener('click',event=>{
 const btn=event.target.closest('button[data-movie]'); if(!btn)return;
 const raw=atob(media[btn.dataset.movie]);
 const bytes=Uint8Array.from(raw,c=>c.charCodeAt(0));
 if(current)URL.revokeObjectURL(current);
 current=URL.createObjectURL(new Blob([bytes],{type:'video/mp4'}));
 const target=Number(btn.dataset.seek);
 player.onloadedmetadata=()=>{player.currentTime=Math.min(target,player.duration);player.play().catch(()=>{});};
 player.src=current; modal.showModal();
});
document.getElementById('close').onclick=()=>modal.close();
modal.onclose=()=>{player.pause();player.removeAttribute('src');player.load();if(current)URL.revokeObjectURL(current);current=null;};
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://192.0.2.105:8765")
    ap.add_argument("--out", type=Path, default=ROOT / "validation/检索与事件样例.html")
    ap.add_argument("--image", type=Path, help="Optional local query image; default is the reference served by the board.")
    ap.add_argument("--independent-image", type=Path, default=ROOT / "samples/query-independent-parcel.jpg")
    ap.add_argument("--qwen-query", default="查找今天办公室里椅子旁的人")
    ap.add_argument("--event", action="append", type=int)
    args = ap.parse_args()
    client = Capture(args.url)
    status = client.api("status")
    if status["backend"] != BOARD or status["language"]["mode"] != LANGUAGE or not status["total"]:
        raise RuntimeError("A populated EA6530 board service is required")
    generated = datetime.now().astimezone().isoformat(timespec="seconds")
    host = escape(urlsplit(args.url).hostname or "")
    content = [f'<header><h1>板端文图检索与事件复核</h1><p>EA6530 · {host} · {escape(generated)} · {status["total"]} 张入库关键帧</p>'
               '<p class="meta">缩略图和关联录像取自板端服务。点击结果上的“回放此刻”可离线播放对应录像分段。</p></header><h2>检索结果</h2>']
    if args.image:
        picture = args.image.read_bytes()
        picture_name = args.image.name
    else:
        with urlopen(client.url + "/sample-query.jpg", timeout=30) as resp:
            picture = resp.read()
        picture_name = "板端参考图 /sample-query.jpg"
    independent = args.independent_image.read_bytes()
    images = {
        "同源参考图 · 定位室内人物": (picture, picture_name, "默认参考图取自已入库室内活动视频的 1 秒位置。"
                                 if not args.image else "自定义上传参考图。"),
        "独立参考图 · 跨视频相似检索": (independent, args.independent_image.name,
                                 "邮务柜前的人物，源自 Yokota Air Base Post Office Locker System。原视频未加入本次图库，结果仅用于展示跨视频检索。"),
    }
    queries = [
        ("门口地上放着一个纸箱", "search", {"text": "门口地上放着一个纸箱"}),
        ("办公室的椅子和水壶", "search", {"text": "办公室的椅子和水壶"}),
        (args.qwen_query, "search", {"text": args.qwen_query, "parse": True}),
    ]
    queries.extend((name, "upload-image", image[0]) for name, image in images.items())
    query_log = []
    for title, endpoint, payload in queries:
        reply = client.api(endpoint, payload)
        if not reply.get("hits"):
            raise RuntimeError("No results for " + title)
        query_log.append({"request": title, "endpoint": endpoint, "response": reply})
        content.append(f'<article><h3>{escape(title)}</h3>')
        if endpoint == "upload-image":
            uploaded, name, description = images[title]
            content.append(f'<div class="input"><img src="{thumbnail(uploaded)}" alt="实际上传参考图"><div><b>查询参考图</b>'
                           f'<p class="meta">{escape(name)} · {escape(description)}</p></div></div>')
        if isinstance(payload, dict) and payload.get("parse"):
            intent = reply.get("intent")
            check_language(intent)
            mode = "复用板端解析缓存" if intent.get("cache_hit") else "板端推理"
            content.append(f'<p class="quote"><b>Qwen3-0.6B {mode}</b>　语义「{escape(reply["query"])}」'
                           f' · 意图 {escape(str(intent.get("task")))} · 日期 {escape(str(intent.get("period") or "不限"))}</p>')
        content.append(f'<p class="meta">{reply["candidates"]} 张候选 · 本次服务端查询 {reply["ms"]:.1f} ms</p><div class="grid">')
        for rank, hit in enumerate(reply["hits"][:3], 1):
            caption = f'余弦 {hit["score"]:.3f}'
            if "rank_score" in hit:
                caption += f' · 属性精排 {hit["rank_score"]:.3f}'
            content.append(client.card(hit, f'第 {rank} 名 · {hit["name"]}', caption))
        content.append("</div></article>")
    details = events(client, status, args.event)
    content.append("<h2>多帧与局部区域复核</h2>")
    for detail in details:
        content.append(event_html(client, detail))
    if not any(d["review"].get("roi") for d in details):
        content.append('<p class="meta">所选事件未产生符合面积要求的运动区域，仅展示已执行的多帧复核。</p>')
    movies = {idx: data for idx, data in client.movies.values()}
    page = ('<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>EA6530 板端检索与事件样例</title><style>{CSS}</style></head><body><main>{"".join(content)}</main>'
            '<dialog id="playback"><video id="player" controls playsinline></video><button type="button" id="close">关闭录像</button></dialog>'
            f'<script type="application/json" id="recordings">{json.dumps(movies)}</script><script>{PLAYER}</script></body></html>')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix(".html.tmp")
    temp.write_text(page, encoding="utf-8")
    temp.replace(args.out)
    receipt = {"url": args.url, "generated": generated, "backend": status["backend"], "sources": status["runs"],
               "uploaded_references": [{"source": name, "description": note, "sha256": hashlib.sha256(data).hexdigest()}
                                       for data, name, note in images.values()],
               "queries": query_log, "events": details, "embedded_movies": [
                   {"url": path, "bytes": len(client.bytes[path]), "sha256": hashlib.sha256(client.bytes[path]).hexdigest()}
                   for path in client.movies]}
    args.out.with_name("board-showcase.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{args.out} · {len(queries)} queries, {len(details)} events, {len(movies)} embedded MP4s", flush=True)


if __name__ == "__main__":
    main()
