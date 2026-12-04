<p align="right">
  <a href="README.md">简体中文</a> · <strong>English</strong>
</p>

<p align="center">
  <img src="docs/images/lab-03-edge-vision-desk.svg" alt="Edge Vision Desk Logo" width="84" height="84" />
</p>

<p align="center">
  <code>ANOTHER SOLUTION LAB // LAB-03 · BY HECTOR</code>
</p>

<h1 align="center">Edge Vision Desk</h1>

<p align="center">
  <strong>Local edge NPU video semantic search &amp; natural-language alert workbench — find camera events with a sentence or reference image, or set rules like "alert me if someone lingers at the door for 10 seconds".</strong><br />
  <sub>100% on-device video ingest, Chinese-CLIP vector retrieval, YOLO26s detection, and InternVL rule alerts.</sub>
</p>

<p align="center">
  <a href="#how-an-event-becomes-a-search-hit-or-alert">Architecture</a> ·
  <a href="#on-device-benchmarks">Benchmarks</a> ·
  <a href="#verified-hardware-baseline">Verified baseline</a> ·
  <a href="#quick-install">Quick install</a> ·
  <a href="#source-layout">Source layout</a>
</p>

---

> **Ship real closure, not toys · Give focus back to human Spark.**
>
> All video decoding, semantic indexing, and multi-model visual inference run completely locally on edge NPU hardware — no cloud uploads and no bloated 24/7 continuous recordings. Stress-tested at **8 concurrent video streams + 4 active natural-language alert tasks**.

## How an Event Becomes a Search Hit or Alert

When someone walks past a doorway carrying a box, event detection extracts keyframes into the local index. If an alert rule such as *"notify me when someone delivers a parcel"* is active on that camera, the same frame evidence triggers a notification. Search and alerting share the same evidence store; toggling alert rules never pauses event indexing.

| Action | On-device pipeline | What you get |
| --- | --- | --- |
| Add camera | LAN discovery → credential & stream check → live verify → label | Live preview, online health, event detection toggle |
| Text search (*"person in black jacket with backpack"*) | Filters by camera/time across attributes, objects, and CLIP embeddings | Fast top-20 results (+10 on paginate) with on-demand deep search |
| Image search | Crop target subject and rank keyframes via CLIP similarity | Visually ranked hits with linked short clips |
| Natural-language alert (*"stay > 10s"*) | InternVL parses intent → programmatic rule validation → multi-frame confirmation | Live rule status and verifiable evidence clips on trigger |
| Event storage | Stores keyframes, short clips, and embeddings to chosen directory | Instant retrieval without storing full-day raw video |

## On-Device Benchmarks

Warm-model P50 latencies measured on the verified edge NPU board (`EM20-DK`, network inference / end-to-end including preprocessing):

| Model | Role | Input | Network / End-to-End |
| --- | --- | --- | --- |
| Chinese-CLIP D-Extend A16W8 Image | Event & query image encoding | `224 × 224` | `40.2 / 98.2 ms` |
| Chinese-CLIP D-Extend A16W8 Text | Search & semantic condition encoding | `52 tokens` | `16.9 / 17.6 ms` |
| YOLO26s FP16 | Person, vehicle, pet & object detection | `640 × 640` | `22.9 / 144.3 ms` |
| InternVL3.5-1B A16W8 (256 tokens) | Rule parsing, attributes & deep search | `448 × 448` | VQA `2.11 / 2.21 s` |

- **Load test**: **8 video streams + 4 natural-language alert tasks** (2 live IP cameras + 6 RTSP playbacks, ~61 min, 305/305 HTTP queries succeeded): peak normalized CPU `58%`, peak service RAM `3.38 GiB`, peak NPU driver memory `1.93 GiB`, peak media DMA `144 MiB`.

## Verified Hardware Baseline

- **Baseline (2026-12-03)**: RISC-V Edge NPU Board (`EA6530 / EM20-DK`), `Ubuntu 24.04 LTS` (`6.6.0-tps`, `riscv64`), `taco-sdk 2.0.0`, `tps-firmware-1.7.1` (Debian package `1.7.0.c`), `libviplite-9200o 2.0.0`, `FFmpeg 4.3.2-2.0.0`, `OpenCV 4.5.4-2.0.0`.
- See the [Chinese README](README.md#已验证硬件基线与部署前核对) for exact version check commands and SHA-256 firmware verification digests.

## Quick Install

Run as `root` on a verified target board with GitHub access (fetches the three quantized model bundles from [Releases](https://github.com/another-solution-lab/edge-vision-desk/releases), verifies SHA-256, and registers the systemd service):

```bash
set -e
set -o pipefail
cd /opt
mkdir ea6530-semantic-demo
cd ea6530-semantic-demo
curl -fLsS --retry 3 https://codeload.github.com/another-solution-lab/edge-vision-desk/tar.gz/refs/heads/main | tar xz --strip-components=1
bash install-board.sh
```

Open `http://<board-ip>:8765` in your browser and add cameras on the same LAN.

## Source Layout

| Area | Entry points |
| --- | --- |
| Web UI & HTTP API | [`web/`](web/), [`server.py`](server.py) |
| Video & event ingestion | [`video_pipeline.py`](video_pipeline.py), [`motion_index.py`](motion_index.py), [`event_store.py`](event_store.py) |
| Semantic search & ranking | [`structured_engine/`](structured_engine/), [`search_ranking.py`](search_ranking.py), [`deep_query.py`](deep_query.py) |
| Natural-language rule engine | [`internvl_agent.py`](internvl_agent.py), [`task_harness.py`](task_harness.py), [`live_rules.py`](live_rules.py) |

---

<p align="center">
  <sub><strong>世界不只有一种解法 · Beyond Default. Turn Sparks into Runnable Solutions.</strong></sub><br />
  <sub>An open engineering lab backed by <strong>另一种解 (Another Solution)</strong> · Code IP belongs to respective creators.</sub>
</p>
