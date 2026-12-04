<p align="right">
  <strong>简体中文</strong> · <a href="README.en.md">English</a>
</p>

<p align="center">
  <img src="docs/images/lab-03-edge-vision-desk.svg" alt="Edge Vision Desk Logo" width="84" height="84" />
</p>

<p align="center">
  <code>ANOTHER SOLUTION LAB // LAB-03 · BY HECTOR</code>
</p>

<h1 align="center">Edge Vision Desk · 边缘端视频语义检索与告警台</h1>

<p align="center">
  <strong>用一句话或一张参考图找回摄像头记录的事件，也可以直接告诉设备「门口有人停留 10 秒时提醒我」。</strong><br />
  <sub>Local edge NPU video semantic search (text &amp; image) and natural-language alert workbench powered by CLIP + YOLO + VLM.</sub>
</p>

<p align="center">
  <a href="#一个事件怎样成为搜索结果或告警">工作流与能力</a> ·
  <a href="#模型与板端性能">实测性能</a> ·
  <a href="#已验证硬件基线与部署前核对">实测基线</a> ·
  <a href="#板端启动">快速部署</a> ·
  <a href="#源码入口">源码入口</a>
</p>

---

> **不做概念玩具 · 把人还给灵感。**
>
> 视频流处理、事件特征索引与多模型视觉推理全部在边缘 NPU 设备本地闭环完成，无需上传云端、无需保存冗余全天录像。实测并发稳定支持 **8 路视频流 + 4 路自然语言告警任务**。

## 一个事件怎样成为搜索结果或告警？

假设有人抱着纸箱经过门口。摄像头开启事件检测后，这次经过就可以进入事件库。若已给门口摄像头创建「有人送快递进来提醒我」任务，同一事件还可以触发一条提醒。搜索和告警共用画面证据，单独启停告警任务不会关闭事件入库。

```mermaid
flowchart TD
  A[摄像头 RTSP] --> B[实时预览]
  A --> C[运动检测 / 事件关键帧]
  C --> D[Chinese-CLIP 图像特征]
  C --> E[YOLO26s 目标与位置]
  D --> F[(本地事件索引)]
  E --> F
  E --> G[InternVL 按需补充属性及携物关系]
  G --> F
  H[文字描述或参考图片] --> I[范围筛选与相关度匹配]
  F --> I
  I --> J[事件图片与关联短片]
  K[自然语言任务] --> L[InternVL 解析提醒条件]
  L --> M[校验目标、区域、时长并部署规则]
  M --> N[持续观察与多帧判定]
  C --> N
  N --> O[告警与证据]
```

| 用户操作 | 设备怎样处理 | 用户看到什么 |
| --- | --- | --- |
| 添加摄像头 | 局域网发现 → 验证账号与取流 → 确认画面 → 命名 | 预览、在线状态和事件检测开关 |
| 搜「穿黑色上衣、背着包的人」 | 按摄像头和时间范围查询人物属性、目标和图文特征 | 首次快速返回最多 20 条，继续检索追加最多 10 条；按需深度搜索检查未展示候选 |
| 上传参考图片 | 可框选主体，用 CLIP 比较参考图与事件关键帧 | 按外观相似度排序，可打开关联短片 |
| 创建「有人停留 10 秒时提醒我」 | InternVL 解析指令，程序校验条件，在选定摄像头和区域累计多帧证据 | 任务列表显示运行状态，满足条件后在告警列表查看证据 |
| 查看历史 | 按事件保存关键帧、短片和索引，可在设置中选择存储目录 | 既能找回画面，也无需保存全天录像 |

常用告警包括人员进入或停留、疑似送件、车辆进入或占位、宠物进入、物品留置或取走。疑似送件依据人与包装物的关联，画面本身无法确认配送身份。

## 模型与板端性能

以下为当前边缘开发板（EM20-DK）热模型单次调用中位数（P50），网络推理和包含输入处理的整次耗时分别列出：

| 模型 | 用途 | 输入 | 网络 / 整次耗时 |
| --- | --- | --- | --- |
| Chinese-CLIP D-Extend A16W8 图像编码器 | 事件及参考图编码 | 224 × 224 | `40.2 / 98.2 ms` |
| 同版本文本编码器 | 搜索词及语义条件编码 | 52 token | `16.9 / 17.6 ms` |
| YOLO26s FP16 | 定位人、车、宠物和物品 | 640 × 640 | `22.9 / 144.3 ms` |
| InternVL3.5-1B 普通版 A16W8 | 任务解析、补属性及深度搜索 | 单图 448 × 448，256 视觉 token | 视觉问答 `2.11 / 2.21 s` |

支持 **8 路视频、4 个自然语言告警任务**。历史满载测试采用 2 台实体摄像头和 6 路 RTSP 回放，4 个疑似送件任务，InternVL 使用 Flash 64 配置。约 61 分钟内 305 次 HTTP 查询均成功；整机 CPU 峰值 `58%`（八核归一化），服务内存峰值 `3.38 GiB`（含缓存），NPU 驱动内存峰值 `1.93 GiB`。普通版 256 配置另行补测 8 路加 4 任务，服务关联媒体 DMA 采样峰值 `144 MiB`。

## 已验证硬件基线与部署前核对

**当前已验证硬件基线（2026-12-03）**：RISC-V 边缘 NPU 开发板（EA6530 / EM20-DK）。首次部署或更换系统镜像后，请在目标板上核对下表；其他 SDK、固件组合的兼容性尚未验证，升级或降级后建议先用一路摄像头完成冒烟测试，再启用多路任务。

| 核对项 | 实测值 | 板端查询命令 |
| --- | --- | --- |
| 板端 SDK | TACO 2.0.0，已安装 `taco-sdk` 2.0.0 | `tps-version`、`dpkg-query -W taco-sdk` |
| 固件镜像标识 | `tps-firmware-1.7.1` | `cat /etc/sdk_version` |
| 已安装固件 Debian 包 | `tps-firmware` **1.7.0.c** | `dpkg-query -W tps-firmware` |
| 系统 / 内核 / 架构 | Ubuntu 24.04 LTS，`6.6.0-tps` 构建 #2，`riscv64` | `cat /etc/os-release`、`uname -srvmo` |
| 引导程序 | U-Boot 2020.01，构建于 2026-08-14 11:45:23 UTC | `tps-version` |
| NPU 用户态库 | `libviplite-9200o` 2.0.0 | `dpkg-query -W libviplite-9200o` |
| 媒体组件 | FFmpeg 4.3.2-2.0.0，OpenCV 4.5.4-2.0.0 | `tps-version` |

**为什么有两个固件版本？** 同一台已验证设备的镜像标识为 **1.7.1**，包管理器记录为 **1.7.0.c**。请分别按表中命令核对；仅凭其中一个数字无法判断是否需要刷机。板端 SDK 版本也不能用作主机端模型转换工具的版本号。

同版号下如需进一步核对，可比较实际启动镜像和 InternVL 推理库的 SHA-256：

```sh
sha256sum /boot/firmware/kernel.itb /usr/local/lib/libacuityllm_rt.so
# 11e8b5016340c0f04faf0d521a30de1779921bf04d99a5bc3159d06bcc3f0376  /boot/firmware/kernel.itb
# 5e0feee8acc259eca6ea96e1bab24c889984ad1b71fc544b5f87731dc3ecb3d1  /usr/local/lib/libacuityllm_rt.so
```

**版本不同时怎样验证？** 完成下方启动检查后，接入一路摄像头，确认实时预览和新事件入库；用文字和参考图各找回一个已知事件；创建“有人进入画面时提醒我”并实际触发一次，确认告警和短片均可打开。这些检查覆盖视频链路、CLIP 检索和自然语言任务的执行。

## 板端启动

### 首次安装

在上表所列 SDK 环境中，以 root 在板端执行以下命令（需要能访问 GitHub）。代码目录必须为新目录，安装器会从 Releases 获取三个模型包、校验 SHA-256、安装开机服务并等待模型就绪。下载缓存默认保存在 `/var/cache/ea6530-vision-agent`，中断后可复用。

```bash
set -e
set -o pipefail
cd /opt
mkdir ea6530-semantic-demo
cd ea6530-semantic-demo
curl -fLsS --retry 3 https://codeload.github.com/another-solution-lab/edge-vision-desk/tar.gz/refs/heads/main | tar xz --strip-components=1
bash install-board.sh
```

浏览器打开 `http://<板端地址>:8765`。首次安装使用空事件库，请在「实时预览」添加同网段的摄像头。服务日志可通过 `journalctl -u ea6530-semantic-demo -n 50` 查看。

### 手动运行

需要配有 EA6530 NPU 和媒体运行时的 EM20-DK、Python 3、NumPy、Pillow，以及板端 FFmpeg、FFprobe。将源码放入开发板的 `/opt/ea6530-semantic-demo`，并从 [本仓库 Releases](https://github.com/another-solution-lab/edge-vision-desk/releases) 下载下列板端转换包：

| 项目内目录 | 配套文件 |
| --- | --- |
| `models/clip-d-extend-a16w8/` | 图像与文本 `.nb`、`vocab.txt`、`CNCLIP.sha256`、`assets/semantic-anchors.npz` |
| `models/detector/` | `yolo26s_dense_float16.nb` |
| `models/internvl35/current/` | 普通版 256 的 `.alm`、引擎配置、分词器及 `internvl-image-rv64` 可执行文件 |

```bash
cd /opt/ea6530-semantic-demo
export CLIP_BACKEND=ea6530-npu
export CLIP_MODEL_DIR="$PWD/models/clip-d-extend-a16w8"
export DEMO_VLM_MODEL_DIR="$PWD/models/internvl35/current"
export EA_VLM_KEEP_WARM=1
bash tools/start_board.sh --check-clip "$CLIP_MODEL_DIR" cnclip-d-extend-a16w8
bash tools/start_board.sh --check-startup
bash start.sh --host 0.0.0.0 --port 8765
```

同网段浏览器打开 `http://<开发板地址>:8765`。添加摄像头，待有人经过后，先在「文/图搜 → 最近事件」确认图片和短片，再用文字或参考图找回这一事件。历史向量和查询必须使用同版 CLIP；替换编码器后需要重建索引。

## 源码入口

| 想了解什么 | 从哪里读 |
| --- | --- |
| 页面与 HTTP API | [`web`](web/)、[`server.py`](server.py) |
| 视频与事件入库 | [`video_pipeline.py`](video_pipeline.py)、[`motion_index.py`](motion_index.py)、[`event_store.py`](event_store.py) |
| 搜索及属性补充 | [`structured_engine`](structured_engine/)、[`search_ranking.py`](search_ranking.py)、[`deep_query.py`](deep_query.py) |
| 自然语言怎样成为规则 | [`internvl_agent.py`](internvl_agent.py)、[`task_harness.py`](task_harness.py)、[`live_rules.py`](live_rules.py) |

---

<p align="center">
  <sub><strong>世界不只有一种解法 · Beyond Default. Turn Sparks into Runnable Solutions.</strong></sub><br />
  <sub>An open engineering lab backed by <strong>另一种解 (Another Solution)</strong> · Code IP belongs to respective creators.</sub>
</p>
