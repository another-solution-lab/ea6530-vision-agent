#!/usr/bin/env bash
# Install the published model set on a previously unconfigured EM20-DK.
set -euo pipefail
cd "$(dirname "$0")"
root=/opt/ea6530-semantic-demo
[[ $PWD == "$root" && $EUID == 0 && $(uname -m) == riscv64 ]] || { echo "请在 EM20-DK 上以 root 在 $root 中运行。" >&2; exit 1; }
if [[ -e /etc/systemd/system/ea6530-semantic-demo.service || -e private/camera.json ]]; then
  echo "检测到已有安装或摄像头配置。首次安装脚本已退出。" >&2
  exit 1
fi
python3 -c 'import PIL, numpy, zipfile'
for tool in curl sha256sum ffmpeg ffprobe systemctl; do command -v "$tool" >/dev/null; done
base=https://github.com/another-solution-lab/ea6530-vision-agent/releases/download
cache=${EA_MODEL_CACHE:-/var/cache/ea6530-vision-agent}
mkdir -p "$cache" models/internvl35
model() {
  local tag=$1 file=$2 digest=$3 dest=$4 path
  path="$cache/$file.zip"
  if [[ ! -f "$path" ]]; then
    curl --fail --location --show-error --retry 3 --continue-at - "$base/$tag/$file.zip" -o "$path.part"
    mv "$path.part" "$path"
  fi
  if ! printf '%s  %s\n' "$digest" "$path" | sha256sum -c -; then
    echo "模型缓存校验失败，请移走 $path 后重新运行。" >&2; exit 1
  fi
  python3 -m zipfile -e "$path" "$dest"
}
model clip-d-extend-a16w8-v1 ea6530-clip-d-extend-a16w8 4b7c358f2a334881b084ee1e5dcc6b331cb8fd427cf75086389b0e3a39eaba32 models
model yolo26s-fp16-v1 ea6530-yolo26s-fp16 119090f6efc7e855712a7d4a478a21e16de2722aeb3fdcffa7dc2c836c1da6b5 models
model internvl35-1b-a16w8-256-v1 ea6530-internvl35-1b-a16w8-256 e1941cbd56adf9d2990bd3d7971277a5903d8f1a881ffc777e9add9f562e582e models/internvl35
chmod +x models/internvl35/current/internvl-image-rv64
bash tools/start_board.sh --check-clip "$root/models/clip-d-extend-a16w8" cnclip-d-extend-a16w8
EA_IMPORT_LEGACY_CAMERA=0 DEMO_BOARD_PORT=8765 bash tools/start_board.sh "$root/models/clip-d-extend-a16w8" "$root/models/internvl35/current" >/dev/null
python3 - <<'PY'
import json, time, urllib.request
for _ in range(120):
    try:
        with urllib.request.urlopen('http://127.0.0.1:8765/api/status', timeout=3) as response:
            s = json.load(response)
        if s.get('clip_warmup', {}).get('state') == 'ready' and s.get('visual_warmup', {}).get('state') == 'ready' and s.get('structured_index', {}).get('enabled') and not s['structured_index'].get('detector_error'):
            print('模型已就绪，请在同网段浏览器访问 http://<开发板地址>:8765')
            break
    except OSError:
        pass
    time.sleep(1)
else:
    raise SystemExit('预热超时，请查看 journalctl -u ea6530-semantic-demo 和 /api/status')
PY
