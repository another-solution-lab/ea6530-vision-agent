#!/usr/bin/env bash
set -euo pipefail
unit=ea6530-semantic-demo.service
unit_file=/etc/systemd/system/$unit
# Deployment checks read the same files as the Python runtime, without allocating NPU contexts.
if [[ ${1:-} == --check-clip ]]; then
  python_bin=${DEMO_PYTHON:-python3}
  "$python_bin" - "$2" "${3:-}" <<'PYCLIP'
import sys
from pathlib import Path
from clip_runtime.profiles import identify
p = Path(sys.argv[1])
model = identify(p)
if sys.argv[2] and model.model_id != sys.argv[2]:
    sys.exit(f"CN-CLIP 变体不符：{model.model_id}")
if model.is_a16w8:
    from clip_runtime.semantic_assets import _unpack, FILENAME
    _unpack(model.assets_dir(p) / FILENAME, model)
print(model.model_id)
PYCLIP
  exit 0
fi
if [[ ${1:-} == --check-startup ]]; then
  python3 - <<'PYSTART'
import os
from pathlib import Path
from clip_runtime.profiles import identify
from vlm_runtime.contract import check_profile
clip = identify(Path(os.environ.get("CLIP_MODEL_DIR", "models")), verify_files=False)
vlm, _ = check_profile(Path(os.environ.get("DEMO_VLM_MODEL_DIR", "models/internvl35/current")))
print(f"模型启动配置：{clip.model_id} / InternVL3.5-1B/{vlm}")
PYSTART
  exit 0
fi
if [[ ${1:-} == --selected-path ]]; then
  # Read only the requested key; credentials and unrelated unit settings stay private.
  python3 - "$unit" "$2" <<'PYPATH'
import shlex, subprocess, sys
from pathlib import Path
unit, key = sys.argv[1:]
default = {"CLIP_MODEL_DIR": "models", "DEMO_VLM_MODEL_DIR": "models/internvl35/current"}[key]
raw = subprocess.run(["systemctl", "show", unit, "-p", "Environment", "--value"],
                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True).stdout
assignments = shlex.split(raw)
private = Path("private/internvl-runtime.env")
if private.is_file():
    for line in private.read_text().splitlines():
        if line.strip().startswith(key + "="):
            assignments.extend(shlex.split(line, comments=True))
value = next((v.partition("=")[2] for v in reversed(assignments) if v.startswith(key + "=")), default)
print(Path(value).absolute())
PYPATH
  exit 0
fi
if [[ ${1:-} == --enable-only ]]; then
  # Older installations lacked [Install]. Preserve their active port and settings.
  [[ -s "$unit_file" ]] || { echo "尚未安装 $unit" >&2; exit 1; }
  if ! grep -Eq '^WantedBy=.*multi-user\.target([[:space:]]|$)' "$unit_file"; then
    printf '\n[Install]\nWantedBy=multi-user.target\n' >> "$unit_file"
  fi
  systemctl daemon-reload
  systemctl enable "$unit"
  exit 0
fi
port="$DEMO_BOARD_PORT"
if [[ ${EA_IMPORT_LEGACY_CAMERA:-1} == 1 && -r /opt/nvr-semantic-demo/data/private/camera.json && ! -e private/camera.json ]]; then
  install -d -m 700 private
  install -m 600 /opt/nvr-semantic-demo/data/private/camera.json private/camera.json
fi
if ! systemctl is-active --quiet "$unit" && ss -H -ltn "sport = :$port" | awk 'NF {found=1} END {exit !found}'; then
  echo "端口 $port 已有其他服务监听，可用 DEMO_PORT 指定空闲端口。" >&2; exit 1
fi
# Append only explicitly requested changes, leaving any other deployment overrides intact.
dropin="$unit_file.d/35-model-profiles.conf"
selection=()
for key in CLIP_MODEL_DIR DEMO_VLM_MODEL_DIR; do
  if [[ "$key" == CLIP_MODEL_DIR ]]; then wanted=${1:--}; else wanted=${2:--}; fi
  [[ "$wanted" == - ]] && continue
  case "$key:$wanted" in
    CLIP_MODEL_DIR:/opt/ea6530-semantic-demo/models|CLIP_MODEL_DIR:/opt/ea6530-semantic-demo/models/clip-s11-2-a16w8|CLIP_MODEL_DIR:/opt/ea6530-semantic-demo/models/clip-d-extend-a16w8|DEMO_VLM_MODEL_DIR:/opt/ea6530-semantic-demo/models/internvl35/flash64-a16w8|DEMO_VLM_MODEL_DIR:/opt/ea6530-semantic-demo/models/internvl35/current) ;;
    *) echo "无效的模型安装路径：$key" >&2; exit 1 ;;
  esac
  current=$(bash "$0" --selected-path "$key")
  [[ "$wanted" == "$current" ]] && continue
  if [[ -f private/internvl-runtime.env ]] && grep -Eq "^[[:space:]]*$key=" private/internvl-runtime.env; then
    echo "private/internvl-runtime.env 的 $key 会覆盖新的选择，请先核对。" >&2; exit 1
  fi
  selection+=("Environment=\"$key=$wanted\"")
done
if ((${#selection[@]})); then
  mkdir -p "$unit_file.d"
  temp=$(mktemp "$unit_file.d/.model-profiles.XXXXXXXX")
  trap 'rm -f -- "$temp"' EXIT
  if [[ -f "$dropin" ]]; then cat "$dropin" > "$temp"; fi
  printf '\n[Service]\n' >> "$temp"
  printf '%s\n' "${selection[@]}" >> "$temp"
  chmod 0644 "$temp"
  mv -f "$temp" "$dropin"
  trap - EXIT
fi
cat > "$unit_file" <<UNIT
[Unit]
Description=EA6530 local semantic video demo
After=network.target
[Service]
CPUAffinity=2 3 4 5 6 7
Type=simple
WorkingDirectory=/opt/ea6530-semantic-demo
Environment=CLIP_BACKEND=ea6530-npu
Environment=PYTHONUNBUFFERED=1
Environment=MALLOC_ARENA_MAX=8
Environment=LD_LIBRARY_PATH=/usr/local/lib
Environment=DEMO_VLM_TIMEOUT_SECONDS=240
Environment=DEMO_VLM_TEXT_MODE=neutral_tile
Environment=EA_VLM_SCHEDULER=coexist
Environment=EA_VLM_KEEP_WARM=1
Environment=EA_VLM_NPU_RESERVE_MIB=256
Environment=EA_VLM_COLD_NPU_MIB=2500
Environment=EA_VLM_MIN_AVAILABLE_MIB=768
EnvironmentFile=-/opt/ea6530-semantic-demo/private/internvl-runtime.env
UMask=0077
ExecStartPre=/bin/bash /opt/ea6530-semantic-demo/tools/start_board.sh --check-startup
ExecStart=/usr/bin/python3 /opt/ea6530-semantic-demo/server.py --host 0.0.0.0 --port $port
Restart=on-failure
RestartSec=5
[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload
systemctl enable "$unit"
systemctl restart "$unit"
for attempt in $(seq 1 40); do
  if status=$(curl -fsS "http://127.0.0.1:$port/api/status" 2>/dev/null); then
    if [[ -n ${DEMO_EXPECT_CLIP:-} && -n ${DEMO_EXPECT_VLM:-} ]]; then
      printf '%s' "$status" | python3 -c 'import json,sys
s=json.load(sys.stdin)
actual=(s.get("clip_model"), s.get("language", {}).get("model"))
if actual != tuple(sys.argv[1:]):
    sys.exit(f"启动后的模型与部署校验结果不一致：{actual}")' "$DEMO_EXPECT_CLIP" "$DEMO_EXPECT_VLM"
    fi
    printf '%s\n' "$status"
    exit 0
  fi
  sleep 1
done
journalctl -u "$unit" -n 20 --no-pager
exit 1
