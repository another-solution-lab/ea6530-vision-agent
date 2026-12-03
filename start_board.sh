#!/usr/bin/env bash
set -euo pipefail
unit=ea6530-semantic-demo.service
unit_file=/etc/systemd/system/$unit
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
if [[ -r /opt/nvr-semantic-demo/data/private/camera.json && ! -e private/camera.json ]]; then
  install -d -m 700 private
  install -m 600 /opt/nvr-semantic-demo/data/private/camera.json private/camera.json
fi
if systemctl is-active --quiet "$unit"; then
  if python3 - "$port" <<'PY'
import json,sys,urllib.request
try:
    with urllib.request.urlopen('http://127.0.0.1:'+sys.argv[1]+'/api/status',timeout=5) as resp:
        status=json.load(resp)
        running=status.get('job',{}).get('status')=='running' or status.get('sample',{}).get('status')=='running'
except OSError:
    running=False
sys.exit(0 if running else 1)
PY
  then echo 'Demo 正在采集，请待本次采集结束后更新。' >&2; exit 1; fi
elif ss -H -ltn "sport = :$port" | awk 'NF {found=1} END {exit !found}'; then
  echo "端口 $port 已有其他服务监听，可用 DEMO_PORT 指定空闲端口。" >&2; exit 1
fi
cat > "$unit_file" <<UNIT
[Unit]
Description=EA6530 local semantic video demo
After=network.target
[Service]
Type=simple
WorkingDirectory=/opt/ea6530-semantic-demo
Environment=CLIP_BACKEND=ea6530-npu
Environment=EA_LANGUAGE_MODE=board
Environment=PYTHONUNBUFFERED=1
Environment=LD_LIBRARY_PATH=/usr/local/lib
UMask=0077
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
  if curl -fsS "http://127.0.0.1:$port/api/status" 2>/dev/null; then exit 0; fi
  sleep 1
done
journalctl -u "$unit" -n 20 --no-pager
exit 1
