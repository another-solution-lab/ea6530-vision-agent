#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -x .venv/bin/python ]]; then demo_python=.venv/bin/python; else demo_python=python3; fi
if [[ "$(uname -s)" == Darwin && -z "${DEMO_FFMPEG:-}" ]]; then
  demo_ffmpeg="../work/nvr-semantic-demo/benchmarks/fixtures/tools/imageio_ffmpeg/binaries/ffmpeg-macos-aarch64-v7.1"
  if [[ -x "$demo_ffmpeg" ]]; then export DEMO_FFMPEG="$PWD/$demo_ffmpeg"; else export DEMO_FFMPEG="$(command -v ffmpeg)"; fi
fi
exec "$demo_python" server.py "$@"
