#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
demo_target=${1:-${BOARD_SSH_TARGET:?Pass user@board as the first argument}}
demo_port=${DEMO_PORT:-8765}
[[ "$demo_port" =~ ^[0-9]{1,5}$ ]] && ((demo_port>=1 && demo_port<=65535)) || { echo "Invalid DEMO_PORT" >&2; exit 2; }
demo_ssh=(ssh -o ConnectTimeout=8)
if [[ -n "${DEMO_SSH_CONFIG:-}" ]]; then demo_ssh+=(-F "$DEMO_SSH_CONFIG"); fi
if [[ -n "${DEMO_SSH_SOCKET:-}" ]]; then demo_ssh+=(-S "$DEMO_SSH_SOCKET"); fi
demo_dir=/opt/ea6530-semantic-demo
"${demo_ssh[@]}" "$demo_target" 'test "$(uname -m)" = riscv64 && command -v python3 && command -v rsync && python3 -c "import PIL, numpy" && test -x /usr/local/bin/ffmpeg && test -x /usr/local/bin/ffprobe && test -d /dev/shm'
"${demo_ssh[@]}" "$demo_target" "mkdir -p $demo_dir && df -h $demo_dir"
printf -v demo_rsh '%q ' "${demo_ssh[@]}"
# Only this application's runtime and verification tools are transferred.
rsync -rt --partial --exclude='__pycache__' --exclude='*.pyc' --exclude='desktop-smoke.json' -e "$demo_rsh" \
  README.md deploy.sh server.py camera_setup.py snapshot_capture.py onvif_camera.py vendor_rtsp.py event_description.py start.sh clip_backend.py language_backend.py video_pipeline.py event_workbench.py camera_registry.py dialogue_task.py task_plan.py event_store.py event_storage.py event_detector.py motion_index.py event_media.py \
  engine.py deep_query.py deep_scope.py deep_evidence.py activity_log.py capacity.py live_preview.py transport_auto.py internvl_agent.py visual_jobs.py search_ranking.py search_match.py review_proposals.py review_order.py quick_parcel_order.py \
  detection_rules.py rule_state.py live_rules.py task_harness.py vector_corpus.py \
  web clip_runtime vlm_runtime language_runtime media_runtime structured_engine yolo_runtime tools "$demo_target:$demo_dir/"
# rsync intentionally preserves private device state. Remove only superseded
# application modules and their import caches from installations of the former runtime.
"${demo_ssh[@]}" "$demo_target" "cd '$demo_dir/vlm_runtime' && rm -f -- \
  attribute_store.py hands.py benchmark.py \
  validation/attributes.py validation/hand_pilot.py validation/score.py validation/supplement.py validation/text_subgraph.py \
  __pycache__/attribute_store.*.pyc __pycache__/hands.*.pyc __pycache__/benchmark.*.pyc \
  validation/__pycache__/attributes.*.pyc validation/__pycache__/hand_pilot.*.pyc validation/__pycache__/score.*.pyc \
  validation/__pycache__/supplement.*.pyc validation/__pycache__/text_subgraph.*.pyc"
# Accept either a full release or a source-only backup.
if [[ -d validation/nvr ]]; then
  "${demo_ssh[@]}" "$demo_target" "mkdir -p $demo_dir/validation/nvr"
  rsync -rt --include='*/' --include='*.md' --include='*.json' --include='qwen_tool_dispatch_probe.py' --exclude='*' -e "$demo_rsh" validation/nvr/ "$demo_target:$demo_dir/validation/nvr/"
fi
for record in validation/transport-board.json validation/mse-grid-browser.json; do
  if [[ -f "$record" ]]; then
    "${demo_ssh[@]}" "$demo_target" "mkdir -p $demo_dir/validation"
    rsync -rt -e "$demo_rsh" "$record" "$demo_target:$demo_dir/validation/"
  fi
done
# Pass paths as arguments: local or board paths may contain spaces.
board() {
  local args
  printf -v args '%q ' "$@"
  "${demo_ssh[@]}" "$demo_target" "cd $demo_dir && $args"
}
board mkdir -p models
clip_path=$(board bash tools/start_board.sh --selected-path CLIP_MODEL_DIR)
vlm_path=$(board bash tools/start_board.sh --selected-path DEMO_VLM_MODEL_DIR)
clip_selection=-
vlm_selection=-
if [[ -n ${DEMO_CLIP_LOCAL_DIR:-} ]]; then
  host_python=${DEMO_PYTHON:-python3}
  if [[ -z ${DEMO_PYTHON:-} && -x .venv/bin/python ]]; then host_python=.venv/bin/python; fi
  DEMO_PYTHON="$host_python" bash tools/start_board.sh --check-clip "$DEMO_CLIP_LOCAL_DIR" cnclip-s11-2-a16w8
  clip_path="$demo_dir/models/clip-s11-2-a16w8"
  if ! board test -e "$clip_path"; then
    stage=$(board mktemp -d "$demo_dir/models/.clip-import.XXXXXXXX")
    trap 'board rm -rf -- "$stage"' EXIT
    rsync -rt --partial --include='/CNCLIP.sha256' --include='/clip_s11_2_*_Ai16Wpcqi8.nb' --include='/vocab.txt' \
      --include='/assets/' --include='/assets/semantic-anchors.npz' --exclude='*' -e "$demo_rsh" "$DEMO_CLIP_LOCAL_DIR/" "$demo_target:$stage/"
    board bash tools/start_board.sh --check-clip "$stage" cnclip-s11-2-a16w8
    board mv -T "$stage" "$clip_path"
    trap - EXIT
  else
    board bash tools/start_board.sh --check-clip "$clip_path" cnclip-s11-2-a16w8
  fi
  clip_selection="$clip_path"
  clip_id=cnclip-s11-2-a16w8
else
  if [[ "$clip_path" == "$demo_dir/models" && -f models/cnclip_image_float16.nb ]]; then
    rsync -rt --partial -e "$demo_rsh" models/CNCLIP.sha256 models/cnclip_image_float16.nb models/cnclip_text_float16.nb models/vocab.txt "$demo_target:$demo_dir/models/"
  fi
  expect_clip=
  if [[ "$clip_path" == "$demo_dir/models/clip-s11-2-a16w8" ]]; then expect_clip=cnclip-s11-2-a16w8
  elif [[ "$clip_path" == "$demo_dir/models/clip-d-extend-a16w8" ]]; then expect_clip=cnclip-d-extend-a16w8; fi
  clip_id=$(board bash tools/start_board.sh --check-clip "$clip_path" "$expect_clip")
  echo "CN-CLIP SHA-256 OK: $clip_id"
fi
if [[ -n ${DEMO_VLM_LOCAL_DIR:-} ]]; then
  # Keep the original current-link deployment for the FP16 releases.
  new_a16w8=$(python3 - "$DEMO_VLM_LOCAL_DIR" <<'PYTAG'
import hashlib, runpy, sys
from pathlib import Path
PROFILES = runpy.run_path("vlm_runtime/contract.py")["PROFILES"]
cfg = (Path(sys.argv[1]) / "engine_strip.json").read_bytes()
print(1 if PROFILES[hashlib.sha256(cfg).hexdigest()][0] == "flash64-a16w8" else 0)
PYTAG
  )
  board mkdir -p models/internvl35
  pinned="$demo_dir/models/internvl35/flash64-a16w8"
  if [[ "$new_a16w8" == 1 ]] && board test -e "$pinned"; then
    vlm_check=$(board python3 tools/select_internvl.py --check-directory "$pinned" --expect flash64-a16w8)
    vlm_path="$pinned"
  else
    stage=$(board mktemp -d "$demo_dir/models/internvl35/import.XXXXXXXX")
    trap 'board rm -rf -- "$stage"' EXIT
    rsync -rt --partial -e "$demo_rsh" "$DEMO_VLM_LOCAL_DIR/" "$demo_target:$stage/"
    if [[ "$new_a16w8" == 1 ]]; then
      vlm_check=$(board python3 tools/select_internvl.py --check-directory "$stage" --expect flash64-a16w8)
      board mv -T "$stage" "$pinned"
      vlm_path="$pinned"
    else
      vlm_check=$(board python3 tools/select_internvl.py "$stage")
      vlm_path="$demo_dir/models/internvl35/current"
    fi
    trap - EXIT
  fi
  vlm_selection="$vlm_path"
else
  if [[ "$vlm_path" == "$demo_dir/models/internvl35/flash64-a16w8" ]]; then
    vlm_check=$(board python3 tools/select_internvl.py --check-directory "$vlm_path" --expect flash64-a16w8)
  else
    vlm_check=$(board python3 tools/select_internvl.py --check-directory "$vlm_path")
  fi
fi
echo "$vlm_check"
board chmod +x start.sh
board env DEMO_BOARD_PORT="$demo_port" DEMO_EXPECT_CLIP="$clip_id" DEMO_EXPECT_VLM="${vlm_check%% *}" \
  bash tools/start_board.sh "$clip_selection" "$vlm_selection"
