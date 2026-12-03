#!/usr/bin/env bash
set -euo pipefail

# One-click regression entry script for EM20-DK 5-Scenario Structured Retrieval
# Usage:
#   bash /opt/ea6530-semantic-demo/tools/run_five_scenario_regression.sh            # live 8765 HTTP check
#   bash /opt/ea6530-semantic-demo/tools/run_five_scenario_regression.sh --dev      # + offline Dev regression (reuse cached index)
#   bash /opt/ea6530-semantic-demo/tools/run_five_scenario_regression.sh --test     # + offline Test regression (reuse cached index)
#   bash /opt/ea6530-semantic-demo/tools/run_five_scenario_regression.sh --full-test # full fresh Test re-index + eval

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BENCH_DIR="$APP_DIR/benchmark_v1"

MODE="${1:-live}"

case "$MODE" in
  live|--live)
    python3 "$SCRIPT_DIR/run_five_scenario_regression.py" \
      --url "http://127.0.0.1:8765" \
      --rounds 3
    ;;
  --dev)
    python3 "$SCRIPT_DIR/run_five_scenario_regression.py" \
      --url "http://127.0.0.1:8765" \
      --rounds 2 \
      --offline-split dev \
      --reuse-index "$BENCH_DIR/ablations/R4_dev"
    ;;
  --test)
    python3 "$SCRIPT_DIR/run_five_scenario_regression.py" \
      --url "http://127.0.0.1:8765" \
      --rounds 2 \
      --offline-split test \
      --reuse-index "$BENCH_DIR/ablations/R5_final_blind_test"
    ;;
  --full-test)
    trap "systemctl start ea6530-semantic-demo.service" EXIT
    systemctl stop ea6530-semantic-demo.service
    sleep 2
    python3 "$SCRIPT_DIR/run_five_scenario_regression.py" \
      --skip-live \
      --offline-split test
    ;;
  *)
    echo "Usage: $0 [live|--dev|--test|--full-test]" >&2
    exit 2
    ;;
esac
