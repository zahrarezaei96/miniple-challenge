#!/usr/bin/env bash
# v1: LR pilots, then full run with 1-sqrt cooldown
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
run="${OUT_DIR:-runs/cooldown_1sqrt_3b}"

echo "$(date -Is) pilots start" | tee -a runs_pipeline.log
.venv/bin/python -u scripts/pilot_lr.py 2>&1 | tee -a runs_pipeline.log
set -a; source runs/pilot_lr/decision.env; set +a
echo "$(date -Is) main run with MUON_LR=$MUON_LR ADAMW_LR=$ADAMW_LR" | tee -a runs_pipeline.log
cp runs/pilot_lr/decision.json "runs/pilot_decision_used_by_$(basename "$run").json"

if [[ -e "$run/metrics.jsonl" ]]; then
  echo "$run already started. Resume it with:" >&2
  echo "  set -a; source runs/pilot_lr/decision.env; set +a; COOLDOWN_SHAPE=1-sqrt GPU_ID=0 OUT_DIR=$run bash scripts/train.sh --resume $run/latest.pt" >&2
  exit 1
fi
COOLDOWN_SHAPE=1-sqrt GPU_ID=0 OUT_DIR="$run" bash scripts/train.sh
echo "$(date -Is) main run finished" | tee -a runs_pipeline.log
