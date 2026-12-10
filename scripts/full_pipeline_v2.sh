#!/usr/bin/env bash
# v2: architecture pilots, then full run if a variant wins
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
run="${OUT_DIR:-runs/v2_3b}"

echo "$(date -Is) arch pilots start" | tee -a runs_pipeline.log
.venv/bin/python -u scripts/pilot_arch.py 2>&1 | tee -a runs_pipeline.log
if [[ ! -f runs/pilot_arch/decision.env ]]; then
  echo "$(date -Is) no architecture variant cleared the pre-registered margin; v2 not launched" | tee -a runs_pipeline.log
  exit 0
fi
set -a; source runs/pilot_arch/decision.env; set +a
echo "$(date -Is) v2 run: VALUE_RESIDUAL=$VALUE_RESIDUAL UNET_SKIPS=$UNET_SKIPS MUON_LR=$MUON_LR ADAMW_LR=$ADAMW_LR" | tee -a runs_pipeline.log
if [[ -e "$run/metrics.jsonl" ]]; then
  echo "$run already started. Resume with:" >&2
  echo "  set -a; source runs/pilot_arch/decision.env; set +a; COOLDOWN_SHAPE=1-sqrt GPU_ID=0 OUT_DIR=$run bash scripts/train.sh --resume $run/latest.pt" >&2
  exit 1
fi
COOLDOWN_SHAPE=1-sqrt GPU_ID=0 OUT_DIR="$run" bash scripts/train.sh
echo "$(date -Is) v2 run finished" | tee -a runs_pipeline.log
