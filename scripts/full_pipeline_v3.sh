#!/usr/bin/env bash
# v3: pilots, then full run if a configuration wins
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
run="${OUT_DIR:-runs/v3_3b}"
v2_done() {
  [[ -f runs/v2_3b/evaluation.json ]] && return 0
  [[ -f runs/pilot_arch/decision.json ]] && grep -q '"launch_v2": false' runs/pilot_arch/decision.json && return 0
  return 1
}
until v2_done && [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]; do
  echo "$(date -Is) waiting for candidate v2 and its evaluation to finish..."; sleep 300
done
echo "$(date -Is) v3 pilots start" | tee -a runs_pipeline.log
.venv/bin/python -u scripts/pilot_v3.py 2>&1 | tee -a runs_pipeline.log
if [[ ! -f runs/pilot_v3/decision.env ]]; then
  echo "$(date -Is) no v3 configuration cleared the pre-registered margin; v3 not launched" | tee -a runs_pipeline.log
  exit 0
fi
set -a; source runs/pilot_v3/decision.env; set +a
echo "$(date -Is) v3 run: $(tr '\n' ' ' < runs/pilot_v3/decision.env)" | tee -a runs_pipeline.log
if [[ -e "$run/metrics.jsonl" ]]; then
  echo "$run already started. Resume with:" >&2
  echo "  set -a; source runs/pilot_v3/decision.env; set +a; COOLDOWN_SHAPE=1-sqrt GPU_ID=0 OUT_DIR=$run bash scripts/train.sh --resume $run/latest.pt" >&2
  exit 1
fi
COOLDOWN_SHAPE=1-sqrt GPU_ID=0 OUT_DIR="$run" bash scripts/train.sh
RUN="$run" bash scripts/after_run.sh
echo "$(date -Is) v3 run and evaluation finished" | tee -a runs_pipeline.log
