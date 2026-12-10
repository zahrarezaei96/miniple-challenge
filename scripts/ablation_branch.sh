#!/usr/bin/env bash
# v1 ablation: linear cooldown with x1.4 LRs, branched from v1 stage1_end.pt
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
src="${SRC:-runs/cooldown_1sqrt_3b/stage1_end.pt}"
[[ -f "$src" ]] || { echo "Missing $src" >&2; exit 1; }
set -a; source runs/pilot_lr/decision.env; set +a
COOLDOWN_SHAPE=linear GPU_ID=0 OUT_DIR="${OUT_DIR:-runs/ablation_linear_x1.4}" bash scripts/train.sh --resume "$src"
