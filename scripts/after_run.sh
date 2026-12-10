#!/usr/bin/env bash
# Evaluation after a full run: validation CE, benchmarks, plots, results bundle
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
run="${RUN:-runs/cooldown_1sqrt_3b}"
data_dir="${DATA_DIR:-data/ultrafineweb_3b}"
py="${PYTHON:-$PWD/.venv/bin/python}"
ckpt="$run/final_l3_mix.pt"
[[ "$(cat "$run/status" 2>/dev/null)" == complete ]] || { echo "Training is not complete in $run (status: $(cat "$run/status" 2>/dev/null))" >&2; exit 1; }
[[ -f "$ckpt" ]] || { echo "Missing $ckpt" >&2; exit 1; }

echo "== 1/5 frozen validation CE (batch 20, BF16, same settings as the control) =="
"$py" scripts/evaluate_loss.py --checkpoint "$ckpt" --batch-size 20 --dtype bf16 --out "$run/validation.json"
"$py" - "$run/validation.json" <<'PY'
import json, sys
TARGET = 3.0082439556717873
ce = json.load(open(sys.argv[1]))["loss"]
print(f"candidate CE {ce:.6f} | control {TARGET:.6f} | delta {ce-TARGET:+.6f} -> {'LOWER than control' if ce < TARGET else 'NOT lower than control'}")
PY

echo "== 2/5 comparison table and plots =="
"$py" scripts/compare_to_baseline.py "$run"
"$py" loss_plots.py "$run"

echo "== 3/5 zero-shot benchmarks (HellaSwag, PIQA, ARC-E, ARC-C; full sets, no --limit) =="
if ! "$py" -c "import lm_eval" 2>/dev/null; then
  "$py" -m pip install -r requirements-eval.txt
fi
"$py" scripts/evaluate.py --checkpoint "$ckpt" --data-dir "$data_dir" --out "$run/evaluation.json" 2>&1 | tee "$run/benchmarks.log"
"$py" - "$run/evaluation.json" <<'PY'
import json, sys
control = {"hellaswag": ("acc_norm,none", 32.60), "piqa": ("acc,none", 64.85),
           "arc_easy": ("acc,none", 54.63), "arc_challenge": ("acc_norm,none", 26.37)}
results = json.load(open(sys.argv[1]))["results"]
for task, (metric, base) in control.items():
    value = 100 * results[task][metric]
    print(f"{task:14s} {metric:14s} candidate {value:6.2f} | control {base:6.2f} | delta {value-base:+.2f}")
PY

echo "== 4/5 hashes, environment, code diff =="
sha256sum "$ckpt" | tee "$run/final_checkpoint.sha256"
"$py" -m pip freeze > "$run/environment.txt"
nvidia-smi > "$run/nvidia_smi.txt" || true
git rev-parse HEAD > "$run/git_revision.txt"
git diff 99aa2da -- . ':(exclude)runs' ':(exclude)data' > "$run/code_change.diff" || true

echo "== 5/5 results bundle (everything except the 1.4 GB checkpoints) =="
bundle="results_$(basename "$run").tar.gz"
tar --exclude="*.pt" --exclude="data_view" -czf "$bundle" "$run" $(ls -d runs/pilot_lr runs_pipeline.log runs/pilot_decision_used_by_* 2>/dev/null)
ls -lh "$bundle" "$ckpt"
echo "Download $bundle AND $ckpt to your computer before destroying the instance."
