"""v1: short peak-LR pilots (x0.7, x1.0, x1.4) with a fixed decision rule."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE_MUON, BASE_ADAMW = 8e-4, 6e-4
FACTORS = (1.0, 0.7, 1.4)
LOWER_MARGIN, HIGHER_MARGIN = 0.010, 0.020

GPU = dict(micro_batch=20, grad_accum=4, seq_len=2048, steps=1000, mix_steps=500, stage1_steps=700,
           extra=["--attn", "flash", "--loss-backend", "liger", "--dtype", "bf16",
                  "--sampled-softmax", "pr360", "--full-softmax-at-decay",
                  "--compile", "--compile-mode", "max-autotune-no-cudagraphs",
                  "--log-interval", "10", "--eval-interval", "250", "--eval-sequences", "128",
                  "--save-interval", "0"])
CPU = dict(micro_batch=2, grad_accum=4, seq_len=64, steps=10, mix_steps=2, stage1_steps=6,
           extra=["--device", "cpu", "--dtype", "fp32", "--attn", "sdpa", "--loss-backend", "torch",
                  "--log-interval", "1", "--eval-interval", "5", "--eval-sequences", "2",
                  "--save-interval", "0"])


def make_view(data_dir: Path, view: Path, tokens_per_step: int, p: dict) -> None:
    view.mkdir(parents=True, exist_ok=True)
    meta = json.loads((data_dir / "metadata.json").read_text())
    for name in list(meta["files"]) + [meta["tokenizer"]["local_file"]]:
        link = view / name
        if not link.exists():
            link.symlink_to((data_dir / name).resolve())
    meta["stage1_tokens"] = p["stage1_steps"] * tokens_per_step
    meta["decay_tokens"] = (p["steps"] - p["stage1_steps"]) * tokens_per_step
    meta["mix_start_tokens"] = p["mix_steps"] * tokens_per_step
    meta["pilot_view_of"] = str(data_dir.resolve())
    (view / "metadata.json").write_text(json.dumps(meta, indent=2))


def final_ce(run: Path) -> float | None:
    path = run / "metrics.jsonl"
    if not path.exists():
        return None
    last = None
    for line in path.read_text().splitlines():
        event = json.loads(line)
        if event.get("event") == "validation":
            last = event
    complete = (run / "final_l3_mix.pt").exists() or any(
        json.loads(l).get("event") == "complete" for l in path.read_text().splitlines())
    return float(last["loss"]) if last and complete else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/ultrafineweb_3b")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/pilot_lr")
    parser.add_argument("--profile", choices=["gpu", "cpu-smoke"], default="gpu")
    args = parser.parse_args()
    p = GPU if args.profile == "gpu" else CPU
    tps = p["micro_batch"] * p["grad_accum"] * p["seq_len"]
    view = args.out / "data_view"
    make_view(args.data_dir, view, tps, p)
    warmup = 10_000_000 if args.profile == "gpu" else tps

    results = {}
    for factor in FACTORS:
        run = args.out / f"x{factor:.1f}"
        ce = final_ce(run)
        if ce is None:
            if run.exists():
                raise SystemExit(f"{run} exists but is incomplete; delete it and rerun this script.")
            cmd = [sys.executable, "-u", "train.py", "--data-dir", str(view), "--out-dir", str(run),
                   "--stage1-tokens", str(p["stage1_steps"] * tps),
                   "--decay-tokens", str((p["steps"] - p["stage1_steps"]) * tps),
                   "--mix-start-tokens", str(p["mix_steps"] * tps),
                   "--micro-batch", str(p["micro_batch"]), "--grad-accum", str(p["grad_accum"]),
                   "--seq-len", str(p["seq_len"]), "--warmup-tokens", str(warmup),
                   "--lr", repr(BASE_ADAMW * factor), "--muon-lr", repr(BASE_MUON * factor),
                   "--cooldown-shape", "1-sqrt", "--seed", "1337", *p["extra"]]
            print(f"\n=== pilot x{factor:.1f}: muon {BASE_MUON*factor:.2e}, adamw {BASE_ADAMW*factor:.2e} ===", flush=True)
            run.mkdir(parents=True)
            (run / "command.json").write_text(json.dumps(cmd))
            with open(run / "train.log", "w") as log:
                proc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            if proc.returncode != 0:
                raise SystemExit(f"pilot x{factor:.1f} failed (exit {proc.returncode}); see {run/'train.log'}")
            ce = final_ce(run)
        results[factor] = ce
        for checkpoint in run.glob("*.pt"):
            checkpoint.unlink()
        print(f"pilot x{factor:.1f}: final validation CE {ce:.4f}", flush=True)

    base = results[1.0]
    if results[0.7] <= base - LOWER_MARGIN:
        choice, reason = 0.7, f"x0.7 beat x1.0 by {base-results[0.7]:.4f} >= {LOWER_MARGIN}"
    elif results[1.4] <= base - HIGHER_MARGIN:
        choice, reason = 1.4, f"x1.4 beat x1.0 by {base-results[1.4]:.4f} >= {HIGHER_MARGIN}"
    else:
        choice, reason = 1.0, "no alternative cleared its pre-registered margin; keep the assignment rates"
    decision = {"pilot_final_ce": {f"x{k:.1f}": v for k, v in results.items()}, "choice": choice,
                "reason": reason, "muon_lr": BASE_MUON * choice, "adamw_lr": BASE_ADAMW * choice,
                "pilot_tokens_each": p["steps"] * tps, "margins": [LOWER_MARGIN, HIGHER_MARGIN]}
    (args.out / "decision.json").write_text(json.dumps(decision, indent=2))
    (args.out / "decision.env").write_text(f"MUON_LR={BASE_MUON*choice!r}\nADAMW_LR={BASE_ADAMW*choice!r}\n")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
