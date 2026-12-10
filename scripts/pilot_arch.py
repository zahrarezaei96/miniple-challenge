"""v2: short pilots for value residual and U-Net skips with a fixed decision rule."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pilot_lr import BASE_ADAMW, BASE_MUON, CPU, GPU, ROOT, final_ce, make_view  # noqa: E402

LR_SCALE = 1.4
MARGIN = 0.010
VARIANTS = {"vr": ["--value-residual"], "unet": ["--unet-skips"], "both": ["--value-residual", "--unet-skips"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/ultrafineweb_3b")
    parser.add_argument("--reference", type=Path, default=ROOT / "runs/pilot_lr/x1.4")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/pilot_arch")
    parser.add_argument("--profile", choices=["gpu", "cpu-smoke"], default="gpu")
    args = parser.parse_args()
    p = GPU if args.profile == "gpu" else CPU
    tps = p["micro_batch"] * p["grad_accum"] * p["seq_len"]
    reference = final_ce(args.reference)
    if reference is None:
        raise SystemExit(f"Reference pilot {args.reference} is missing or incomplete.")
    view = args.out / "data_view"
    make_view(args.data_dir, view, tps, p)
    warmup = 10_000_000 if args.profile == "gpu" else tps

    results = {}
    for name, flags in VARIANTS.items():
        run = args.out / name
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
                   "--lr", repr(BASE_ADAMW * LR_SCALE), "--muon-lr", repr(BASE_MUON * LR_SCALE),
                   "--cooldown-shape", "1-sqrt", "--seed", "1337", *flags, *p["extra"]]
            print(f"\n=== arch pilot {name}: {' '.join(flags)} ===", flush=True)
            run.mkdir(parents=True)
            (run / "command.json").write_text(json.dumps(cmd))
            with open(run / "train.log", "w") as log:
                proc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            if proc.returncode != 0:
                raise SystemExit(f"arch pilot {name} failed (exit {proc.returncode}); see {run/'train.log'}")
            ce = final_ce(run)
        results[name] = ce
        for checkpoint in run.glob("*.pt"):
            checkpoint.unlink()
        print(f"arch pilot {name}: final validation CE {ce:.4f} (reference {reference:.4f}, "
              f"delta {ce - reference:+.4f})", flush=True)

    best = min(results, key=results.get)
    launch = results[best] <= reference - MARGIN
    decision = {"reference_v1_pilot_ce": reference,
                "pilot_final_ce": results,
                "best": best, "launch_v2": launch,
                "reason": (f"{best} beat the v1 pilot by {reference - results[best]:.4f} "
                           f"{'>=' if launch else '<'} {MARGIN}"),
                "flags": VARIANTS[best] if launch else [], "lr_scale": LR_SCALE,
                "pilot_tokens_each": p["steps"] * tps}
    (args.out / "decision.json").write_text(json.dumps(decision, indent=2))
    env = args.out / "decision.env"
    if launch:
        env.write_text(
            f"MUON_LR={BASE_MUON*LR_SCALE!r}\nADAMW_LR={BASE_ADAMW*LR_SCALE!r}\n"
            f"VALUE_RESIDUAL={1 if '--value-residual' in VARIANTS[best] else 0}\n"
            f"UNET_SKIPS={1 if '--unet-skips' in VARIANTS[best] else 0}\n")
    elif env.exists():
        env.unlink()
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
