"""v3: short pilots for gated attention, LN scaling and cautious weight decay."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pilot_lr import BASE_ADAMW, BASE_MUON, CPU, GPU, ROOT, final_ce, make_view  # noqa: E402

LR_SCALE = 1.4
WIN, LAUNCH = 0.005, 0.010
BASE = ["--value-residual", "--unet-skips"]
CANDIDATES = {"gate": ["--gated-attention"], "lns": ["--ln-scaling"], "cwd": ["--cautious-wd"]}
ENV = {"--value-residual": "VALUE_RESIDUAL", "--unet-skips": "UNET_SKIPS",
       "--gated-attention": "GATED_ATTENTION", "--ln-scaling": "LN_SCALING", "--cautious-wd": "CAUTIOUS_WD"}


def run_pilot(name, flags, args, p, tps, view, warmup):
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
               "--cooldown-shape", "1-sqrt", "--seed", "1337", *BASE, *flags, *p["extra"]]
        print(f"\n=== v3 pilot {name}: {' '.join(flags)} ===", flush=True)
        run.mkdir(parents=True)
        (run / "command.json").write_text(json.dumps(cmd))
        with open(run / "train.log", "w") as log:
            proc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            raise SystemExit(f"v3 pilot {name} failed (exit {proc.returncode}); see {run/'train.log'}")
        ce = final_ce(run)
    for checkpoint in run.glob("*.pt"):
        checkpoint.unlink()
    return ce


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/ultrafineweb_3b")
    parser.add_argument("--reference", type=Path, default=ROOT / "runs/pilot_arch/both")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/pilot_v3")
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

    results, configs = {}, {}
    for name, flags in CANDIDATES.items():
        results[name], configs[name] = run_pilot(name, flags, args, p, tps, view, warmup), flags
        print(f"v3 pilot {name}: {results[name]:.4f} (reference {reference:.4f}, "
              f"delta {results[name] - reference:+.4f})", flush=True)
    winners = [n for n in CANDIDATES if results[n] <= reference - WIN]
    if len(winners) >= 2:
        name = "+".join(winners)
        flags = [f for n in winners for f in CANDIDATES[n]]
        results[name], configs[name] = run_pilot(name, flags, args, p, tps, view, warmup), flags
        print(f"v3 pilot {name}: {results[name]:.4f} (delta {results[name] - reference:+.4f})", flush=True)
        eligible = winners + [name]
    else:
        eligible = winners
    best = min(eligible, key=results.get) if eligible else None
    launch = best is not None and results[best] <= reference - LAUNCH
    decision = {"reference_v2_pilot_ce": reference, "pilot_final_ce": results, "winners": winners,
                "best": best, "launch_v3": launch,
                "reason": ("no candidate won" if best is None else
                           f"{best} beat the v2 pilot by {reference - results[best]:.4f} "
                           f"{'>=' if launch else '<'} {LAUNCH}"),
                "flags": BASE + configs[best] if launch else [], "lr_scale": LR_SCALE,
                "pilot_tokens_each": p["steps"] * tps}
    (args.out / "decision.json").write_text(json.dumps(decision, indent=2))
    env = args.out / "decision.env"
    if launch:
        lines = [f"MUON_LR={BASE_MUON*LR_SCALE!r}", f"ADAMW_LR={BASE_ADAMW*LR_SCALE!r}"]
        lines += [f"{ENV[f]}=1" for f in decision["flags"]]
        env.write_text("\n".join(lines) + "\n")
    elif env.exists():
        env.unlink()
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
