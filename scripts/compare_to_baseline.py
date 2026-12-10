"""Compare a run's validation CE with the control run."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
CONTROL = ROOT / "baselines/3b/metrics.jsonl"
TARGET = 3.0082439556717873
MIX_START, COOLDOWN = 1_500_000_000, 2_100_000_000


def read(path: Path):
    val, lr = {}, {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        if event.get("event") == "validation":
            val[int(event["step"])] = (int(event["tokens"]), float(event["loss"]))
        elif event.get("event") == "train":
            lr[int(event["step"])] = (int(event["tokens"]), float(event.get("muon_lr", event["lr"])))
    return val, lr


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    control_val, control_lr = read(CONTROL)
    run_val, run_lr = read(args.run_dir / "metrics.jsonl")
    steps = sorted(set(control_val) & set(run_val))
    if not steps:
        raise SystemExit("No shared validation steps yet (the first one is at step 250).")

    rows = []
    for step in steps:
        tokens, control = control_val[step]
        candidate = run_val[step][1]
        rows.append((step, tokens, control, candidate, candidate - control))
    with open(args.run_dir / "compare_baseline.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["step", "tokens", "control_ce", "candidate_ce", "delta_candidate_minus_control"])
        writer.writerows(rows)

    stable = [r for r in rows if r[1] < COOLDOWN]
    cooldown = [r for r in rows if r[1] >= COOLDOWN]
    last = rows[-1]
    lines = [
        f"# Candidate vs assignment control ({args.run_dir.name})",
        "",
        f"Latest shared validation: step {last[0]:,} ({last[1]/1e9:.3f}B tokens)",
        f"- control CE   {last[2]:.4f}",
        f"- candidate CE {last[3]:.4f}",
        f"- delta        {last[4]:+.4f} (negative = candidate better)",
        "",
    ]
    if stable:
        gaps = [abs(r[4]) for r in stable if r[1] >= 1_000_000_000]
        if gaps:
            lines.append(
                "Stable phase (1B-2.1B tokens; same recipe in both runs, so this is a rough "
                f"run-to-run noise estimate): mean |delta| {sum(gaps)/len(gaps):.4f}, max {max(gaps):.4f}"
            )
    if cooldown:
        lines.append(f"Cooldown phase: {len(cooldown)} shared evaluations, best delta {min(r[4] for r in cooldown):+.4f}")
    if last[0] == 18310:
        lines += ["", f"FINAL trainer validation: {last[3]:.6f} vs target {TARGET:.6f}",
                  "Report the frozen batch-20 evaluator number (scripts/after_run.sh), not only this one."]
    (args.run_dir / "compare_baseline.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True)
    x_c = [t / 1e9 for t, _ in (control_val[s] for s in sorted(control_val))]
    y_c = [l for _, l in (control_val[s] for s in sorted(control_val))]
    x_r = [t / 1e9 for t, _ in (run_val[s] for s in sorted(run_val))]
    y_r = [l for _, l in (run_val[s] for s in sorted(run_val))]
    axes[0].plot(x_c, y_c, label="control (linear cooldown)", color="#555555")
    axes[0].plot(x_r, y_r, label=f"candidate ({args.run_dir.name})", color="#c2410c")
    axes[0].axhline(TARGET, ls=":", color="black", lw=1, label=f"target {TARGET:.4f}")
    axes[0].set_ylim(2.95, 3.6)
    axes[0].set_ylabel("validation CE (nats)")
    axes[0].legend()
    axes[1].plot([r[1] / 1e9 for r in rows], [r[4] for r in rows], marker=".", color="#c2410c")
    axes[1].axhline(0, color="black", lw=1)
    axes[1].set_ylabel("candidate - control CE")
    for steps_lr, label, color in ((control_lr, "control", "#555555"), (run_lr, "candidate", "#c2410c")):
        order = sorted(steps_lr)
        axes[2].plot([steps_lr[s][0] / 1e9 for s in order], [steps_lr[s][1] for s in order], label=label, color=color)
    axes[2].set_ylabel("Muon LR")
    axes[2].set_xlabel("consumed training tokens (billions)")
    axes[2].legend()
    for axis in axes:
        axis.axvline(MIX_START / 1e9, ls="--", color="#999999", lw=1)
        axis.axvline(COOLDOWN / 1e9, ls="--", color="#999999", lw=1)
        axis.grid(alpha=0.3)
    axes[0].set_title("Dashed lines: mixture starts (1.5B), cooldown + 50/25/25 mixture (2.1B)")
    fig.tight_layout()
    fig.savefig(args.run_dir / "compare_baseline.png", dpi=130)
    print(f"wrote {args.run_dir/'compare_baseline.png'}")


if __name__ == "__main__":
    main()
