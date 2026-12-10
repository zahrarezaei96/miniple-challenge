# Experiment proposal — Team Espeon

- **Team / authors:** Zahra Rezaei (2178951), Murad Hasanov (2311194)
- **Primary track:** A — lower validation loss at the same token budget
- **One-sentence research question:** At the same 3B-token budget, does a 1-sqrt cooldown shape, with a peak learning rate checked by short pilots, give lower final full-vocabulary validation CE than the assignment's linear-to-zero WSD schedule?
- **Hypothesis and mechanism:**
  - *Cooldown shape.* Hägele et al. (NeurIPS 2024) report that a cooldown of the form `lr(t) = peak · (1 − sqrt(frac))` consistently beats linear decay in WSD schedules, with a larger gap for longer runs. Compared with linear decay, 1-sqrt lowers the learning rate quickly at the start of the cooldown (half the peak after a quarter of it) and then approaches zero slowly. This means more update steps at small learning rates, where gradient noise is averaged out. Their runs used AdamW; most MiniPLE matrices are trained with Muon, so transfer is an open question.
  - *Peak learning rate.* Bergsma et al. (ICLR 2025) find that schedule comparisons depend on using a well-chosen peak LR, so we check the assignment's peak LRs with short pilots instead of assuming them.
  - We expect a small CE reduction.
- **Peak-LR pilots (run before the full run, on the same GPU):**
  - Three short runs of 1,000 updates each (163.84M tokens, about 40 minutes each). They keep the full run's proportions: mixture at 50%, 1-sqrt cooldown over the last 30%, and the same warmup, batch, seed and data streams.
  - Both peak LRs (Muon and AdamW) are scaled together by ×0.7, ×1.0 and ×1.4.
  - **Pre-registered decision rule.** Adopt ×0.7 if its final pilot CE beats ×1.0 by at least 0.010 nats. Otherwise adopt ×1.4 if it beats ×1.0 by at least 0.020 nats; the larger margin is required because short runs are known to favour higher LRs than long runs. Otherwise keep ×1.0.
  - `scripts/pilot_lr.py` applies the rule automatically and saves the decision with the run. Pilot compute is reported in the ledger.
- **Primary metric and exact success criterion:** frozen full-vocabulary validation CE (128 × 2048 targets of `val_l2.bin`, batch 20, BF16, `scripts/evaluate_loss.py`) at exactly 2,999,910,400 tokens.
  - Success means CE < 3.0082439556717873.
  - A difference smaller than the estimated run-to-run noise will be reported as **inconclusive**, not as a win.
  - The noise estimate comes from the stable phase. If the pilots keep ×1.0, the candidate and the control share the same recipe up to 2.1B tokens, so their CE gap there measures nondeterminism and hardware effects.
- **Control and treatment:**
  - Control: the supplied assignment baseline (linear cooldown, Muon 8e-4, AdamW 6e-4). We use it without retraining because all four training-stream SHA256s match `baselines/3b/data.sha256`.
  - Treatment: the 1-sqrt cooldown (`--cooldown-shape 1-sqrt`), plus the peak-LR scale chosen by the pilots (×1.0 means unchanged).
  - Held fixed: model, optimizer, warmup (10M tokens), the cooldown start (2.1B tokens) and length (900M tokens), the end value (zero), the data and its order, the mixture boundaries, the sampled-to-full softmax switch, the batch (20×2048×4), and seed 1337.
- **Ablation:**
  - The pilots are an ablation of the peak LR, at short horizon.
  - For the cooldown shape, our own `stage1_end.pt` checkpoint is identical to the treatment up to 2.1B tokens. A linear cooldown branched from it isolates the shape effect at about 3.2 GPU-hours. We will run it if the budget allows.
  - If the pilots keep ×1.0, the supplied control already is this linear-cooldown arm.
- **Parameters:** unchanged: 146,496,016 total and trainable, all active. The changes add no parameters. Expected peak VRAM is the same as the control.
- **Starting seed / checkpoint:** random initialization, seed 1337; no inherited budget.
- **Data:** the supplied prepared 3B corpus (`data-3b-v1`) with the frozen tokenizer and validation, unchanged. Mixture: L2 → 75/12.5/12.5 from 1.5B → 50/25/25 from 2.1B. The pilots read the first part of the same streams through a metadata view (symlinks) that only moves their mixture boundary. No repeated exposure beyond the control's.
- **Token budget, evaluation grid, LR schedule:** 18,310 updates × 163,840 = 2,999,910,400 tokens. Validation every 250 updates and at the end. WSD schedule: warmup 62 updates, stable to update 12,817, then a 1-sqrt decay to zero over 5,493 updates.
- **GPU and cost:** one RTX 3090 (24 GB) rented on Vast.ai.
  - Pilots: about 2 h.
  - Full run: about 10.6 h (control: 38,104 s).
  - Setup and evaluation: about 1.5 h.
  - Total: roughly 14 GPU-hours.
- **Correctness checks:**
  - CPU unit tests (`tests/test_cooldown_shape.py`) check that the default equals the control, that warmup and the stable phase are bit-identical, the endpoints, the value 0.5 at frac = 0.25, monotonicity, and that 1-sqrt never exceeds linear.
  - A CPU end-to-end smoke run (tiny budget) logs the expected cooldown learning rates. Resume reproduces identical losses. A resume that changes the shape after the cooldown has started is rejected; branching a new shape from `stage1_end.pt` is allowed.
  - The pilot script was tested end to end on CPU with a tiny profile.
  - The course starter checks and all unit tests pass.
- **Stopping conditions / checkpoints:** `latest.pt` every 1,000 updates for recovery. `stage1_end.pt` is kept as a branch point. A crash is resumed from `latest.pt`, and replayed tokens and downtime are disclosed. The run stops at the exact budget; there is no early stopping.
- **Final evaluation:** frozen CE (batch 20, BF16) and the full zero-shot suite (HellaSwag acc_norm, PIQA acc, ARC-E acc, ARC-C acc_norm, no `--limit`). All results are development-set and single-seed, so they are labelled preliminary.
- **References and code revision:**
  - Base revision `99aa2da`, plus `cooldown_1sqrt.patch`.
  - Hägele et al., *Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations*, NeurIPS 2024.
  - Bergsma et al., *Straight to Zero: Why Linearly Decaying the Learning Rate to Zero Works Best for LLMs*, ICLR 2025.
- **Known risks:**
  - The effect may be smaller than run-to-run noise, given one seed and one run.
  - The literature result may not transfer to Muon.
  - The short-horizon pilots may mislead about the optimal LR at 3B tokens; the asymmetric margins limit this.
  - The 1-sqrt cooldown lowers the learning rate early, at the same moment as the switches to the 50/25/25 mixture and to full softmax, so its interaction with those switches is unknown.
  - Rented-host interruptions may force a resume.

## Experiment ledger

| Run | Change / hypothesis | Seed | Tokens | GPU-hours | Result / status | Next decision |
|---|---|---:|---:|---:|---|---|
| control | supplied assignment baseline, linear cooldown | 1337 | 2,999,910,400 | 10.6 (instructor) | CE 3.008244 | — |
| smoke (CPU) | 1-sqrt code path and pilot script, tiny budgets | 1337 | 5,120 each | 0 | LRs as expected; resume guard OK | launch on GPU |
| pilot x1.0 | 1-sqrt, assignment LRs, short horizon | 1337 | 163,840,000 | | | |
| pilot x0.7 | 1-sqrt, LRs ×0.7 | 1337 | 163,840,000 | | | |
| pilot x1.4 | 1-sqrt, LRs ×1.4 | 1337 | 163,840,000 | | | |
| candidate | 1-sqrt + pilot-chosen LR scale | 1337 | 2,999,910,400 | | | |
