# RAPO-ITS v8 — Design specification (single source of truth)

Status: authoritative. Every code change in `rapo_its/` and `scripts/` must map to an item ID below
(S1…S14, E1…E5). Reviewers check code against this file. If code and spec disagree,
the spec wins unless a reviewer documents why the spec is wrong (in a review log under `docs/`).

Base: the fix9 notebook `ver7_fix9.ipynb` (the final Fix9 run; not part of this repository).
Its CFG + definitions part was split into the `rapo_its` package; its top-level script is
replaced by `scripts/run_experiments.py`.

## 0. Goals

1. Fix the protocol/code problems found in the audit (2026-11-27) without changing the
   *method* more than needed. Method = mTAN VAE imputer → calibrated, reliability-weighted
   pseudo-observations → reliability-aware Transformer classifier (Model C) → Block 7
   minority latent augmentation → Block 8 guarded imputer update (C0/C1/C2).
2. Produce the experiments a paper needs: imputation ablation with baselines, a
   classification ablation with matched budgets, ≥3 seeds, CIs.
3. Run on Kaggle 2×T4 from one self-contained notebook: two worker processes, one per
   GPU, each running its own seed(s). Resumable, time-guarded, all outputs in
   `/kaggle/working/rapo_v8_outputs/`.

Non-goals: new model families; hyper-parameter search.

## 1. Code layout

```
rapo_its/                          # fix9 definitions + patches S1-S13, no top-level side effects
scripts/run_experiments.py         # experiment driver (CLI) — E1-E4
scripts/aggregate_results.py       # multi-seed aggregation → tables (CSV + LaTeX) + figures + macros (E5)
scripts/build_kaggle_notebooks.py  # assembles the Kaggle notebook(s) from the package and scripts
notebooks/*.ipynb                  # generated; do not hand-edit
```

`rapo_its` must import cleanly (`python3 -c "import rapo_its"`) without touching
data or GPUs. `cfg` is a module-level `CFG()` instance; the driver mutates its
attributes before running (`apply_overrides(cfg, dict)`). Keep the fix9 function names so
reviewers can diff. Every behavioural change is behind a CFG flag whose default is the v8
behaviour, and setting `cfg.legacy_fix9 = True` (helper `set_legacy_fix9(cfg)`) restores
fix9 behaviour for all of S1–S9 (used by tests to prove the patch is isolated).

Bump `NOTEBOOK_VERSION = "2026-11-27-rapo-its-v8"`. File prefix in outputs: `v8_`.

## 2. Patches to the core (S-items)

### S1 Deterministic Monte-Carlo
Every stochastic *evaluation* (imputation holdout MC samples, pseudo-point MC samples,
classifier MC-dropout, fake-usefulness MC) runs inside
`torch.random.fork_rng(devices=<cuda devices if cuda>)` seeded with
`stable_seed(cfg.mc_eval_seed, tag)` where `tag` is a string such as
`"val_holdout"`, `"pseudo:<split>"`, `"mcdrop:<split>"`. `stable_seed` = zlib.crc32 based.
Training randomness is untouched (still `seed_everything(cfg.seed)`).
Also seed numpy-based randomness used in evaluation paths with `np.random.default_rng(stable_seed(...))`
where global `np.random` is used today.
New CFG: `mc_eval_seed: int = 777`.
Acceptance test: two consecutive calls of `evaluate_imputation_holdout_detailed` on the
same model/loader return identical DataFrames.

### S2 Separate selection masks from reporting masks
- `cfg.eval_mask_seed = 20260621` stays the REPORTING mask (val + internal test reports).
- New `cfg.selection_mask_seeds = (20260721, 20260821, 20260921)`: used by
  (a) pretrain early stopping / best-iteration selection,
  (b) Block 8 candidate acceptance (replaces `block8_fix9_validation_mask_seeds`),
  (c) EM best-imputer selection and the imputation part of joint early stopping.
- Selection metric = mean deterministic masked MSE over the 3 selection masks on the
  VALIDATION split (`evaluate_masked_interpolation_multi`, latent mean, no MC) → lower is better.
  Replace `neg_val_imputation_score` as `em_selection_metric` by `-sel_val_mse`.
- Calibrator (S3) is FIT on validation holdout predictions built with selection mask seed
  `selection_mask_seeds[0]` and APPLIED to the reporting-mask predictions of validation and
  internal test → validation coverage is now out-of-sample w.r.t. the calibrator.
- `train_imputer_phase` currently selects on `evaluate_masked_interpolation(val)` with the
  default (= reporting) seed. Change to the selection multi-mask MSE.
- Block 8 train mask: fix9 uses a fixed `block8_fix9_train_mask_seed`; keep, but derive per
  round: `stable_seed(block8_fix9_train_mask_seed, em_round)` so repeated rounds see different
  masks (check what fix9 does; if it already varies per round keep fix9 behaviour).

### S3 Calibrated variance is used downstream
Fix9 fits `σ²_cal = (s_b σ)² + f_b² + γ_b · g` (per band b, g = same-band gap feature used by
the calibrator; find its exact definition in `evaluate_imputation_holdout_detailed` /
`_calibration_objective` and reuse the SAME normalisation) but only for reporting.
v8: after each calibrator fit, store it in a module-level holder `CURRENT_CALIBRATOR`
and, in `generate_pseudo_points`, compute for every pseudo point
`pred_var_raw` (MC variance as today) and `pred_var` = calibrated variance using the same
gap feature computed for the query point (pseudo points are at the midpoint of a same-band
gap of length G = left→right; use the definition consistent with the calibrator).
All downstream consumers (variance filter, reliability, classifier feature `pred_var`,
`flux_err_norm` = sqrt(pred_var), Block 8 auxiliary loss weights, test-fill export) use the
calibrated value. Test fills export BOTH `pred_std_raw` and `pred_std_calibrated`.
Flag: `use_calibrated_pseudo_variance: bool = True`.
If no calibrator has been fit yet, fall back to raw and log a warning (should not happen in
the v8 driver: the calibrator is fit right after pretraining).

### S4 Non-degenerate pseudo reliability
Fix9: `r = min(cap, exp(-v/τ_v)·exp(-Δ/τ_Δ)·c)` — the cap binds for ~all points (r ≡ 0.10).
v8: `r = clip(cap · exp(-v/τ_v) · exp(-Δ/τ_Δ), floor, cap)` with
- `v` = calibrated variance (S3), `Δ = min(gap_l, gap_r)` in days,
- `τ_v` = median calibrated variance of the TRAIN pseudo points of the current round
  (fit on train only; stored and reused for val/internal/test; `reliability_var_tau_mode = "train_median"`),
- `τ_Δ = 6` days (unchanged), `cap = 0.10`, `floor = 0.01` (unchanged).
- Classifier confidence `c` is NOT used (`use_confidence_in_reliability: bool = False`):
  fix9 applied it to train only (train/eval mismatch) and it makes the target circular.
Flag: `reliability_mode: str = "scaled_product"` (`"fix9_min_cap"` = legacy).
Record per round: quantiles (5/25/50/75/95%) of r and the fraction at floor/cap.

### S5 Classifier probability calibration
Keep the fix9 training recipe (focal loss γ=1.5, α 0.9/0.1, ×1.9 positives, balanced sampler)
— it is part of the method — but replace the clamped temperature scaling with **Platt
scaling** (2 parameters a, b on the validation logits, fit by LBFGS on BCE, a > 0 enforced
via softplus; `classifier_calibration: str = "platt"`, legacy `"temperature"`). Platt can
remove the prior shift introduced by the balanced sampler (temperature cannot), so Brier and
thresholds become meaningful. Apply the same calibration object wherever fix9 passes
`temperature=` (classifier_probabilities, threshold selection, MC dropout, exports).
Threshold selection: keep `choose_validation_threshold` (F2 with constraints) unchanged.

### S6 Pseudo-regime holdout mask (second evaluation regime)
Add `holdout_strategy="pseudo_regime"`: eligible real points are those whose same-band
neighbours (previous and next real observation in the same band) span
`G = t_next − t_prev ∈ [min_gap_days, max_gap_days]` (1–15 days), i.e. exactly the situation
in which pseudo points are generated. Hide a random 20% of eligible points (seeded per object
as fix9 does), never two consecutive points of the same band (so G is measured on real data).
Report all imputation metrics for both regimes: `gap_stratified` (fix9, main) and
`pseudo_regime`. Same reporting seed.

### S7 Block 7 fixes
1. Fake objects are presented to the classifier exactly like real objects:
   `mask = 1`, `fake_flag = 0`, `pred_var = 0`, `gap_l = gap_r = 0`, per-point input
   reliability = 1. The fake object's reliability `r_fake` (clipped to [0.02, 0.25]) becomes an
   **object loss weight** only (`block7_fake_reliability_as_loss_weight: bool = True`). The
   dataset returns `sample_weight` (1.0 for real objects, `r_fake` for fakes);
   `classifier_mask_reliability_loss` multiplies the per-object loss by `sample_weight`
   instead of (for fakes) mean point reliability. For real objects keep fix9's weighting.
   Keep `fake_flag` in the feature vector layout (FEAT_DIM stays 16) but always 0, so
   checkpoints/feature dims stay compatible.
2. Fake `flux_err_norm`: resample from the source object's real `flux_err_norm` in the same
   band (with replacement, seeded) instead of the tiny generated value.
3. Time augmentation: keep one global shift (`fake_time_shift_max`, normalised units) but set
   `fake_time_jitter_std = 0.0` (fix9: 0.015 of the span ≈ 34 days per point, scrambles cadence).
   Make sure shifted times are not clipped into duplicates.
4. Fake bank is regenerated every outer round (`block7_persistent_fake_bank: bool = False`):
   the bank used in round t = fakes accepted in round t's inner loop (union over inner iters).
   Cap the number of fake objects at `fake_max_bank_ratio · n_train_positives`
   (`fake_max_bank_ratio: float = 1.0`), keeping the highest `r_fake`.
5. Log per round: candidates, accepted per filter stage, bank size, r_fake quantiles.

### S8 Metadata features
Drop `Z_err` from global features (all-NaN in train, filled in test → train/test shift):
global features = (`Z`, `EBV`), `GLOBAL_DIM = 2`, `fake_metadata_columns = ("Z", "EBV")`.
Make `fit_global_stats` robust to all-NaN columns anyway (mean 0, std 1).
Flag `global_feature_columns: tuple = ("Z", "EBV")`.

### S9 Classifier selection inside the full loop
Validation-based classifier selection across rounds is noise (Spearman ≈ 0.02 vs internal).
In the full loop keep the fix9 score for *logging*, but the exported loop classifier is the
one of the round of the selected (final accepted) imputer — no separate "best classifier"
round. Paper classification claims come from E3 only.

### S10 Pretraining budget
`niters = 500`, `patience = 40` (on the selection MSE, S2), scheduler unchanged.
Save a snapshot of rec/dec at iteration `cfg.pretrain_snapshot_iter = 180` (the fix9
budget) → ablation arm I0. If early stopping happens before 180, I0 = final.

### S11 Logging and provenance
Every run writes `run_config.json` (full cfg), `status.json` (stage, start/end time, seconds
per stage, git-free code hash = sha1 of the rapo_its package + scripts/run_experiments.py), and appends to
`timing.csv`. Save `real_history`. All CSVs use the `v8_` prefix inside the run folder.

### S12 Output-size discipline
Kaggle working dir limit is 20 GB and downloads are slow: do NOT save per-round
holdout-prediction CSVs or per-inner-iteration candidate CSVs unless `cfg.save_debug_csv`.
Keep: histories, per-round summaries, final holdout predictions, final checkpoints
(imputer per arm, classifier per variant×seed), pseudo/fake summaries, test fills.

### S13 Robustness
- Worker processes use one GPU each (`CUDA_VISIBLE_DEVICES` set by the launcher);
  disable DataParallel inside workers (`use_data_parallel_classifier = False`).
- Every stage checks a wall-clock deadline (`--deadline-epoch`); if less than the
  estimated stage time remains, the stage is skipped and recorded as `skipped_time_budget`.
- Every stage is idempotent: if its `done` marker exists in the run folder, it is skipped
  (resume after a Kaggle restart or with a previous output attached as input).

## 3. Experiments (E-items)

Split: always the fix9 split (`train_test_split` with `random_state=0`, stratified) —
`split_seed = 0` is decoupled from `seed` (model seed). The driver asserts the split equals
`configs/fix9_object_split.csv` when that file is available
(ship a copy inside the notebook as a compressed constant or recompute deterministically).
Seeds: model seeds `{0, 1, 2}` (E1, E2), classifier seeds `{0, 1}` per imputer seed (E3).

### E1 Imputation ablation (per seed)
Arms, all evaluated on internal test (and validation) with both holdout regimes (S6),
deterministic MC (S1), calibrator fit on validation selection mask (S2):
- **I0** pretrain snapshot @180 iterations (fix9 budget)
- **I0+C1** I0 + repeated Block-8 C1 updates only (real masked MSE fine-tune, guard on
  selection masks), no classifier, no pseudo, until 2 consecutive rejections or 20 rounds
- **I1** full pretrain (S10)
- **I1+C1** I1 + same C1-only loop
- **I3** full RAPO-ITS v8 loop (E2) started from I1 — taken from E2's output
Baselines (CPU, same masks, same metrics incl. NLL/coverage):
- **B-lin** per-band linear interpolation (σ: residual std of leave-one-out on the train
  split per band and gap bin → gives NLL/coverage)
- **B-GP** per-object per-band Gaussian process (sklearn, RBF + WhiteKernel, length-scale
  bounds in days, fit on the visible points of that object/band; fallback to linear when < 3
  points), predictive std → NLL/coverage
- **B-mean** per-object per-band mean (sanity floor)
Metrics: MAE, RMSE, NLL, cov@1σ, cov@2σ, per band, per gap bin, n.

### E2 Full RAPO-ITS v8 loop (per seed)
Start from I1. Rounds: pseudo generation (S3/S4) → Model C train (warm start, fix9 budgets)
→ Block 7 inner loop (S7) → evaluation → Block 8 C0/C1/C2 (S2 masks). Stop: joint early
stopping with patience 3, min 3 rounds, safety cap 12 rounds (`em_safety_max_rounds=12`).
Best imputer = lowest selection MSE (S2); ties → earlier round. Save final fake bank,
pseudo maps of the selected round, imputer checkpoint (= I3), loop classifier, histories.

### E3 Classification ablation (per imputer seed × classifier seed)
All variants trained FROM SCRATCH with the identical recipe and budget
(`classifier_epochs = 60`, `classifier_patience = 10`, monitor = fix9 monitor score),
same Platt calibration (S5), same threshold rule, on the same split:
- **K0** real only
- **K1** real + pseudo (from I3), pseudo input reliability forced to 1.0 (naive imputation)
- **K2** real + pseudo (from I3), reliability-aware (S4) — RAPO without Block 7
- **K3** K2 + Block-7 fakes (final fake bank of E2, as loss-weighted objects, S7) — full RAPO-ITS
- **K4** real + Block-7 fakes, no pseudo
- **G-GBM** (CPU) HistGradientBoostingClassifier on simple per-band summary features
  (count, mean, std, max, min, skew of flux_norm, time span, Z, EBV), class_weight balanced,
  same split, Platt-calibrated on validation — a non-deep reference.
Metrics on internal test: PR-AUC, ROC-AUC, Brier, base-rate Brier, F2/precision/recall at the
validation-chosen threshold; per-run predictions saved for paired bootstrap in aggregation.

### E4 Official-test export
Using seed-0 I3 imputer and the K3 classifiers (mean probability over available classifier
seeds), produce `submission_v8.csv` (sample_submission format) and test fills with raw and
calibrated σ. Threshold = validation-chosen threshold of the ensemble.

### E5 Aggregation (`scripts/aggregate_results.py`)
Inputs: one or more run roots (local folders or `/kaggle/input/*`). Outputs into
`aggregate/`: tables (CSV + booktabs `.tex`), figures (PDF + PNG), `results_macros.tex`
(`\newcommand{\vImpIThreeTestRMSE}{0.381}` style, mean ± std over seeds), and
`RESULTS_SUMMARY.md`. Statistics: mean ± std over seeds; for E3 also pooled stratified
bootstrap 95% CI and paired bootstrap ΔPR-AUC (K3−K0, K2−K0, K3−K2, K2−K1) with p-values;
for E1 paired per-point differences (I3 vs I1+C1, I1+C1 vs I1, I1 vs I0) with bootstrap CI.

## 4. Scheduling on Kaggle (2×T4, 12 h)

Launcher (`scripts/run_experiments.py launch`) starts two worker subprocesses:
GPU0 → seeds [0, 2], GPU1 → seed [1] (+ CPU process for baselines B-* and G-GBM).
Per seed order: E1-pretrain(I0,I1) → E1 C1-only arms → E2 → E3 (K0, K3, K2, K1, K4 priority).
Each worker gets a deadline = start + `TIME_BUDGET_HOURS` (default 11.0) and skips what does
not fit. A second session can be started with the first session's output attached;
completed stages are skipped (S13). The final cell runs E4 (if possible) and E5 on all runs
found and zips `aggregate/` + small CSVs into `rapo_v8_results_small.zip`.

## 5. Smoke profile

`--profile smoke`: 40 train / 20 val / 20 internal objects (stratified, keep ≥3 positives
per split), `niters=3`, `pretrain_snapshot_iter=2`, classifier epochs 2, EM cap 2 rounds,
Block 7 inner 1, MC samples 2, E3 one seed, baselines on 10 objects. Must finish on a laptop
CPU in < 15 min and exercise every code path (incl. E4, E5).

## 6. Amendments (log)

- **S3b (2026-11-27)** — calibration scale grid extended below 1
  (0.5 … 0.9). Fix9's grid starts at 1.0, so the calibrator could only widen σ. That made
  it unable to narrow the over-wide train-residual σ of B-mean/B-lin, which showed up when
  the baselines agent compared baselines with the fix9 mask. Applies to every arm. Legacy
  flag restores the fix9 grid.
- **Baselines** — the σ of B-mean/B-lin is the std of the same predictor's residuals on the
  train split's hidden points, using the same strategy and mask seed. This replaces
  leave-one-out. The B-GP WhiteKernel noise lower bound is 1e-2 (normalize_y units); with
  1e-5 a few bands collapsed to zero noise.
