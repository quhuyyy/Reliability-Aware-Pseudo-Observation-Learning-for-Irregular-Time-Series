# RAPO-ITS v8 core API (`rapo_its` package)

`rapo_its` = fix9 definitions + patches S1-S13, split into modules (`config`, `state`, `utils`,
`data/`, `models/`, `imputation/`, `classification/`, `augmentation/`, `feedback/`, `pipeline/`).
The full API below is re-exported by `rapo_its/__init__.py`, so `rapo_its.<name>` works for every
function. Every change is marked `# v8-S<n>:` (`grep -rn "v8-S" rapo_its`). Importing has no side
effects: no data reads, no GPU work, no `mkdir`. The module-level `cfg = CFG()` is
mutated by the driver.

## 1. Configuration

| helper | meaning |
|---|---|
| `cfg` | module-level `CFG()` instance. All functions read it at call time. |
| `apply_overrides(cfg, dict)` | in-place; unknown keys raise `KeyError`; lists -> tuples for tuple fields; `legacy_fix9: True` is applied first (via `set_legacy_fix9`), other keys still win. Returns cfg. |
| `set_legacy_fix9(cfg)` | flips every v8 flag back to fix9 (`LEGACY_FIX9_VALUES`). Also sets `niters=180, patience=35`, `use_data_parallel_classifier=True`, `save_debug_csv=True`, `file_prefix="ver7_fix9_"`, the fix9 calibration-scale grid. Setting `cfg.legacy_fix9=True` by hand does NOT flip the other flags; use the helper. |
| `cfg_to_json_dict(cfg)`, `dump_cfg_json(path, cfg)` | strict-JSON dump (tuples -> lists, `inf` -> `"inf"`, `nan` -> `"nan"`). |
| `code_hash(paths=None)` | sha1 over the `rapo_its` package + `scripts/run_experiments.py`, git-free. |
| `stable_seed(base, tag)` | `zlib.crc32(f"{base}|{tag}") & 0x7FFFFFFF`. |
| `out_path(name)` | `cfg.work_dir / (cfg.file_prefix + name)`. All CSVs written by core functions use `cfg.work_dir` and `cfg.file_prefix` (default `"v8_"`). |
| `resolve_root()` | candidates: `cfg.kaggle_root` (fix9), `cfg.local_root` (default `<Time3>/data/mallorn-astronomical-classification-challenge`, resolved from `__file__`; cwd fallback when inlined in a notebook), then every `/kaggle/input/**/` folder with `train_log.csv` (complete ones with `test_log.csv` + `sample_submission.csv` first). |
| `set_band_scaler(stats)` | registers the fitted band scaler for the raw-flux export helpers (fix9 used a notebook global `band_scaler`). |

New CFG fields (v8 default / fix9 value): `legacy_fix9` (False), `deterministic_mc_eval` (True/False),
`mc_eval_seed` (777), `selection_mask_seeds` ((20260721, 20260821, 20260921)),
`use_selection_masks_for_pretrain`, `block8_use_selection_masks`, `block8_train_mask_per_round`,
`calibrator_fit_on_selection_mask` (all True/False), `em_selection_metric` ("neg_sel_val_mse" /
"neg_val_imputation_score"), `use_calibrated_pseudo_variance` (True/False), `imputation_calibration_scales`
(0.5..8.0 / 1.0..8.0, S3b), `reliability_mode` ("scaled_product"/"fix9_min_cap"), `reliability_var_tau_mode`
("train_median"/"fixed"), `use_confidence_in_reliability` (False/True), `classifier_calibration`
("platt"/"temperature"), `platt_max_iter` (100), `report_holdout_strategies`, `block7_fake_reliability_as_loss_weight`,
`fake_resample_flux_err`, `fake_time_drop_out_of_range` (True/False), `fake_time_jitter_std` (0.0/0.015),
`block7_persistent_fake_bank` (False/True), `fake_max_bank_ratio` (1.0/0 = off), `global_feature_columns` and
`fake_metadata_columns` (("Z","EBV") / ("Z","Z_err","EBV")), `niters` (500/180), `patience` (40/35),
`pretrain_snapshot_iter` (180), `save_debug_csv` (False/True), `file_prefix` ("v8_"/"ver7_fix9_"),
`use_data_parallel_classifier` (False/True), `work_dir` ("/kaggle/working/rapo_v8_outputs").

## 2. Imputer

### `train_imputer_phase(rec, dec, train_loader, val_loader, device, phase_name, max_iters, learning_rate, confidence_map=None, patience=None, snapshot_iters=(), selection_seed_bases=None, deadline_epoch=None)`
* Selection metric (best iteration, early stopping, LR scheduler) = mean latent-mean masked MSE over
  `selection_seed_bases` (None -> `pretrain_selection_mask_seeds()` = `cfg.selection_mask_seeds`; legacy: the
  reporting mask only) on the validation loader. History columns `val_*` are those multi-mask means
  (`val_mask_seed_count` = 3).
* Returns `(rec, dec, history, best_val_mse, best_iteration)`; with non-empty `snapshot_iters` a 6th item
  `snapshots = {k: {"rec": state_dict, "dec": state_dict, "best_iteration": int, "best_val_mse": float, "reached": bool}}`
  = BEST-SO-FAR state at the end of iteration k (exactly what `max_iters=k` would return). If training ends
  before k (max_iters, early stop, deadline) the snapshot is the final best state with `reached=False`.
* `deadline_epoch` (time.time() units): stop after the current iteration, best state restored; history column
  `stopped_by_deadline` (bool, every row).

### Masks and evaluators
* `make_fixed_interpolation_mask(batch, object_ids, seed_base=None, strategy=None, span_days=None)`; `strategy`
  None -> `cfg.eval_holdout_strategy`; one of `HOLDOUT_STRATEGIES = ("gap_stratified", "random", "pseudo_regime")`.
  Per-object RNG = fix9 (`default_rng((seed_base + crc32(object_id)) % 2**32)`) for all strategies.
  `pseudo_regime` (S6): per band, eligible = interior real points whose previous and next same-band real
  observations span `G = t_next - t_prev` in `[cfg.min_gap_days, cfg.max_gap_days]` days (inclusive, as in
  pseudo generation); hide `max(1, round(cfg.eval_mask_fraction * n_eligible))` points in random order, skipping a
  point if a same-band neighbour is already hidden (never two consecutive), so G is measured on real data.
  Days need the object span: `span_days` (list aligned with `object_ids`, or dict), else the module registry
  `OBJECT_SPAN_DAYS` filled by `MallornMTANDataset.__init__` (or `register_object_spans(frame)`).
* `evaluate_masked_interpolation(rec, dec, loader, device, seed_base=None, strategy=None)` (fix9 metrics dict).
* `evaluate_masked_interpolation_multi(..., seed_bases=None, strategy=None)`: default seeds =
  `block8_validation_mask_seeds()`.
* `evaluate_selection_metrics(rec, dec, loader, device, seed_bases=None, strategy=None)`: S2 selection metric.
  `selection_metric_fields(metrics)` -> `{"sel_val_mse", "sel_val_mae", "neg_sel_val_mse"}` (put these in the EM row;
  `cfg.em_selection_metric = "neg_sel_val_mse"`).
* `pretrain_selection_mask_seeds()`, `block8_validation_mask_seeds()`: the mask tuples in use (v8 or legacy).

### `evaluate_imputation_holdout_detailed(rec, dec, loader, device, num_samples=None, save_path=None, desc=..., seed_base=None, strategy=None, mc_tag="holdout")`
Returns one row per hidden real observation. `seed_base` None -> `cfg.eval_mask_seed` (REPORTING mask);
`strategy` None -> `cfg.eval_holdout_strategy`. Deterministic (S1): per-object latent noise from
`stable_seed(cfg.mc_eval_seed, f"{mc_tag}:{object_id}")` drawn on CPU (identical on CPU/CUDA and independent of
batch composition), and the global RNG is restored afterwards. Two consecutive calls return identical frames.

Per-point schema (fix9 columns, in this order, + `holdout_strategy`). "norm" = normalised flux
(`(flux - band_mean) / band_std`, train-split band scaler) or normalised time (`(mjd - t0) / max(span_days, 1)` of
the encoded object). Gaps are to the nearest CONTEXT observation (visible to the encoder, i.e. not hidden).

| column | meaning |
|---|---|
| `object_id` | object |
| `time_norm` | normalised time of the hidden point |
| `passband` | u g r i z y |
| `truth` | true normalised flux |
| `pred_mean` | mean of the MC decoder samples |
| `pred_std`, `pred_var` | raw MC std / variance (variance clamped >= 1e-6); calibrated versions replace them after `apply_imputation_uncertainty_calibration` (raw kept as `raw_pred_std`, ...) |
| `abs_error`, `squared_error` | vs truth |
| `nll` | Gaussian NLL with `pred_var` |
| `z_score` | `(truth - pred_mean) / pred_std` |
| `covered_1sigma`, `covered_2sigma` | `|z| <= 1`, `|z| <= 2` (0/1) |
| `gap_l_norm`, `gap_r_norm`, `gap_min_norm`, `gap_total_norm` | backward-compatible aliases of the same-band gap columns |
| `same_band_gap_l_norm`, `same_band_gap_r_norm` | time to previous / next same-band context observation (NaN if none) |
| `same_band_gap_min_norm`, `same_band_gap_total_norm` | min of the two; sum (= next - previous; NaN if a side is missing) |
| `all_band_gap_*_norm` | same, nearest context observation in ANY band |
| `holdout_strategy` | v8-S6: strategy used for the mask |

## 3. Uncertainty calibrator (S2/S3)

* `fit_imputation_uncertainty_calibrator(df)` (fix9): per-band grid search, DataFrame columns
  `passband` (`__global__` + bands), `scale`, `floor`, `gap_gamma`, `objective`, `coverage_1sigma`, ...
  Bands with < `imputation_calibration_min_points_per_band` points copy the global row.
* `apply_imputation_uncertainty_calibration(df, calibrator)` (fix9).
* `fit_calibrator_on_selection_mask(rec, dec, val_loader, device, strategy=None, num_samples=None, set_current=True)`
  -> `(calibrator, raw_df)`: fits on validation holdout built with `cfg.selection_mask_seeds[0]` (legacy: the
  reporting mask) and registers it as current. Then evaluate the REPORTING mask and call
  `calibrate_and_save_imputation_holdout(raw, prefix, calibrator=cal)` to apply it (out-of-sample coverage).
* `calibrate_and_save_imputation_holdout(raw_df, prefix, calibrator=None, save_csv=None)`: with `calibrator`
  given it only applies it; per-point CSVs only when `save_csv` (None -> `cfg.save_debug_csv`).
* `set_current_calibrator(cal)` / `get_current_calibrator()`: module holder `CURRENT_CALIBRATOR` (copy stored;
  empty DataFrame -> None).
* `calibrated_variance(raw_var, band, gap_feature, calibrator=None)`: vectorised
  `sigma_cal^2 = (s_b * max(sqrt(raw_var), 1e-6))^2 + f_b^2 + gamma_b * max(g, 0)`, non-finite g -> 0, unknown
  band -> `__global__` row -> identity. calibrator None -> current; no calibrator -> raw_var returned.
  Verified in the smoke test to equal `apply_imputation_uncertainty_calibration` to 1e-6 relative.

### Gap feature derivation
The calibrator's gap feature is `same_band_gap_total_norm` (both `_calibration_objective` and
`apply_imputation_uncertainty_calibration` read the column `same_band_gap_total_norm`, NaN -> 0). In
`evaluate_imputation_holdout_detailed` it is `(t_next_ctx - t_prev_ctx)` where both are times of same-band
context (non-hidden) observations, in the encoded object's normalised time `(mjd - t0) / max(mjd_max - mjd_min, 1)`
— i.e. the length of the same-band real gap that contains the query point, as a fraction of the object span
(not the distance to the point). For a pseudo point generated at the midpoint of the consecutive same-band real
pair `(left, right)` the identical quantity is `g = (right - left) / span`, with `span` the value returned by
`encode_object` (linspace subsampling keeps both endpoints, so it equals the full span). `generate_pseudo_points`
stores it as `same_band_gap_total_norm` (= `(gap_l + gap_r) / span`).

## 4. Pseudo points (S1/S3/S4)

* `generate_pseudo_points(rec, dec, frame, object_ids, device, desc, mc_tag="pseudo", calibrator=None)`:
  columns of fix9 plus `pred_var_raw`, `pred_std_raw` (MC), `pred_var` = calibrated variance (used by every
  downstream consumer: variance filter, reliability, classifier `pred_var` feature, `flux_err_norm = sqrt(pred_var)`,
  Block-8 auxiliary weights, test fills), `pred_std_calibrated`, `same_band_gap_total_norm`,
  `variance_calibrated` (bool), and raw-flux versions `pred_std_raw_flux_units_uncalibrated` /
  `pred_std_raw_flux_units_calibrated` (when a band scaler is registered). No calibrator -> raw variance + one
  warning. Deterministic per object (tag `f"{mc_tag}:{object_id}"`).
* `generate_filtered_pseudo_map(rec, dec, train_frame, split_map, device, round_name, calibrator=None)` ->
  `(pseudo_map, variance_threshold)`; tags `pseudo:train|validation|internal_test`; CSVs only with `save_debug_csv`.
  For the official test: `generate_pseudo_points(..., mc_tag="pseudo:test")`, filter `pred_var <= variance_threshold`
  (calibrated, consistent with the train filter), export `pred_std_raw` and `pred_std_calibrated`.

### Reliability (S4)
* `fit_reliability_var_tau(train_pseudo)` = median `pred_var` (calibrated) of the train pseudo frame (fallback
  `cfg.reliability_var_tau`). `resolve_reliability_var_tau(tau=None, train_pseudo=None)`.
* `compute_pseudo_reliability(pred_var, min_gap, var_tau, confidence=1, mode=None, override=None)`.
  v8: `r = clip(cap * exp(-v/tau_v) * exp(-min(gap_l,gap_r)/6), 0.01, 0.10)`; fix9: `min(cap, ... * c)`.
  `c` only if `cfg.use_confidence_in_reliability`.
* `summarize_pseudo_reliability(pseudo_frame, var_tau, prefix, override=None)` -> `{prefix}_reliability_q05..q95`,
  `_frac_floor`, `_frac_cap`, `_var_tau`, `_n` (per-round log).
* `ReliabilitySequenceDataset(..., reliability_var_tau=None, pseudo_reliability_override=None, include_pseudo=True)`;
  attribute `.reliability_var_tau`.
* `build_classifier_datasets(...)` / `build_loaders_for_model_c(..., reliability_var_tau=None, pseudo_reliability_override=None, include_pseudo=True)`:
  return arity unchanged. With tau None and `train_median` mode, tau is fit on `pseudo_map["train"]` (post variance
  filter) and used for ALL splits; read it back as `datasets["train"].reliability_var_tau` and pass it explicitly
  for the official test dataset (`ReliabilitySequenceDataset(test_frame, ..., reliability_var_tau=tau)`).
  K0/K4: `include_pseudo=False`; K1: `pseudo_reliability_override=1.0`.

## 5. Classifier (S5/S7/S8/S13)

* Batch dict (collate) gains `sample_weight` (float, 1 for real objects, `r_fake` for fakes) and `is_fake` (bool).
* Fakes (S7.1, `block7_fake_reliability_as_loss_weight`): `mask=1, fake_flag=0, pred_var=0, gap=0`, point
  reliability 1; `sample_weight = clip(r_fake, 0.02, 0.25)`. `classifier_mask_reliability_loss` multiplies the fix9
  object weight `0.5 + 0.5 * mean_point_reliability` by `sample_weight` (real: fix9 unchanged; fake: exactly
  `r_fake`). FEAT_DIM = 16 (fake_flag column always 0).
* `ReliabilityModelC(global_dim=None)`: global dim = `len(cfg.global_feature_columns)` at construction
  (`get_global_dim()`); `model.global_dim`. Checkpoints from v8 (2) and fix9 (3) are not interchangeable.
* `train_classifier_em(train_loader, val_loader, device, name, model=None, epochs=None, learning_rate=None, deadline_epoch=None)`
  -> `(model, history)`. Early stopping: `cfg.classifier_patience` epochs without monitor improvement
  (> 1e-4; monitor = `block7_classifier_loop_score` on uncalibrated validation probabilities with the
  validation-chosen threshold); the best-monitor epoch state is restored at the end (initial state if none
  improved). History column `stopped_by_deadline`. `train_classifier` got the same kwarg.
* Calibration: `fit_platt_scaling(model, val_loader, device)` -> dict `{"method": "platt", "a", "b", "n", "fit_ok"}`
  (`p = sigmoid(a * (logit1 - logit0) + b)`, `a = softplus(.) > 0`, LBFGS on BCE; identity on failure or single-class
  labels). `fit_classifier_calibration(...)` dispatches on `cfg.classifier_calibration` (float for "temperature").
  `calibrated_positive_probability(logits, cal)`, `calibration_summary(cal)` -> `calibration_method`,
  `calibration_temperature`, `platt_a`, `platt_b`. The dict is plain (safe for `torch.save`/JSON).
* `classifier_probabilities(model, loader, device, mc_runs=1, temperature=1.0, mc_tag="mcdrop")`: `temperature` =
  float (fix9) or calibration dict. Always RNG-isolated; MC dropout seeded with `stable_seed(mc_eval_seed, mc_tag)`.
  Returns `(object_ids, labels, mean_prob, mc_variance, entropy)`.
* `evaluate_model_c_on_splits(model, loaders, device, prefix, calibration=None, save_csv=None, return_val_predictions=False)`
  -> `(row, threshold, calibration, internal_predictions)` [+ `val_predictions` when `return_val_predictions=True`].
  The 3rd slot is the calibration object (Platt dict in v8, float T in legacy). `calibration` given -> reused.
  Threshold = `choose_validation_threshold` on MC-dropout calibrated validation probabilities. Row keys: `prefix`,
  calibration summary keys, `val_*` and `internal_*` from `binary_metrics` (incl. tn/fp/fn/tp, brier), entropy/MC
  variance summaries. Prediction frames: `object_id, target, probability_tde, mc_variance, predictive_entropy,
  prediction, threshold` + calibration summary columns. Threshold-table/confusion CSVs only with `save_csv`.

## 6. Block 7 / Block 8

* `generate_filtered_fake_trajectory_map(..., temperature=1.0, ..., deadline_epoch=None)` -> `({"train": accepted}, summary)`;
  `temperature` accepts the Platt dict; summary adds `block7_quality_accepted_fake_objects`,
  `block7_usefulness_kept_objects`, `block7_final_accepted_fake_objects`, `block7_fake_reliability_q05..q95`,
  `stopped_by_deadline` (True -> nothing generated). Per-iteration CSVs only with `save_debug_csv`.
* Fake generation: jitter 0, global shift kept, shifted points outside the encoded window are dropped (no clipping
  duplicates; if fewer than 3 would remain the unclipped times are used); `flux_err_norm` resampled from the
  source's real same-band values (`stable_seed(cfg.seed, "fakeerr:<fake_id>")`).
* Bank (S7.4): `update_fake_bank(bank, new_fakes, n_train_positives, new_round=False)` -> `(bank, summary)`.
  Call with `new_round=True` on the first inner iteration of every outer round (v8 discards the old bank; fix9
  `block7_persistent_fake_bank=True` keeps it). Cap `fake_bank_max_objects(n_pos) = min(fake_bank_max_objects,
  ceil(fake_max_bank_ratio * n_pos))`, keep highest `r_fake`. `summarize_fake_reliability(frame, prefix)`.
* `run_fix9_block8_candidates(rec, dec, train_loader, val_loader, device, pseudo_store, em_round, deadline_epoch=None)`
  -> `(rec, dec, history, baseline_metrics, decision)`. C2 is trained only if `pseudo_store` is non-empty (fix9
  behaviour); empty/None store -> C0 vs C1 only (the E1 C1-only arms). Baseline and acceptance on
  `block8_validation_mask_seeds()` (= selection masks); candidate inner best iteration on its first seed.
  Training masks per round: base `stable_seed(block8_fix9_train_mask_seed, f"round:{em_round}")` (+100003 per
  candidate iteration; fix9 reused the same masks every round). `decision` adds `stopped_by_deadline`,
  `c2_skipped_by_deadline`, `c2_trained`, `validation_mask_seeds`; history rows carry `train_mask_seed`,
  `stopped_by_deadline`. `train_fix9_imputer_candidate(..., em_round=None, deadline_epoch=None)`.

## 7. Determinism (S1)

`deterministic_mc(tag)` context manager: `torch.random.fork_rng(devices=all visible CUDA devices)` +
`torch.manual_seed(stable_seed(cfg.mc_eval_seed, tag))`. `rng_isolated` decorator wraps
`evaluate_masked_interpolation`, `evaluate_imputation_holdout_detailed`, `generate_pseudo_points`,
`collect_classifier_logits` (DataLoader iteration draws a base seed from the global RNG, so in fix9 every
evaluation shifted the training random stream). `latent_mc_noise(object_ids, S, shape, tag, device)` = per-object
CPU-generator noise. Training randomness is still `seed_everything(cfg.seed)`; Block 8 still reseeds via
`_set_fix9_candidate_seed` (fix9). No global `np.random` use was found in evaluation paths
(`subsample_timepoints` is training-only).
