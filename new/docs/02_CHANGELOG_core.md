# Core changelog: fix9 -> RAPO-ITS v8 (`new/src/rapo_core.py`)

Base: `new/reference/ver7_fix9_extracted.py` lines 2-4544 (cell marker dropped). Every change carries a
`# v8-S<n>:` comment (`grep -n "v8-S" src/rapo_core.py`). "Legacy" = value restored by `set_legacy_fix9(cfg)`.
API details: `01_CORE_API.md`.

| item | functions changed / added | what changed | legacy flag (fix9 value) |
|---|---|---|---|
| S1 | `deterministic_mc`, `rng_isolated`, `latent_mc_noise`, `stable_seed` (new); `evaluate_imputation_holdout_detailed`, `generate_pseudo_points`, `classifier_probabilities`, `filter_fake_by_classifier_usefulness`, `evaluate_model_c_on_splits`, `evaluate_masked_interpolation`, `collect_classifier_logits` | Latent MC noise per object from a CPU generator seeded `stable_seed(mc_eval_seed, f"{tag}:{object_id}")` (device/batch independent); MC dropout inside `fork_rng` seeded by tag (`mcdrop:validation`, `mcdrop:internal_test`, `fakeuse:<round>`); evaluation functions restore the global RNG (DataLoader iteration consumed it in fix9). | `deterministic_mc_eval=False` |
| S2 | `make_fixed_interpolation_mask` (+`strategy`), `evaluate_masked_interpolation(_multi)` (+`strategy`), `evaluate_selection_metrics`, `selection_metric_fields`, `pretrain_selection_mask_seeds`, `block8_validation_mask_seeds`, `fit_calibrator_on_selection_mask` (new); `train_imputer_phase`, `train_fix9_imputer_candidate`, `run_fix9_block8_candidates`, `calibrate_and_save_imputation_holdout` (+`calibrator`) | Pretrain/feedback best-iteration, early stop and LR scheduler on mean MSE over `selection_mask_seeds`; Block 8 baseline/acceptance (and candidate inner selection, first seed) on selection masks instead of `block8_fix9_validation_mask_seeds` (which contained the reporting seed 20260621); Block 8 train-mask base `stable_seed(block8_fix9_train_mask_seed, "round:<r>")` (fix9 reused identical masks every round); calibrator fit on `selection_mask_seeds[0]`, applied to the reporting mask; `em_selection_metric="neg_sel_val_mse"`. | `use_selection_masks_for_pretrain`, `block8_use_selection_masks`, `block8_train_mask_per_round`, `calibrator_fit_on_selection_mask` = False; `em_selection_metric="neg_val_imputation_score"` |
| S3 | `CURRENT_CALIBRATOR`, `set_current_calibrator`, `get_current_calibrator`, `calibrated_variance` (new); `generate_pseudo_points`, `generate_filtered_pseudo_map`, `add_raw_flux_columns_from_norm` | Pseudo `pred_var` = calibrated variance with gap feature `(right-left)/span` (= the calibrator's `same_band_gap_total_norm`); `pred_var_raw`, `pred_std_raw`, `pred_std_calibrated`, `same_band_gap_total_norm`, `variance_calibrated` columns; `flux_err_norm = sqrt(pred_var)`; warning + raw fallback without calibrator. | `use_calibrated_pseudo_variance=False` |
| S3b | CFG `imputation_calibration_scales` | grid extended with 0.5-0.9 so calibration can narrow sigma. | fix9 grid (1.0..8.0) |
| S4 | `fit_reliability_var_tau`, `resolve_reliability_var_tau`, `compute_pseudo_reliability`, `summarize_pseudo_reliability` (new); `ReliabilitySequenceDataset` (+`reliability_var_tau`, `pseudo_reliability_override`, `include_pseudo`), `build_classifier_datasets`, `build_loaders_for_model_c` | `r = clip(cap*exp(-v/tau_v)*exp(-gap/6), 0.01, 0.10)`, tau_v = median calibrated train pseudo variance (same tau for every split, `dataset.reliability_var_tau`), classifier confidence not used; K1 override; K0/K4 no pseudo. | `reliability_mode="fix9_min_cap"`, `reliability_var_tau_mode="fixed"`, `use_confidence_in_reliability=True` |
| S5 | `fit_platt_scaling`, `fit_classifier_calibration`, `calibrated_positive_probability`, `calibration_summary` (new); `classifier_probabilities`, `evaluate_model_c_on_splits` (+`calibration`, `save_csv`, `return_val_predictions`) | Platt dict `{"method":"platt","a","b"}` accepted wherever `temperature=` is; `evaluate_model_c_on_splits` uses `cfg.classifier_calibration`, 3rd return slot carries the calibration object; rows/prediction frames carry `calibration_method`, `calibration_temperature`, `platt_a`, `platt_b`. | `classifier_calibration="temperature"` |
| S6 | `make_fixed_interpolation_mask`, `_pseudo_regime_choice`, `OBJECT_SPAN_DAYS`, `register_object_spans`, `HOLDOUT_STRATEGIES`; `MallornMTANDataset` (registers spans); `evaluate_imputation_holdout_detailed` (+`seed_base`, `strategy`, `holdout_strategy` column) | New `pseudo_regime` holdout (G in [1,15] days, no consecutive hidden points, fix9 per-object seeding). | `report_holdout_strategies=("gap_stratified",)` (the mask function itself is unchanged for the fix9 strategies) |
| S7 | `ReliabilitySequenceDataset.__getitem__`, `collate_classifier` (`sample_weight`, `is_fake`), `classifier_mask_reliability_loss`, `generate_fake_trajectories`, `generate_filtered_fake_trajectory_map`, `summarize_fake_reliability`, `fake_bank_max_objects`, `cap_fake_bank`, `update_fake_bank` (new) | 1: fakes look real, `r_fake` only as object loss weight. 2: fake `flux_err_norm` resampled from the source's real same-band values. 3: jitter 0; out-of-window shifted points dropped instead of clipped (no duplicates). 4: bank per round, cap `ratio * n_pos`, keep highest r_fake (helper for the driver). 5: per-stage counts + r_fake quantiles in the summary. | `block7_fake_reliability_as_loss_weight=False`, `fake_resample_flux_err=False`, `fake_time_jitter_std=0.015`, `fake_time_drop_out_of_range=False`, `block7_persistent_fake_bank=True`, `fake_max_bank_ratio=0` |
| S8 | `get_global_dim` (new), `fit_global_stats`, `ReliabilitySequenceDataset`, `collate_classifier`, `ReliabilityModelC(global_dim=None)` | Global features `cfg.global_feature_columns=("Z","EBV")`, dim read at model construction; robust stats (missing/all-NaN -> (0,1)). `GLOBAL_DIM=3` constant kept but unused. | `global_feature_columns=fake_metadata_columns=("Z","Z_err","EBV")` |
| S10 | `train_imputer_phase(snapshot_iters=())`; CFG `niters=500`, `patience=40`, `pretrain_snapshot_iter=180` | Extra 6th return item `{k: {"rec","dec","best_iteration","best_val_mse","reached"}}` (best-so-far at iteration k) only when requested. | `niters=180`, `patience=35` |
| S11 | `stable_seed`, `code_hash`, `cfg_to_json_dict`, `dump_cfg_json`, `apply_overrides`, `set_legacy_fix9`, `_default_local_root`, `resolve_root`; `NOTEBOOK_VERSION` | Provenance helpers; local root relative to the file; `/kaggle/input/**/train_log.csv` search kept after `kaggle_root`. | - |
| S12 | `out_path`, `_prefixed`; `calibrate_and_save_imputation_holdout`, `grouped_imputation_report(save=True)`, `generate_filtered_pseudo_map`, `filter_fake_by_classifier_usefulness`, `generate_filtered_fake_trajectory_map`, `evaluate_model_c_on_splits`, `save_framework_progress_reports` | Per-round/per-point CSVs only with `cfg.save_debug_csv`; every CSV under `cfg.work_dir` with `cfg.file_prefix` ("v8_"). | `save_debug_csv=True`, `file_prefix="ver7_fix9_"` |
| S13 | `maybe_data_parallel` (flag), `_deadline_passed`; `deadline_epoch=None` on `train_imputer_phase`, `train_classifier`, `train_classifier_em`, `train_fix9_imputer_candidate`, `run_fix9_block8_candidates`, `generate_filtered_fake_trajectory_map` | `use_data_parallel_classifier=False`; graceful stop after the current iteration/epoch, best state restored, `stopped_by_deadline` in histories/decision/summary. | `use_data_parallel_classifier=True` (deadline default None = unchanged) |
| misc | `calibrate_and_save_imputation_holdout` | fix9 crashed when `raw_df` was None; guarded. | - |

## Verification

* `cd new/src && python3 -c "import rapo_core"`: OK (no side effects).
* `new/tests/test_core_smoke.py` (CPU, 40/20/20 stratified objects from the fix9 split, ~2.5 min): 82 checks pass.
  On the tiny subset the Block-7 filters accepted 0 fakes, so the dataset/loss plumbing checks use the raw
  candidates with r_fake = 0.1 (the full generate -> quality -> usefulness path still ran).
* `new/tests/test_baselines.py` (baselines agent) re-run against this core: 5/5 pass.

Run output tail (`python3 new/tests/test_core_smoke.py`):

```
[PASS] S4 pseudo reliability not constant | q05=0.0165 q50=0.0295 q95=0.0459
[PASS] S4 reliability within [floor, cap]
[PASS] S4 fraction at cap < 50% | {'train_reliability_q05': 0.01641330383718014, 'train_reliability_q25': 0.024352073669433594, 'train_reliability_q50': 0.02956852689385414, 'train_reliability_q75': 0.035662807524204254, 'train_reliability_q95': 0.045814789831638336, 'train_reliability_frac_floor': 0.0, 'train_reliability_frac_cap': 0.0, 'train_reliability_var_tau': 0.16010703764475182, 'train_reliability_n': 197}
[PASS] S4 K1 override -> pseudo reliability 1.0
[PASS] S4 include_pseudo=False -> no pseudo rows
[PASS] S8 Model C global dim = 2
[PASS] S5 Platt returns dict with a>0 | {'method': 'platt', 'a': 13.301105219971939, 'b': -1.9806963565705538, 'n': 20, 'fit_ok': True}
[PASS] S5 classifier_probabilities applies Platt
[PASS] S1 MC-dropout deterministic
[PASS] S5 evaluate_model_c_on_splits -> 5 items with return_val_predictions
[PASS] S5 calibration slot carries Platt dict
[PASS] evaluate_model_c_on_splits default 4 items
[PASS] S13 train_classifier_em deadline
[PASS] S7 fake candidates generated | 16 objects
[PASS] S7.3 no duplicate fake times
[PASS] S7.2 fake flux_err_norm resampled from source band
[PASS] S7.5 summary has stage counts and r_fake quantiles
note: filters accepted 0 fakes on the tiny subset; using raw candidates (r_fake=0.1) for plumbing
[PASS] S7.4 fake bank capped at ratio * n_train_positives | {'block7_fake_bank_objects': 8, 'block7_fake_bank_rows': 1053, 'block7_fake_bank_cap': 8, 'block7_fake_bank_reliability_q05': 0.1, 'block7_fake_bank_reliability_q25': 0.1, 'block7_fake_bank_reliability_q50': 0.1, 'block7_fake_bank_reliability_q75': 0.1, 'block7_fake_bank_reliability_q95': 0.1, 'block7_fake_bank_reliability_objects': 8}
[PASS] S7.4 bank regenerated per round (non-persistent)
[PASS] S7.1 fake presented like real (mask=1, fake_flag=0, pred_var=0, rel=1)
[PASS] S7.1 fake sample_weight = r_fake in [0.02, 0.25] | 0.1000
[PASS] FEAT_DIM stays 16
[PASS] S7.1 collate carries sample_weight/is_fake
[PASS] S7.1 sample_weight changes the loss
[PASS] S2 Block 8 uses selection masks
[PASS] Block 8 C2 trained with non-empty store
[PASS] S2 per-round Block-8 train mask seed
[PASS] select_fix9_block8_candidate deterministic
[PASS] S13 Block 8 deadline: C2 skipped, flag set
[PASS] Block 8 empty store -> C1 only
[PASS] S11 strict-JSON cfg dump
[PASS] S11 code hash
[PASS] S11 stable_seed deterministic
[PASS] legacy: GLOBAL dim 3, selection = reporting mask
[PASS] legacy: tau = cfg.reliability_var_tau
[PASS] legacy: reliability bit-identical to fix9 formula | 40 objects
[PASS] legacy: fakes presented as fix9 (mask=0, fake_flag=1, sample_weight=1, rel=r_fake)
[PASS] legacy: Model C global dim 3
[PASS] legacy: calibration slot is a float temperature in [1,5] | T=1.0
[PASS] legacy: temperature equals fit_temperature_scaling
[PASS] legacy: probabilities = softmax(logits / T)[:, 1]
[PASS] legacy: pseudo pred_var = raw MC variance
[PASS] restore v8 cfg
ALL 82 CHECKS PASSED in 155.5s
```
