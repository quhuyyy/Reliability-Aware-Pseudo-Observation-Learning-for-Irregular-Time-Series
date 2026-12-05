"""Configuration: the CFG dataclass, the module-level ``cfg`` instance, band constants,
legacy-fix9 switch and JSON helpers."""

import math
import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


NOTEBOOK_VERSION = "2026-11-27-rapo-its-v8"


def _default_local_root():
    """v8-S11: <repo>/data/mallorn-astronomical-classification-challenge.

    <repo> = parent of the ``rapo_its`` package (this file is rapo_its/config.py).
    Without ``__file__`` (code inlined into a notebook) fall back to the cwd.
    """
    name = "mallorn-astronomical-classification-challenge"
    here = globals().get("__file__")
    if here:
        try:
            return str(Path(here).resolve().parents[1] / "data" / name)
        except IndexError:
            pass
    return str(Path.cwd() / "data" / name)


_DEFAULT_LOCAL_ROOT = _default_local_root()


@dataclass
class CFG:
    seed: int = 0
    kaggle_root: str = (
        "/kaggle/input/datasets/breadstories/time2222/"
        "mallorn-astronomical-classification-challenge"
    )
    # v8-S11: no hard-coded machine path; <repo>/data/<dataset> relative to this file.
    local_root: str = _DEFAULT_LOCAL_ROOT
    work_dir: str = "/kaggle/working/rapo_v8_outputs"  # v8-S11
    # v8-S12: prefix of every CSV written by core functions inside cfg.work_dir.
    file_prefix: str = "v8_"
    split_ids: tuple = tuple(range(1, 21))
    train_file: str = "train_full_lightcurves.csv"
    test_file: str = "test_full_lightcurves.csv"

    max_seq_len: int = 1200
    val_fraction: float = 0.15
    internal_test_fraction: float = 0.15
    # Original attention materializes a large 5-D tensor. Keep full
    # sequences, but use a T4-safe batch size.
    batch_size: int = 8
    num_workers: int = 0

    # mTAN interpolation arguments.
    # Stage A: mTAN imputer.
    niters: int = 500  # v8-S10 (fix9: 180)
    lr: float = 1e-3
    std: float = 0.1
    latent_dim: int = 16
    rec_hidden: int = 64
    gen_hidden: int = 50
    embed_time: int = 128
    num_ref_points: int = 64
    enc_num_heads: int = 1
    dec_num_heads: int = 1
    learn_emb: bool = True
    k_iwae: int = 1
    eval_samples: int = 1
    sample_tp: float = 0.8
    norm: bool = True
    kl_annealing: bool = True
    grad_clip: float = 5.0
    patience: int = 40  # v8-S10 (fix9: 35), on the selection MSE (S2)
    min_delta: float = 1e-5
    scheduler_patience: int = 12
    scheduler_factor: float = 0.5
    min_lr: float = 1e-5

    # Scientific evaluation: hide known observations from the encoder and
    # score only those hidden observations. Masks are fixed across iterations.
    eval_mask_fraction: float = 0.20
    eval_mask_seed: int = 20260621

    # Main scientific evaluation for this project: imputation quality.
    # The model hides known real observations, predicts them back with
    # Monte Carlo latent samples, then measures error and uncertainty calibration.
    imputation_eval_samples: int = 16
    imputation_score_nll_weight: float = 0.05
    imputation_score_calibration_weight: float = 0.20
    imputation_score_corr_weight: float = 0.02
    # Gap-aware imputation evaluation for irregular Mallorn/LSST light curves.
    # Holdout points are selected across short/medium/long same-band gaps,
    # and the imputation score also checks whether uncertainty increases with gap.
    imputation_score_gap_weight: float = 0.03
    eval_holdout_strategy: str = "gap_stratified"  # "gap_stratified" or "random"
    eval_gap_bins_norm: tuple = (0.0, 0.03, 0.10, 0.25, float("inf"))

    # Stage D: probabilistic pseudo-points from latent Monte Carlo samples.
    pseudo_mc_samples: int = 8
    # Conservative pseudo generation: do not let fake observations dominate.
    pseudo_points_per_gap: int = 1
    pseudo_max_per_object: int = 20
    pseudo_var_quantile: float = 0.25
    min_gap_days: float = 1.0
    max_gap_days: float = 15.0

    # Stage B: reliability-aware classifier.
    classifier_max_seq_len: int = 420
    classifier_batch_size: int = 32
    classifier_hidden: int = 128
    classifier_layers: int = 3
    classifier_heads: int = 4
    classifier_dropout: float = 0.20
    classifier_lr: float = 5e-4
    classifier_weight_decay: float = 1e-4
    classifier_epochs: int = 35
    classifier_patience: int = 8
    # Real observations keep reliability 1.0. Pseudo observations are strongly
    # discounted and capped, even when the imputer variance is low.
    reliability_floor: float = 0.01
    reliability_var_tau: float = 0.0025
    reliability_gap_tau: float = 6.0
    pseudo_reliability_cap: float = 0.10
    # v8-S13: workers use one GPU each; DataParallel off (fix9: True).
    use_data_parallel_classifier: bool = False
    mc_dropout_runs: int = 20

    # Calibration + threshold control for rare positive class.
    # fix2: previous run was too conservative. Push recall/F2 higher, then
    # control false positives with a bounded positive-rate penalty.
    use_focal_loss: bool = True
    focal_gamma: float = 1.5
    focal_alpha_pos: float = 0.90
    focal_alpha_neg: float = 0.10
    positive_class_loss_multiplier: float = 1.90
    use_temperature_scaling: bool = True
    temperature_min: float = 1.0
    temperature_max: float = 5.0
    calibration_max_iter: int = 60

    # Post-hoc calibration for imputation uncertainty.
    # The previous gap-aware run showed good mean reconstruction but under-estimated
    # predictive std: coverage was much lower than 68% / 95%.
    # This calibration keeps pred_mean unchanged and only rescales pred_std by
    # passband + same-band gap so uncertainty becomes interpretable.
    use_imputation_uncertainty_calibration: bool = True
    imputation_calibration_min_points_per_band: int = 30
    # v8-S3b: scales < 1 let the calibrator also NARROW over-wide sigma
    # (fix9 grid started at 1.0; legacy restores it).
    imputation_calibration_scales: tuple = (
        0.5, 0.6, 0.7, 0.8, 0.9,
        1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5,
        5.0, 6.0, 7.0, 8.0
    )
    imputation_calibration_floors: tuple = (
        0.0, 0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.40
    )
    # Added to variance as gamma * same_band_gap_total_norm.
    # This forces uncertainty to grow when the missing point sits in a long gap.
    imputation_calibration_gap_gammas: tuple = (
        0.0, 0.0025, 0.005, 0.01, 0.02, 0.04, 0.08
    )
    imputation_calibration_error_weight: float = 1.0
    imputation_calibration_nll_weight: float = 0.05
    imputation_calibration_corr_weight: float = 0.02

    threshold_beta: float = 2.0
    threshold_min: float = 0.03
    threshold_max: float = 0.75
    # Recall floor is deliberately close to the real-only baseline recall.
    threshold_min_recall: float = 0.55
    threshold_relaxed_min_recall: float = 0.45
    threshold_min_positive_rate: float = 0.05
    threshold_max_positive_rate: float = 0.19
    threshold_min_precision: float = 0.17
    threshold_recall_weight: float = 1.35
    threshold_precision_weight: float = 0.20
    threshold_f1_weight: float = 0.20
    threshold_positive_rate_penalty: float = 0.10

    # EM-like full loop.
    # One outer round = refresh pseudo-points -> train Model C -> estimate
    # classifier uncertainty -> confidence-weight imputer fine-tuning.
    use_em_full_loop: bool = True
    # Fix5: the outer loop has no fixed round count. It runs until joint early
    # stopping says neither imputation nor classifier validation quality improves.
    # Set em_safety_max_rounds > 0 only if you want an emergency Kaggle cap.
    em_safety_max_rounds: int = 0
    em_min_rounds_before_stop: int = 3
    em_joint_patience: int = 4
    em_joint_min_imputation_improvement: float = 5e-4
    em_joint_min_classifier_improvement: float = 1e-3
    em_classifier_epochs_first: int = 18
    em_classifier_epochs_next: int = 12
    em_classifier_lr_factor_next: float = 0.35
    em_warm_start_from_real_only: bool = True
    em_classifier_lr_factor_warm_start: float = 0.25
    em_imputer_finetune_iters: int = 15
    em_imputer_lr_factor: float = 0.25
    em_imputer_patience: int = 6
    em_confidence_floor: float = 0.20
    em_object_loss_floor: float = 0.50
    # Fix9 guarded Block 7 -> Block 8 -> imputer feedback.
    # Generator feedback remains active inside Block 7, but the imputer receives
    # only current-round evidence from accepted fake trajectories. Rejection/no
    # accepted fake is neutral for the imputer rather than a negative signal.
    block8_fake_feedback_weight: float = 0.30
    block8_feedback_neutral: float = 0.50
    block8_min_imputer_evidence: float = 0.05
    block8_max_imputer_confidence_delta: float = 0.05
    # Candidate mTAN updates are accepted only when deterministic fixed-mask
    # validation MSE improves and MAE stays within this small tolerance.
    block8_imputer_acceptance_gate: bool = True
    block8_imputer_min_mse_improvement: float = 1e-5
    block8_imputer_max_mae_degradation: float = 2e-4

    # Fix9: Block 8 no longer uses classifier confidence to reweight the main
    # real-data reconstruction objective. It compares a no-update baseline C0,
    # a real masked-reconstruction candidate C1, and a reliability-aware
    # pseudo-point auxiliary candidate C2. Both train candidates start from the
    # same accepted imputer and use the same deterministic data order.
    block8_fix9_candidate_lr: float = 2.5e-5
    block8_fix9_candidate_iters: int = 3
    block8_fix9_train_mask_seed: int = 20260713
    block8_fix9_validation_mask_seeds: tuple = (20260621, 20260721, 20260821)
    block8_fix9_aux_weight: float = 0.03
    block8_fix9_aux_top_object_fraction: float = 0.25
    block8_fix9_aux_min_objects: int = 1
    block8_fix9_aux_max_points_per_object: int = 8
    block8_fix9_proximal_weight: float = 1e-3
    block8_fix9_max_band_mse_degradation: float = 0.03
    em_min_delta: float = 1e-4
    # Stop when uncertainty no longer decreases meaningfully.
    em_patience: int = 2
    em_min_uncertainty_improvement: float = 0.01
    # For the imputation-first version, the outer loop is selected/stopped
    # primarily by imputation quality, not by classification.
    em_min_auc_improvement: float = 0.002
    em_uncertainty_predvar_weight: float = 10.0
    em_pr_auc_penalty_weight: float = 0.15
    em_f2_penalty_weight: float = 0.10
    # v8-S2: EM best-imputer selection = -(mean selection-mask val MSE) (fix9: "neg_val_imputation_score").
    em_selection_metric: str = "neg_sel_val_mse"
    em_classifier_pr_auc_weight: float = 0.35
    em_classifier_f2_weight: float = 0.45
    em_classifier_f1_weight: float = 0.10
    em_classifier_precision_weight: float = 0.06
    em_classifier_recall_weight: float = 0.45
    em_classifier_brier_weight: float = 0.22
    em_classifier_positive_rate_penalty: float = 0.03
    # Fix3: if two validation scores are nearly tied, prefer the classifier
    # that better matches the imbalance objective: high recall/F2 and calibrated probabilities.
    em_classifier_tie_tolerance: float = 0.012
    em_classifier_min_recall_floor: float = 0.55
    em_classifier_min_precision_floor: float = 0.16
    em_classifier_tie_recall_gain: float = 0.04
    em_classifier_tie_f2_gain: float = 0.03
    em_classifier_tie_brier_gain: float = 0.015
    # Block 7 loop score: prioritize minority recall/F2 after fake-source augmentation.
    block7_loop_pr_auc_weight: float = 0.18
    block7_loop_f2_weight: float = 0.45
    block7_loop_recall_weight: float = 0.45
    block7_loop_f1_weight: float = 0.10
    block7_loop_precision_weight: float = 0.06
    block7_loop_positive_rate_penalty: float = 0.03
    em_train_real_baseline: bool = True

    # Block 7: imbalance-aware fake full-trajectory generation.
    # This is different from local pseudo-points: it creates complete synthetic
    # light-curve variants from all minority-class training source objects.
    use_block7_fake_trajectory: bool = True
    # Block 7 fix: generate fake objects only for the minority class.
    block7_minority_only: bool = True
    # -1 means infer from the current train split. For this binary task this is usually target=1.
    block7_minority_label: int = -1
    # Block 7 does not stop the whole framework by itself in fix5. The outer
    # loop uses joint early stopping over imputation and classifier validation
    # quality, so all blocks can keep improving until the full pipeline plateaus.
    block7_stop_on_classifier: bool = False
    block7_classifier_patience: int = 2
    block7_classifier_min_improvement: float = 0.001
    # Fix9: explicit nested Block 7 inner loop. Within each outer EM round,
    # Block 7 can generate/filter/retrain several times before sending its
    # aggregated feedback to Block 8 and then back to the imputer.
    block7_inner_max_iters: int = 3
    block7_inner_min_iters: int = 1
    block7_inner_patience: int = 1
    block7_inner_min_improvement: float = 0.001
    block7_inner_epochs_first: int = 8
    block7_inner_epochs_next: int = 5
    # Direct generator feedback from accepted/rejected fake trajectories.
    block7_feedback_low_score: float = 0.35
    block7_feedback_extra_fake_min_score: float = 0.60
    block7_feedback_mix_boost: float = 0.15
    block7_feedback_noise_floor: float = 0.45
    block7_feedback_noise_ceiling: float = 1.05
    fake_hard_entropy_quantile: float = 0.75
    fake_boundary_margin: float = 0.20
    fake_max_hard_objects_per_round: int = 0  # fix4: 0 means no cap; use all minority train sources
    fake_max_per_object: int = 1
    fake_minority_multiplier: int = 2
    fake_bank_max_objects: int = 2000
    fake_class_bank_max_per_class: int = 512
    fake_min_class_bank_size: int = 4
    fake_class_mix_weight: float = 0.35
    fake_latent_noise_scale: float = 0.35
    fake_time_jitter_std: float = 0.0  # v8-S7.3 (fix9: 0.015)
    fake_time_shift_max: float = 0.03
    fake_var_quantile: float = 0.50
    fake_latent_distance_max: float = 3.0
    # Distance is measured over the full latent trajectory, so practical values
    # are around 5 for this dataset. Keep it as a guardrail, not a blocker.
    fake_class_center_distance_max: float = 6.00
    fake_shape_corr_min: float = 0.45
    fake_flux_abs_max: float = 12.0
    fake_reliability_floor: float = 0.02
    fake_reliability_cap: float = 0.25
    fake_usefulness_mc_runs: int = 4
    # Keep useful boundary/minority fake trajectories, not only easy positives.
    fake_usefulness_min_score: float = 0.34
    fake_min_label_consistency: float = 0.02
    fake_boundary_keep_min_score: float = 0.50
    fake_entropy_keep_min_score: float = 0.55
    fake_hard_minority_keep: bool = True
    fake_metadata_columns: tuple = ("Z", "EBV")  # v8-S8 (fix9: ("Z", "Z_err", "EBV"))

    # Outputs.
    generate_test_submission: bool = True
    save_test_pseudo: bool = True

    # ------------------------------------------------------------------
    # v8 flags. Defaults = v8 behaviour; set_legacy_fix9(cfg) restores fix9.
    # ------------------------------------------------------------------
    legacy_fix9: bool = False
    # v8-S1: deterministic Monte-Carlo evaluation.
    deterministic_mc_eval: bool = True
    mc_eval_seed: int = 777
    # v8-S2: selection masks (validation) are separate from the reporting mask
    # (cfg.eval_mask_seed).
    selection_mask_seeds: tuple = (20260721, 20260821, 20260921)
    use_selection_masks_for_pretrain: bool = True
    block8_use_selection_masks: bool = True
    block8_train_mask_per_round: bool = True
    calibrator_fit_on_selection_mask: bool = True
    # v8-S3: calibrated pseudo variance downstream.
    use_calibrated_pseudo_variance: bool = True
    # v8-S4: non-degenerate pseudo reliability.
    reliability_mode: str = "scaled_product"  # legacy: "fix9_min_cap"
    reliability_var_tau_mode: str = "train_median"  # legacy: "fixed" (cfg.reliability_var_tau)
    use_confidence_in_reliability: bool = False  # fix9: True (train split only)
    # v8-S5: classifier probability calibration.
    classifier_calibration: str = "platt"  # legacy: "temperature"
    platt_max_iter: int = 100
    # v8-S6: holdout regimes reported by the driver.
    report_holdout_strategies: tuple = ("gap_stratified", "pseudo_regime")
    # v8-S7: Block 7 fixes.
    block7_fake_reliability_as_loss_weight: bool = True
    fake_resample_flux_err: bool = True
    fake_time_drop_out_of_range: bool = True
    block7_persistent_fake_bank: bool = False
    fake_max_bank_ratio: float = 1.0  # <=0 -> no ratio cap (fix9: only fake_bank_max_objects)
    # v8-S8: global metadata features.
    global_feature_columns: tuple = ("Z", "EBV")
    # v8-S10: pretrain snapshot = fix9 budget (ablation arm I0).
    pretrain_snapshot_iter: int = 180
    # v8-S12: per-round / per-point debug CSVs only when True.
    save_debug_csv: bool = False


cfg = CFG()


BANDS = ["u", "g", "r", "i", "z", "y"]


BAND2IDX = {band: index for index, band in enumerate(BANDS)}


DIM = len(BANDS)


# v8 helpers: legacy switch, overrides, provenance, deterministic MC,
# module-level holders. None of this touches data/GPU at import time.
# v8-S1..S13: values that restore fix9 behaviour for every new flag.
LEGACY_FIX9_VALUES = {
    "legacy_fix9": True,
    "deterministic_mc_eval": False,                      # S1
    "use_selection_masks_for_pretrain": False,           # S2
    "block8_use_selection_masks": False,                 # S2
    "block8_train_mask_per_round": False,                # S2
    "calibrator_fit_on_selection_mask": False,           # S2
    "em_selection_metric": "neg_val_imputation_score",   # S2
    "use_calibrated_pseudo_variance": False,             # S3
    "imputation_calibration_scales": (                   # S3b: fix9 grid
        1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0
    ),
    "reliability_mode": "fix9_min_cap",                  # S4
    "reliability_var_tau_mode": "fixed",                 # S4
    "use_confidence_in_reliability": True,               # S4
    "classifier_calibration": "temperature",             # S5
    "report_holdout_strategies": ("gap_stratified",),    # S6
    "block7_fake_reliability_as_loss_weight": False,     # S7.1
    "fake_resample_flux_err": False,                     # S7.2
    "fake_time_jitter_std": 0.015,                       # S7.3
    "fake_time_drop_out_of_range": False,                # S7.3
    "block7_persistent_fake_bank": True,                 # S7.4
    "fake_max_bank_ratio": 0.0,                          # S7.4
    "global_feature_columns": ("Z", "Z_err", "EBV"),     # S8
    "fake_metadata_columns": ("Z", "Z_err", "EBV"),      # S8
    "niters": 180,                                       # S10
    "patience": 35,                                      # S10
    "save_debug_csv": True,                              # S12
    "file_prefix": "ver7_fix9_",                         # S12
    "use_data_parallel_classifier": True,                # S13
}


def set_legacy_fix9(config=None):
    """v8: flip every v8 flag back to its fix9 value (in place). Returns config."""
    config = cfg if config is None else config
    for key, value in LEGACY_FIX9_VALUES.items():
        setattr(config, key, value)
    return config


def apply_overrides(config=None, overrides=None):
    """v8: apply a {field: value} dict to cfg (in place) and return it.

    Unknown keys raise KeyError (catches typos). Lists are converted to tuples
    for tuple-typed fields (JSON round trip). ``legacy_fix9: True`` is applied
    first via set_legacy_fix9, so other keys in the same dict still win.
    """
    config = cfg if config is None else config
    overrides = dict(overrides or {})
    fields = {f.name: f for f in dataclasses.fields(config)}
    legacy = overrides.pop("legacy_fix9", None)
    if legacy:
        set_legacy_fix9(config)
    elif legacy is not None:
        config.legacy_fix9 = False
    for key, value in overrides.items():
        if key not in fields:
            raise KeyError(f"apply_overrides: unknown CFG field {key!r}")
        current = getattr(config, key)
        if isinstance(current, tuple) and isinstance(value, list):
            value = tuple(value)
        setattr(config, key, value)
    return config


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        value = float(value)
        if math.isnan(value):
            return "nan"
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        return value
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if isinstance(value, Path):
        return str(value)
    return repr(value)


def cfg_to_json_dict(config=None):
    """v8-S11: JSON-safe dict of the full cfg (tuples -> lists, inf -> "inf")."""
    config = cfg if config is None else config
    return _json_safe(dataclasses.asdict(config))


def dump_cfg_json(path, config=None):
    """v8-S11: write run_config.json (strict JSON). Creates parent dirs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg_to_json_dict(config), indent=2, sort_keys=True, allow_nan=False))
    return path


def out_path(name):
    """v8-S12: <cfg.work_dir>/<cfg.file_prefix><name>."""
    return Path(cfg.work_dir) / f"{cfg.file_prefix}{name}"


def get_global_dim():
    """v8-S8: number of global metadata features (read at model construction)."""
    return int(len(tuple(cfg.global_feature_columns)))


HOLDOUT_STRATEGIES = ("gap_stratified", "random", "pseudo_regime")  # v8-S6


FEAT_DIM = 16


# v8-S8: kept for backward compatibility only (fix9 value). The real global
# feature dimension is get_global_dim() = len(cfg.global_feature_columns), read
# by ReliabilityModelC at construction time and by collate_classifier per batch.
GLOBAL_DIM = 3
