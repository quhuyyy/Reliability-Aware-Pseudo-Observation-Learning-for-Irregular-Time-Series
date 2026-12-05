# ============================================================
# ============================================================
# Gap-aware uncertainty-calibrated mTAN imputation for Mallorn
# Ver7 adds Block 7: imbalance-aware fake full-trajectory generation
# Core task: reliable missing-value imputation for irregular light curves
# Downstream classification is used only as a secondary evaluation.
#
# Main additions:
# - Mallorn dataset adapter
# - masked holdout imputation evaluation
# - same-band and all-band temporal gap analysis
# - passband-wise uncertainty calibration
# - gap-aware uncertainty scaling
# - EM-like refinement with imputation-first stopping
# - separate best-imputer and best-classifier selection for EM reporting
# - Block 7 imbalance-aware fake trajectory generation for all minority-class source objects
# - Fix5: joint early stopping plus a full per-round framework timeline
# - Fix6: save official-test fill files with raw flux and calendar time
# ============================================================
# ============================================================
# RAPO-ITS v8 core: fix9 definitions + patches S1-S13 (see new/docs/00_DESIGN_SPEC_v8.md).
# Every behavioural change is marked "# v8-S<n>:" and is behind a CFG flag;
# set_legacy_fix9(cfg) restores fix9 behaviour. Importing this module has no
# side effects (no data reads, no GPU work, no directory creation).
NOTEBOOK_VERSION = "2026-11-27-rapo-its-v8"  # v8-S11: version bump

import os
import math
import random
import time
import zlib
import contextlib  # v8-S1
import functools  # v8-S1
import dataclasses  # v8-S11
import hashlib  # v8-S11
import json  # v8-S11
import warnings  # v8-S3
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import WeightedRandomSampler


def _default_local_root():
    """v8-S11: <Time3>/data/mallorn-astronomical-classification-challenge.

    Time3 = parents of new/src (this file lives in new/src/rapo_core.py). When the
    core is inlined into a notebook (no __file__), fall back to the cwd.
    """
    name = "mallorn-astronomical-classification-challenge"
    here = globals().get("__file__")
    if here:
        try:
            return str(Path(here).resolve().parents[2] / "data" / name)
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
    # v8-S11: no hard-coded machine path; <Time3>/data/<dataset> relative to this file.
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


# ============================================================
# v8 helpers: legacy switch, overrides, provenance, deterministic MC,
# module-level holders. None of this touches data/GPU at import time.
# ============================================================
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


def stable_seed(base, tag=""):
    """v8-S1/S11: process-independent 31-bit seed from (base, tag) via zlib.crc32."""
    payload = f"{int(base)}|{tag}".encode("utf-8")
    return int(zlib.crc32(payload) & 0x7FFFFFFF)


def code_hash(paths=None):
    """v8-S11: git-free sha1 over the given source files (default: rapo_core.py
    and, if present, rapo_run.py next to it). Missing files are skipped."""
    if paths is None:
        here = globals().get("__file__")
        base = Path(here).resolve().parent if here else Path.cwd()
        paths = [base / "rapo_core.py", base / "rapo_run.py"]
    digest = hashlib.sha1()
    for path in paths:
        path = Path(path)
        if path.is_file():
            digest.update(path.name.encode("utf-8"))
            digest.update(path.read_bytes())
    return digest.hexdigest()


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


def _deadline_passed(deadline_epoch):
    """v8-S13: True when a wall-clock deadline (time.time() units) has passed."""
    return deadline_epoch is not None and time.time() > float(deadline_epoch)


@contextlib.contextmanager
def deterministic_mc(tag, enabled=None):
    """v8-S1: run a stochastic evaluation inside torch.random.fork_rng.

    The global CPU/CUDA RNG state is saved, seeded with
    stable_seed(cfg.mc_eval_seed, tag), and restored on exit, so training
    randomness is untouched and repeated evaluations are identical.
    """
    enabled = cfg.deterministic_mc_eval if enabled is None else bool(enabled)
    if not enabled:
        yield None
        return
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices, enabled=True):
        seed = stable_seed(cfg.mc_eval_seed, tag)
        torch.manual_seed(seed)  # seeds CPU and all CUDA devices
        yield seed


def rng_isolated(func):
    """v8-S1: decorator running an evaluation inside deterministic_mc(<func name>).

    Besides MC sampling, evaluation paths consume the global torch RNG
    indirectly (every DataLoader iterator draws a base seed from it), which in
    fix9 made training randomness depend on how many evaluations ran. Under
    cfg.deterministic_mc_eval the global state is saved/restored around the call.
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        with deterministic_mc(f"isolated:{func.__name__}"):
            return func(*args, **kwargs)
    return wrapper


def latent_mc_noise(object_ids, num_samples, latent_shape, tag, device, dtype=torch.float32):
    """v8-S1: per-object standard-normal latent noise, shape (S, B, *latent_shape).

    Generated on CPU with a torch.Generator seeded by
    stable_seed(cfg.mc_eval_seed, f"{tag}:{object_id}"), so the noise of an
    object does not depend on batch composition, loader order, or device
    (common random numbers across models/arms; identical on CPU and CUDA).
    """
    chunks = []
    for object_id in object_ids:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(stable_seed(cfg.mc_eval_seed, f"{tag}:{object_id}"))
        chunks.append(
            torch.randn((int(num_samples),) + tuple(latent_shape), generator=generator)
        )
    return torch.stack(chunks, dim=1).to(device=device, dtype=dtype)


# v8-S3: module-level holder for the current imputation-uncertainty calibrator.
CURRENT_CALIBRATOR = None
_CALIBRATOR_WARNED = False
# Band scaler used by the raw-flux helpers (fix9 relied on a notebook global).
band_scaler = None
# v8-S6: object time span in days, filled by MallornMTANDataset (not at import).
OBJECT_SPAN_DAYS = {}


def set_band_scaler(stats):
    """v8: register the fitted band scaler for the raw-flux export helpers."""
    global band_scaler
    band_scaler = stats
    return stats


def set_current_calibrator(calibrator):
    """v8-S3: store the calibrator (DataFrame from fit_imputation_uncertainty_calibrator)."""
    global CURRENT_CALIBRATOR, _CALIBRATOR_WARNED
    if calibrator is not None and hasattr(calibrator, "empty") and calibrator.empty:
        calibrator = None
    CURRENT_CALIBRATOR = None if calibrator is None else calibrator.copy()
    _CALIBRATOR_WARNED = False
    return CURRENT_CALIBRATOR


def get_current_calibrator():
    """v8-S3: return the current calibrator DataFrame or None."""
    return CURRENT_CALIBRATOR


def _calibrator_params(calibrator):
    """passband -> (scale, floor, gap_gamma); '__global__' fallback; identity if absent."""
    params = {}
    if calibrator is None or (hasattr(calibrator, "empty") and calibrator.empty):
        return params
    for _, row in calibrator.iterrows():
        params[str(row["passband"])] = (
            float(row["scale"]), float(row["floor"]), float(row["gap_gamma"])
        )
    return params


def calibrated_variance(raw_var, band, gap_feature, calibrator=None):
    """v8-S3: sigma_cal^2 = (s_b * sigma_raw)^2 + f_b^2 + gamma_b * g.

    Identical arithmetic to apply_imputation_uncertainty_calibration:
    sigma_raw = max(sqrt(raw_var), 1e-6); g = same_band_gap_total_norm, i.e.
    (next same-band context time - previous same-band context time) in the
    object's normalised time units ((mjd - t0) / max(span_days, 1)); NaN/inf/negative
    g -> 0. Unknown band -> '__global__' row -> identity (1, 0, 0).
    Accepts scalars or array-likes (broadcast); returns float or np.ndarray.
    calibrator=None -> get_current_calibrator(); if still None, raw_var is returned.
    """
    calibrator = get_current_calibrator() if calibrator is None else calibrator
    scalar = np.ndim(raw_var) == 0 and np.ndim(band) == 0 and np.ndim(gap_feature) == 0
    raw = np.atleast_1d(np.asarray(raw_var, dtype=np.float64))
    gap = np.atleast_1d(np.asarray(gap_feature, dtype=np.float64))
    bands = np.atleast_1d(np.asarray(band, dtype=object)).astype(str)
    raw, gap, bands = np.broadcast_arrays(raw, gap, bands)
    params = _calibrator_params(calibrator)
    if not params:
        out = raw.astype(np.float64).copy()
        return float(out[0]) if scalar else out
    global_params = params.get("__global__", (1.0, 0.0, 0.0))
    scale = np.array([params.get(b, global_params)[0] for b in bands], dtype=np.float64)
    floor = np.array([params.get(b, global_params)[1] for b in bands], dtype=np.float64)
    gamma = np.array([params.get(b, global_params)[2] for b in bands], dtype=np.float64)
    gap = np.where(np.isfinite(gap), gap, 0.0)
    sigma_raw = np.maximum(np.sqrt(np.maximum(raw, 0.0)), 1e-6)
    out = (scale * sigma_raw) ** 2 + floor ** 2 + gamma * np.maximum(gap, 0.0)
    return float(out[0]) if scalar else out


def register_object_spans(frame):
    """v8-S6: record span_days = max(mjd_max - mjd_min, 1) per object (used by the
    pseudo_regime holdout to convert normalised gaps to days)."""
    if frame is None or frame.empty:
        return OBJECT_SPAN_DAYS
    agg = frame.groupby(frame["object_id"].astype(str))["mjd"].agg(["min", "max"])
    for object_id, row in agg.iterrows():
        OBJECT_SPAN_DAYS[str(object_id)] = max(float(row["max"] - row["min"]), 1.0)
    return OBJECT_SPAN_DAYS


def get_global_dim():
    """v8-S8: number of global metadata features (read at model construction)."""
    return int(len(tuple(cfg.global_feature_columns)))


def unwrap_model(model):
    """Return the actual module when DataParallel is used."""
    return model.module if isinstance(model, nn.DataParallel) else model


def maybe_data_parallel(model):
    """Use both Kaggle T4 GPUs for Model C. mTAN remains on one GPU for safety."""
    if (
        cfg.use_data_parallel_classifier
        and torch.cuda.is_available()
        and torch.cuda.device_count() >= 2
    ):
        print("Using DataParallel for Model C on", torch.cuda.device_count(), "GPUs")
        return nn.DataParallel(model)
    return model


def load_unwrapped_state(model, state_dict):
    unwrap_model(model).load_state_dict(state_dict)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_root():
    # v8-S11: fix9 kaggle_root first, then local_root (relative to this file),
    # then any /kaggle/input/**/ folder holding train_log.csv (dataset names vary).
    candidates = [Path(cfg.kaggle_root), Path(cfg.local_root)]
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.is_dir():
        found = sorted(path.parent for path in kaggle_input.rglob("train_log.csv"))
        complete = [
            path for path in found
            if (path / "test_log.csv").is_file()
            and (path / "sample_submission.csv").is_file()
        ]
        candidates.extend(complete)
        candidates.extend(path for path in found if path not in complete)
    seen = set()
    for root in candidates:
        root = Path(root)
        if root in seen:
            continue
        seen.add(root)
        if (root / "train_log.csv").is_file():
            return root
    raise FileNotFoundError(
        "Mallorn dataset not found. Attach the Kaggle dataset containing "
        "train_log.csv, test_log.csv, sample_submission.csv, and split_XX folders."
    )


def load_all_splits(root, file_name):
    frames = []
    raw_rows = 0
    for split_id in cfg.split_ids:
        path = root / f"split_{split_id:02d}" / file_name
        frame = pd.read_csv(path)
        raw_rows += len(frame)
        frame = frame.rename(
            columns={
                "Time (MJD)": "mjd",
                "Flux": "flux",
                "Flux_err": "flux_err",
                "Filter": "passband",
            }
        )
        frame["object_id"] = frame["object_id"].astype(str)
        frame["passband"] = frame["passband"].astype(str).str.strip()
        frame["split_id"] = split_id
        frame["source_file"] = f"split_{split_id:02d}/{file_name}"
        frames.append(frame)
    frame = pd.concat(frames, ignore_index=True)
    frame = frame.replace([np.inf, -np.inf], np.nan)
    frame = frame.dropna(subset=["object_id", "mjd", "flux", "passband"])
    frame = frame[frame["passband"].isin(BANDS)].copy()
    frame = frame.drop_duplicates(["object_id", "mjd", "passband"], keep="last")
    print(
        f"{file_name}: raw={raw_rows:,}, retained={len(frame):,}, "
        f"objects={frame['object_id'].nunique():,}"
    )
    return frame


def fit_band_scaler(train_frame):
    stats = (
        train_frame.groupby("passband")["flux"]
        .agg(["mean", "std"])
        .reindex(BANDS)
    )
    stats["std"] = stats["std"].fillna(1.0).replace(0.0, 1.0)
    return stats


def apply_band_scaler(frame, stats):
    frame = frame.copy()
    mean_map = stats["mean"].to_dict()
    std_map = stats["std"].to_dict()
    frame["flux_norm"] = (
        frame["flux"] - frame["passband"].map(mean_map)
    ) / frame["passband"].map(std_map)
    frame["flux_norm"] = frame["flux_norm"].clip(-10.0, 10.0)
    if "flux_err" in frame.columns:
        frame["flux_err_norm"] = (
            frame["flux_err"].abs() / frame["passband"].map(std_map)
        ).clip(0.0, 10.0)
    else:
        frame["flux_err_norm"] = 0.0
    return frame


def add_mjd_calendar_columns(frame, mjd_col="mjd"):
    """Add human-readable UTC time columns converted from Modified Julian Date."""
    if frame is None or frame.empty or mjd_col not in frame.columns:
        return frame
    work = frame.copy()
    mjd = pd.to_numeric(work[mjd_col], errors="coerce")
    dt = pd.Timestamp("1858-11-17 00:00:00", tz="UTC") + pd.to_timedelta(mjd, unit="D")
    work["datetime_utc"] = dt.dt.strftime("%Y-%m-%d %H:%M:%S")
    work["date_utc"] = dt.dt.strftime("%Y-%m-%d")
    work["time_utc"] = dt.dt.strftime("%H:%M:%S")
    work["year_utc"] = dt.dt.year
    work["month_utc"] = dt.dt.month
    work["day_utc"] = dt.dt.day
    work["hour_utc"] = dt.dt.hour
    work["minute_utc"] = dt.dt.minute
    work["second_utc"] = dt.dt.second
    return work


def _scaler_maps(stats=None):
    if stats is None:
        stats = globals().get("band_scaler", None)
    if stats is None or not hasattr(stats, "columns"):
        return {}, {}
    return stats["mean"].to_dict(), stats["std"].to_dict()


def add_raw_flux_columns_from_norm(frame, stats=None):
    """Add raw/original-scale flux columns while preserving normalized columns."""
    if frame is None or frame.empty or "passband" not in frame.columns:
        return frame
    work = frame.copy()
    mean_map, std_map = _scaler_maps(stats)
    if not mean_map or not std_map:
        return work
    mean = work["passband"].map(mean_map).astype(float)
    std = work["passband"].map(std_map).astype(float)
    if "flux_norm" in work.columns:
        raw_flux = work["flux_norm"].astype(float) * std + mean
        work["flux_raw"] = raw_flux
        # For readable real+filled files, use flux as the real-scale value.
        if "flux" not in work.columns:
            work["flux"] = raw_flux
    if "flux_err_norm" in work.columns:
        raw_err = work["flux_err_norm"].astype(float).abs() * std
        work["flux_err_raw"] = raw_err
        if "flux_err" not in work.columns:
            work["flux_err"] = raw_err
    if "pred_var" in work.columns:
        work["pred_var_raw_flux_units"] = work["pred_var"].astype(float) * (std ** 2)
        work["pred_std_raw_flux_units"] = np.sqrt(work["pred_var_raw_flux_units"].clip(lower=0.0))
    # v8-S3: uncalibrated (MC) and calibrated std in original flux units.
    if "pred_std_raw" in work.columns:
        work["pred_std_raw_flux_units_uncalibrated"] = work["pred_std_raw"].astype(float).abs() * std
    if "pred_std_calibrated" in work.columns:
        work["pred_std_raw_flux_units_calibrated"] = work["pred_std_calibrated"].astype(float).abs() * std
    return work


def add_holdout_raw_flux_columns(frame, stats=None):
    """Add raw/original-scale truth, prediction, and error columns to holdout reports."""
    if frame is None or frame.empty or "passband" not in frame.columns:
        return frame
    work = frame.copy()
    mean_map, std_map = _scaler_maps(stats)
    if not mean_map or not std_map:
        return work
    mean = work["passband"].map(mean_map).astype(float)
    std = work["passband"].map(std_map).astype(float)
    if "truth" in work.columns:
        work["truth_raw_flux"] = work["truth"].astype(float) * std + mean
    if "pred_mean" in work.columns:
        work["pred_mean_raw_flux"] = work["pred_mean"].astype(float) * std + mean
    if "pred_std" in work.columns:
        work["pred_std_raw_flux"] = work["pred_std"].astype(float).abs() * std
        work["pred_var_raw_flux"] = work["pred_std_raw_flux"] ** 2
    if "raw_pred_std" in work.columns:
        work["uncalibrated_pred_std_raw_flux"] = work["raw_pred_std"].astype(float).abs() * std
        work["uncalibrated_pred_var_raw_flux"] = work["uncalibrated_pred_std_raw_flux"] ** 2
    if "abs_error" in work.columns:
        work["abs_error_raw_flux"] = work["abs_error"].astype(float) * std
    if "squared_error" in work.columns:
        work["squared_error_raw_flux"] = work["squared_error"].astype(float) * (std ** 2)
    return work


def prepare_pseudo_point_frame(frame, stats=None, source_kind="pseudo_fill"):
    """Readable generated-point table: raw flux, calendar time, and mask=0."""
    if frame is None or frame.empty:
        return frame
    work = add_raw_flux_columns_from_norm(frame, stats)
    work = add_mjd_calendar_columns(work, "mjd")
    work["mask"] = 0.0
    work["point_type"] = source_kind
    return work


def prepare_real_point_frame(frame, object_ids=None):
    """Readable real-observation table with mask=1 for comparison with pseudo points."""
    if frame is None or frame.empty:
        return pd.DataFrame()
    work = frame.copy()
    if object_ids is not None:
        wanted = set(map(str, object_ids))
        work = work[work["object_id"].astype(str).isin(wanted)].copy()
    work = add_mjd_calendar_columns(work, "mjd")
    work["mask"] = 1.0
    work["point_type"] = "real_observation"
    if "flux_raw" not in work.columns and "flux" in work.columns:
        work["flux_raw"] = work["flux"]
    if "flux_err_raw" not in work.columns and "flux_err" in work.columns:
        work["flux_err_raw"] = work["flux_err"]
    for col in ["pred_var", "pred_var_raw_flux_units", "pred_std_raw_flux_units", "gap_l", "gap_r"]:
        if col not in work.columns:
            work[col] = np.nan
    return work


def build_real_plus_pseudo_points(real_frame, pseudo_frame, object_ids=None):
    """Combined readable table: real observations (mask=1) plus fill points (mask=0)."""
    real = prepare_real_point_frame(real_frame, object_ids)
    pseudo = prepare_pseudo_point_frame(pseudo_frame, source_kind="pseudo_fill")
    common_cols = [
        "object_id", "split_id", "source_file", "mjd", "datetime_utc", "date_utc", "time_utc",
        "year_utc", "month_utc", "day_utc", "hour_utc", "minute_utc", "second_utc",
        "passband", "flux", "flux_raw", "flux_norm", "flux_err", "flux_err_raw",
        "flux_err_norm", "pred_var", "pred_var_raw_flux_units", "pred_std_raw_flux_units",
        "mask", "point_type", "gap_l", "gap_r",
    ]
    frames = []
    for part in [real, pseudo]:
        if part is None or part.empty:
            continue
        tmp = part.copy()
        for col in common_cols:
            if col not in tmp.columns:
                tmp[col] = np.nan
        frames.append(tmp[common_cols])
    if not frames:
        return pd.DataFrame(columns=common_cols)
    out = pd.concat(frames, ignore_index=True)
    return out.sort_values(["object_id", "mjd", "passband", "mask"], ascending=[True, True, True, False]).reset_index(drop=True)


class MallornMTANDataset(Dataset):
    """Adapter only: Mallorn rows -> original mTAN [values, masks, time]."""

    def __init__(self, frame, object_ids):
        wanted = set(map(str, object_ids))
        frame = frame[frame["object_id"].isin(wanted)].copy()
        self.groups = {
            object_id: group.sort_values("mjd").reset_index(drop=True)
            for object_id, group in frame.groupby("object_id", sort=False)
        }
        self.objects = [
            str(object_id) for object_id in object_ids
            if str(object_id) in self.groups
        ]
        self.retained_observations = sum(
            min(len(self.groups[object_id]), cfg.max_seq_len)
            for object_id in self.objects
        )
        # v8-S6: span in days per object (linspace subsampling keeps both endpoints,
        # so the span of the encoded sequence equals the span of the full group).
        for object_id in self.objects:
            mjd = self.groups[object_id]["mjd"].to_numpy(np.float64)
            OBJECT_SPAN_DAYS[object_id] = max(float(mjd.max() - mjd.min()), 1.0)

    def __len__(self):
        return len(self.objects)

    def __getitem__(self, index):
        object_id = self.objects[index]
        rows = self.groups[object_id]
        if len(rows) > cfg.max_seq_len:
            indices = np.linspace(
                0, len(rows) - 1, cfg.max_seq_len
            ).round().astype(int)
            rows = rows.iloc[indices].reset_index(drop=True)

        mjd = rows["mjd"].to_numpy(np.float32)
        t0 = float(mjd.min())
        span = max(float(mjd.max() - t0), 1.0)
        times = ((mjd - t0) / span).astype(np.float32)
        band_indices = rows["passband"].map(BAND2IDX).to_numpy(np.int64)
        flux = rows["flux_norm"].to_numpy(np.float32)

        values = np.zeros((len(rows), DIM), dtype=np.float32)
        masks = np.zeros((len(rows), DIM), dtype=np.float32)
        values[np.arange(len(rows)), band_indices] = flux
        masks[np.arange(len(rows)), band_indices] = 1.0
        return {
            "object_id": object_id,
            "values": torch.from_numpy(values),
            "masks": torch.from_numpy(masks),
            "times": torch.from_numpy(times),
        }


def collate_mtan(batch):
    batch_size = len(batch)
    max_time = max(item["times"].shape[0] for item in batch)
    tensor = torch.zeros(batch_size, max_time, 2 * DIM + 1)
    object_ids = []
    for index, item in enumerate(batch):
        length = item["times"].shape[0]
        tensor[index, :length, :DIM] = item["values"]
        tensor[index, :length, DIM:2 * DIM] = item["masks"]
        tensor[index, :length, -1] = item["times"]
        object_ids.append(item["object_id"])
    return tensor, object_ids


def make_loader(dataset, shuffle):
    return DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        num_workers=cfg.num_workers,
        collate_fn=collate_mtan,
        pin_memory=torch.cuda.is_available(),
    )


# ============================================================
# Original mTAN model blocks from mTAN/src/models.py.
# Only device placement is made runtime-safe for current PyTorch.
# ============================================================
class multiTimeAttention(nn.Module):
    def __init__(self, input_dim, nhidden=16, embed_time=16, num_heads=1):
        super(multiTimeAttention, self).__init__()
        assert embed_time % num_heads == 0
        self.embed_time = embed_time
        self.embed_time_k = embed_time // num_heads
        self.h = num_heads
        self.dim = input_dim
        self.nhidden = nhidden
        self.linears = nn.ModuleList(
            [
                nn.Linear(embed_time, embed_time),
                nn.Linear(embed_time, embed_time),
                nn.Linear(input_dim * num_heads, nhidden),
            ]
        )

    def attention(self, query, key, value, mask=None, dropout=None):
        dim = value.size(-1)
        d_k = query.size(-1)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
        scores = scores.unsqueeze(-1).repeat_interleave(dim, dim=-1)
        if mask is not None:
            scores = scores.masked_fill(
                mask.unsqueeze(-3) == 0,
                torch.finfo(scores.dtype).min,
            )
        p_attn = F.softmax(scores, dim=-2)
        if dropout is not None:
            p_attn = dropout(p_attn)
        return torch.sum(p_attn * value.unsqueeze(-3), -2), p_attn

    def forward(self, query, key, value, mask=None, dropout=None):
        batch, _, dim = value.size()
        if mask is not None:
            mask = mask.unsqueeze(1)
        value = value.unsqueeze(1)
        query, key = [
            layer(x)
            .view(x.size(0), -1, self.h, self.embed_time_k)
            .transpose(1, 2)
            for layer, x in zip(self.linears, (query, key))
        ]
        x, _ = self.attention(query, key, value, mask, dropout)
        x = x.transpose(1, 2).contiguous().view(batch, -1, self.h * dim)
        return self.linears[-1](x)


class enc_mtan_rnn(nn.Module):
    def __init__(
        self, input_dim, query, latent_dim=2, nhidden=16,
        embed_time=16, num_heads=1, learn_emb=False,
    ):
        super(enc_mtan_rnn, self).__init__()
        self.embed_time = embed_time
        self.dim = input_dim
        self.nhidden = nhidden
        self.register_buffer("query", query)
        self.learn_emb = learn_emb
        self.att = multiTimeAttention(
            2 * input_dim, nhidden, embed_time, num_heads
        )
        self.gru_rnn = nn.GRU(
            nhidden, nhidden, bidirectional=True, batch_first=True
        )
        self.hiddens_to_z0 = nn.Sequential(
            nn.Linear(2 * nhidden, 50),
            nn.ReLU(),
            nn.Linear(50, latent_dim * 2),
        )
        if learn_emb:
            self.periodic = nn.Linear(1, embed_time - 1)
            self.linear = nn.Linear(1, 1)

    def learn_time_embedding(self, time_steps):
        time_steps = time_steps.unsqueeze(-1)
        return torch.cat(
            [self.linear(time_steps), torch.sin(self.periodic(time_steps))],
            dim=-1,
        )

    def fixed_time_embedding(self, positions):
        encoding = torch.zeros(
            positions.shape[0], positions.shape[1], self.embed_time,
            device=positions.device,
        )
        position = 48.0 * positions.unsqueeze(2)
        div_term = torch.exp(
            torch.arange(0, self.embed_time, 2, device=positions.device)
            * -(np.log(10.0) / self.embed_time)
        )
        encoding[:, :, 0::2] = torch.sin(position * div_term)
        encoding[:, :, 1::2] = torch.cos(position * div_term)
        return encoding

    def forward(self, x, time_steps):
        mask = x[:, :, self.dim:]
        mask = torch.cat((mask, mask), dim=2)
        if self.learn_emb:
            key = self.learn_time_embedding(time_steps)
            query = self.learn_time_embedding(self.query.unsqueeze(0))
        else:
            key = self.fixed_time_embedding(time_steps)
            query = self.fixed_time_embedding(self.query.unsqueeze(0))
        output = self.att(query, key, x, mask)
        output, _ = self.gru_rnn(output)
        return self.hiddens_to_z0(output)


class dec_mtan_rnn(nn.Module):
    def __init__(
        self, input_dim, query, latent_dim=2, nhidden=16,
        embed_time=16, num_heads=1, learn_emb=False,
    ):
        super(dec_mtan_rnn, self).__init__()
        self.embed_time = embed_time
        self.dim = input_dim
        self.nhidden = nhidden
        self.register_buffer("query", query)
        self.learn_emb = learn_emb
        self.att = multiTimeAttention(
            2 * nhidden, 2 * nhidden, embed_time, num_heads
        )
        self.gru_rnn = nn.GRU(
            latent_dim, nhidden, bidirectional=True, batch_first=True
        )
        self.z0_to_obs = nn.Sequential(
            nn.Linear(2 * nhidden, 50),
            nn.ReLU(),
            nn.Linear(50, input_dim),
        )
        if learn_emb:
            self.periodic = nn.Linear(1, embed_time - 1)
            self.linear = nn.Linear(1, 1)

    def learn_time_embedding(self, time_steps):
        time_steps = time_steps.unsqueeze(-1)
        return torch.cat(
            [self.linear(time_steps), torch.sin(self.periodic(time_steps))],
            dim=-1,
        )

    def fixed_time_embedding(self, positions):
        encoding = torch.zeros(
            positions.shape[0], positions.shape[1], self.embed_time,
            device=positions.device,
        )
        position = 48.0 * positions.unsqueeze(2)
        div_term = torch.exp(
            torch.arange(0, self.embed_time, 2, device=positions.device)
            * -(np.log(10.0) / self.embed_time)
        )
        encoding[:, :, 0::2] = torch.sin(position * div_term)
        encoding[:, :, 1::2] = torch.cos(position * div_term)
        return encoding

    def forward(self, z, time_steps):
        output, _ = self.gru_rnn(z)
        if self.learn_emb:
            query = self.learn_time_embedding(time_steps)
            key = self.learn_time_embedding(self.query.unsqueeze(0))
        else:
            query = self.fixed_time_embedding(time_steps)
            key = self.fixed_time_embedding(self.query.unsqueeze(0))
        output = self.att(query, key, output)
        return self.z0_to_obs(output)


# ============================================================
# Original mTAN utility functions from mTAN/src/utils.py.
# ============================================================
def log_normal_pdf(x, mean, logvar, mask):
    constant = torch.log(
        torch.tensor([2.0 * np.pi], dtype=torch.float32, device=x.device)
    )
    return (
        -0.5
        * (constant + logvar + (x - mean) ** 2.0 / torch.exp(logvar))
        * mask
    )


def normal_kl(mu1, lv1, mu2, lv2):
    v1 = torch.exp(lv1)
    v2 = torch.exp(lv2)
    lstd1 = lv1 / 2.0
    lstd2 = lv2 / 2.0
    return lstd2 - lstd1 + (
        (v1 + (mu1 - mu2) ** 2.0) / (2.0 * v2)
    ) - 0.5


def mean_squared_error(original, prediction, mask):
    error = (original - prediction) ** 2
    return (error * mask).sum() / mask.sum().clamp_min(1.0)


def subsample_timepoints(data, time_steps, mask, percentage_tp_to_sample=None):
    for index in range(data.size(0)):
        current_mask = mask[index].sum(-1).cpu()
        non_missing = np.where(current_mask > 0)[0]
        n_to_sample = max(
            1, int(len(non_missing) * percentage_tp_to_sample)
        )
        sampled = sorted(
            np.random.choice(non_missing, n_to_sample, replace=False)
        )
        set_to_zero = np.setdiff1d(non_missing, sampled)
        data[index, set_to_zero] = 0.0
        mask[index, set_to_zero] = 0.0
    return data, time_steps, mask


def compute_losses(
    dec_train_batch, qz0_mean, qz0_logvar, pred_x, device
):
    observed_data = dec_train_batch[:, :, :DIM]
    observed_mask = dec_train_batch[:, :, DIM:2 * DIM]
    noise_std = torch.zeros_like(pred_x, device=device) + cfg.std
    noise_logvar = 2.0 * torch.log(noise_std)
    logpx = log_normal_pdf(
        observed_data, pred_x, noise_logvar, observed_mask
    ).sum(-1).sum(-1)
    prior_mean = torch.zeros_like(qz0_mean, device=device)
    prior_logvar = torch.zeros_like(qz0_logvar, device=device)
    analytic_kl = normal_kl(
        qz0_mean, qz0_logvar, prior_mean, prior_logvar
    ).sum(-1).sum(-1)
    if cfg.norm:
        counts = observed_mask.sum(-1).sum(-1).clamp_min(1.0)
        logpx = logpx / counts
        analytic_kl = analytic_kl / counts
    return logpx, analytic_kl


def model_forward(rec, dec, batch, num_samples, device):
    batch_size = batch.shape[0]
    observed_data = batch[:, :, :DIM]
    observed_mask = batch[:, :, DIM:2 * DIM]
    observed_times = batch[:, :, -1]
    subsampled_data, subsampled_times, subsampled_mask = subsample_timepoints(
        observed_data.clone(),
        observed_times.clone(),
        observed_mask.clone(),
        cfg.sample_tp,
    )
    encoded = rec(
        torch.cat((subsampled_data, subsampled_mask), dim=2),
        subsampled_times,
    )
    mean = encoded[:, :, :cfg.latent_dim]
    logvar = encoded[:, :, cfg.latent_dim:]
    epsilon = torch.randn(
        num_samples, mean.shape[0], mean.shape[1], mean.shape[2],
        device=device,
    )
    latent = epsilon * torch.exp(0.5 * logvar) + mean
    latent = latent.view(-1, mean.shape[1], mean.shape[2])
    repeated_times = (
        observed_times[None, :, :]
        .repeat(num_samples, 1, 1)
        .view(-1, observed_times.shape[1])
    )
    prediction = dec(latent, repeated_times)
    prediction = prediction.view(
        num_samples, batch_size, prediction.shape[1], prediction.shape[2]
    )
    return prediction, mean, logvar



HOLDOUT_STRATEGIES = ("gap_stratified", "random", "pseudo_regime")  # v8-S6


def _object_span_days(object_id, index, span_days):
    """v8-S6: span lookup from an explicit argument or the OBJECT_SPAN_DAYS registry."""
    if span_days is not None:
        if isinstance(span_days, dict):
            value = span_days.get(str(object_id))
        else:
            value = span_days[index]
        if value is not None:
            return max(float(value), 1.0)
    value = OBJECT_SPAN_DAYS.get(str(object_id))
    if value is None:
        raise KeyError(
            f"pseudo_regime holdout needs the span (days) of object {object_id!r}: "
            "build the loader from MallornMTANDataset, call register_object_spans(frame), "
            "or pass span_days=..."
        )
    return float(value)


def _pseudo_regime_choice(positions, sample_times, span, rng):
    """v8-S6: hide ~eval_mask_fraction of the eligible points of one band.

    Eligible = interior real points whose previous and next same-band real
    observations span G = t_next - t_prev in [min_gap_days, max_gap_days]
    (inclusive, as in generate_pseudo_points). Never two consecutive points of
    the band are hidden, so G is always measured between real context points.
    """
    eligible_local = []
    for local_idx in range(1, len(positions) - 1):
        gap_days = float(
            sample_times[positions[local_idx + 1]] - sample_times[positions[local_idx - 1]]
        ) * span
        if cfg.min_gap_days <= gap_days <= cfg.max_gap_days:
            eligible_local.append(local_idx)
    if not eligible_local:
        return np.zeros(0, dtype=np.int64)
    n_target = max(1, int(round(len(eligible_local) * cfg.eval_mask_fraction)))
    chosen_local = set()
    for local_idx in rng.permutation(np.asarray(eligible_local, dtype=np.int64)):
        local_idx = int(local_idx)
        if (local_idx - 1) in chosen_local or (local_idx + 1) in chosen_local:
            continue
        chosen_local.add(local_idx)
        if len(chosen_local) >= n_target:
            break
    return np.asarray([positions[i] for i in sorted(chosen_local)], dtype=np.int64)


def make_fixed_interpolation_mask(batch, object_ids, seed_base=None, strategy=None, span_days=None):
    """Create a deterministic, gap-stratified real-observation holdout mask.

    ``seed_base`` lets Fix9 use independent fixed masks for Block 8 training and
    multi-mask validation without changing the scientific evaluation mask.

    v8-S6: ``strategy`` None -> cfg.eval_holdout_strategy; one of
    "gap_stratified" (fix9), "random" (fix9), "pseudo_regime" (v8). The
    per-object RNG seeding is the fix9 one for all strategies. pseudo_regime
    needs the object span in days (``span_days`` list aligned with object_ids /
    dict, else the OBJECT_SPAN_DAYS registry filled by MallornMTANDataset).
    """
    strategy = str(cfg.eval_holdout_strategy if strategy is None else strategy)
    if strategy not in HOLDOUT_STRATEGIES:
        raise ValueError(f"unknown holdout strategy {strategy!r}; expected {HOLDOUT_STRATEGIES}")
    observed_mask = batch[:, :, DIM:2 * DIM]
    times_np = batch[:, :, -1].detach().cpu().numpy()
    holdout_mask = torch.zeros_like(observed_mask)
    gap_bins = np.asarray(cfg.eval_gap_bins_norm[1:-1], dtype=np.float32)
    seed_base = int(cfg.eval_mask_seed if seed_base is None else seed_base)

    for sample_index, object_id in enumerate(object_ids):
        rng_seed = (
            seed_base + zlib.crc32(str(object_id).encode("utf-8"))
        ) % (2**32)
        rng = np.random.default_rng(rng_seed)
        sample_times = times_np[sample_index]
        span = (
            _object_span_days(object_id, sample_index, span_days)
            if strategy == "pseudo_regime" else None
        )

        for band_index in range(DIM):
            positions = torch.where(
                observed_mask[sample_index, :, band_index] > 0
            )[0].cpu().numpy()
            eligible = positions[1:-1]
            if len(eligible) == 0:
                continue

            if strategy == "pseudo_regime":  # v8-S6
                chosen = _pseudo_regime_choice(positions, sample_times, span, rng)
                if len(chosen):
                    holdout_mask[sample_index, chosen, band_index] = 1.0
                continue

            n_holdout = min(
                max(1, int(round(len(positions) * cfg.eval_mask_fraction))),
                len(eligible),
            )

            if strategy != "gap_stratified" or len(eligible) <= 2:
                chosen = rng.choice(eligible, size=n_holdout, replace=False)
            else:
                candidates = []
                for pos in eligible:
                    local_idx = int(np.where(positions == pos)[0][0])
                    left_pos = positions[local_idx - 1]
                    right_pos = positions[local_idx + 1]
                    gap_l = float(sample_times[pos] - sample_times[left_pos])
                    gap_r = float(sample_times[right_pos] - sample_times[pos])
                    gap_total = gap_l + gap_r
                    bin_id = int(np.digitize(gap_total, gap_bins, right=False))
                    candidates.append((int(pos), bin_id, gap_total))

                groups = {}
                for pos, bin_id, gap_total in candidates:
                    groups.setdefault(bin_id, []).append((pos, gap_total))

                ordered_bins = sorted(groups.keys())
                chosen_list = []
                if n_holdout < len(ordered_bins):
                    selected_bin_indices = np.linspace(
                        0, len(ordered_bins) - 1, n_holdout
                    ).round().astype(int)
                    selected_bins = [ordered_bins[i] for i in selected_bin_indices]
                    for bin_id in selected_bins:
                        pos = int(rng.choice([p for p, _ in groups[bin_id]]))
                        chosen_list.append(pos)
                else:
                    for bin_id in ordered_bins:
                        pos = int(rng.choice([p for p, _ in groups[bin_id]]))
                        chosen_list.append(pos)
                    remaining = [p for p, _, _ in candidates if p not in set(chosen_list)]
                    if len(chosen_list) < n_holdout and remaining:
                        extra = rng.choice(
                            remaining,
                            size=min(n_holdout - len(chosen_list), len(remaining)),
                            replace=False,
                        )
                        chosen_list.extend([int(x) for x in extra])
                chosen = np.asarray(chosen_list[:n_holdout], dtype=np.int64)

            holdout_mask[sample_index, chosen, band_index] = 1.0
    return holdout_mask

@torch.no_grad()
def predict_masked_mean(rec, dec, batch, holdout_mask):
    observed_data = batch[:, :, :DIM]
    observed_mask = batch[:, :, DIM:2 * DIM]
    observed_times = batch[:, :, -1]
    context_mask = observed_mask * (1.0 - holdout_mask)
    context_data = observed_data * context_mask
    encoded = rec(
        torch.cat((context_data, context_mask), dim=2),
        observed_times,
    )
    latent_mean = encoded[:, :, :cfg.latent_dim]
    return dec(latent_mean, observed_times)


@rng_isolated  # v8-S1
@torch.no_grad()
def evaluate_masked_interpolation(rec, dec, loader, device, seed_base=None, strategy=None):
    """Deterministic latent-mean evaluation on one fixed mask set.

    v8-S6: ``strategy`` is forwarded to make_fixed_interpolation_mask.
    """
    rec.eval()
    dec.eval()
    sq_error = 0.0
    abs_error = 0.0
    n_targets = 0.0
    band_sq_error = np.zeros(DIM, dtype=np.float64)
    band_abs_error = np.zeros(DIM, dtype=np.float64)
    band_targets = np.zeros(DIM, dtype=np.float64)
    for batch, object_ids in loader:
        batch = batch.to(device)
        truth = batch[:, :, :DIM]
        holdout = make_fixed_interpolation_mask(
            batch, object_ids, seed_base=seed_base, strategy=strategy
        )
        prediction = predict_masked_mean(rec, dec, batch, holdout)
        error = prediction - truth
        sq = error.square() * holdout
        ab = error.abs() * holdout
        sq_error += float(sq.sum().cpu())
        abs_error += float(ab.sum().cpu())
        n_targets += float(holdout.sum().cpu())
        band_sq_error += sq.sum(dim=(0, 1)).detach().cpu().numpy()
        band_abs_error += ab.sum(dim=(0, 1)).detach().cpu().numpy()
        band_targets += holdout.sum(dim=(0, 1)).detach().cpu().numpy()
    mse = sq_error / max(n_targets, 1.0)
    metrics = {
        "masked_mse": mse,
        "masked_rmse": math.sqrt(mse),
        "masked_mae": abs_error / max(n_targets, 1.0),
        "n_masked": int(n_targets),
    }
    for band_index, band in enumerate(BANDS):
        denom = max(float(band_targets[band_index]), 1.0)
        metrics[f"band_{band}_mse"] = float(band_sq_error[band_index] / denom)
        metrics[f"band_{band}_mae"] = float(band_abs_error[band_index] / denom)
        metrics[f"band_{band}_n"] = int(band_targets[band_index])
    return metrics


@torch.no_grad()
def evaluate_masked_interpolation_multi(rec, dec, loader, device, seed_bases=None, strategy=None):
    """Average deterministic imputation metrics over independent fixed masks.

    v8-S2: default seed_bases = block8_validation_mask_seeds() (= cfg.selection_mask_seeds
    unless legacy, where fix9 used block8_fix9_validation_mask_seeds).
    """
    seed_bases = tuple(seed_bases or block8_validation_mask_seeds())
    reports = [
        evaluate_masked_interpolation(
            rec, dec, loader, device, seed_base=int(seed_base), strategy=strategy
        )
        for seed_base in seed_bases
    ]
    mean_keys = [
        "masked_mse", "masked_mae",
        *[f"band_{band}_mse" for band in BANDS],
        *[f"band_{band}_mae" for band in BANDS],
    ]
    combined = {
        key: float(np.mean([report[key] for report in reports]))
        for key in mean_keys
    }
    combined["masked_rmse"] = math.sqrt(combined["masked_mse"])
    combined["n_masked"] = int(sum(report["n_masked"] for report in reports))
    combined["mask_seed_count"] = int(len(seed_bases))
    for band in BANDS:
        combined[f"band_{band}_n"] = int(
            sum(report[f"band_{band}_n"] for report in reports)
        )
    return combined

def block8_validation_mask_seeds():
    """v8-S2: validation masks for Block 8 acceptance (selection masks in v8)."""
    if cfg.block8_use_selection_masks:
        return tuple(int(x) for x in cfg.selection_mask_seeds)
    return tuple(int(x) for x in cfg.block8_fix9_validation_mask_seeds)


def pretrain_selection_mask_seeds():
    """v8-S2: masks used by train_imputer_phase for best-iteration selection.

    v8: cfg.selection_mask_seeds (mean MSE over masks); fix9: the single
    reporting mask cfg.eval_mask_seed.
    """
    if cfg.use_selection_masks_for_pretrain:
        return tuple(int(x) for x in cfg.selection_mask_seeds)
    return (int(cfg.eval_mask_seed),)


@torch.no_grad()
def evaluate_selection_metrics(rec, dec, loader, device, seed_bases=None, strategy=None):
    """v8-S2: selection metric = mean deterministic latent-mean masked MSE over the
    selection masks (lower is better). Single mask -> identical to fix9's
    evaluate_masked_interpolation (plus mask_seed_count=1)."""
    seed_bases = tuple(seed_bases or pretrain_selection_mask_seeds())
    if len(seed_bases) == 1:
        metrics = evaluate_masked_interpolation(
            rec, dec, loader, device, seed_base=int(seed_bases[0]), strategy=strategy
        )
        metrics["mask_seed_count"] = 1
        return metrics
    return evaluate_masked_interpolation_multi(
        rec, dec, loader, device, seed_bases=seed_bases, strategy=strategy
    )


def selection_metric_fields(selection_metrics):
    """v8-S2: row fields for EM selection: sel_val_mse and neg_sel_val_mse."""
    mse = float(selection_metrics["masked_mse"])
    return {
        "sel_val_mse": mse,
        "sel_val_mae": float(selection_metrics.get("masked_mae", np.nan)),
        "neg_sel_val_mse": -mse,
    }


@rng_isolated  # v8-S1
@torch.no_grad()
def evaluate_imputation_holdout_detailed(
    rec,
    dec,
    loader,
    device,
    num_samples=None,
    save_path=None,
    desc="Detailed gap-aware imputation holdout",
    seed_base=None,
    strategy=None,
    mc_tag="holdout",
):
    """Detailed imputation-first, gap-aware evaluation.

    Main idea:
    1) hide real observations,
    2) reconstruct the hidden values with MC latent samples,
    3) compare prediction vs truth,
    4) measure uncertainty calibration,
    5) record same-band and all-band temporal gaps.

    For Mallorn/LSST, same-band gap is crucial: a g-band point hidden inside a
    long g-band gap is a harder imputation problem even if another passband has
    a nearby observation.

    v8-S6: ``seed_base`` (None -> cfg.eval_mask_seed, the reporting mask) and
    ``strategy`` (None -> cfg.eval_holdout_strategy) select the holdout mask;
    the output gains a ``holdout_strategy`` column.
    v8-S1: with cfg.deterministic_mc_eval the latent MC noise of each object is
    drawn from stable_seed(cfg.mc_eval_seed, f"{mc_tag}:{object_id}") so repeated
    calls return identical DataFrames (global RNG untouched).
    """
    rec.eval()
    dec.eval()
    num_samples = int(num_samples or cfg.imputation_eval_samples)
    strategy = str(cfg.eval_holdout_strategy if strategy is None else strategy)
    records = []

    for batch, object_ids in tqdm(loader, desc=desc):
        batch = batch.to(device)
        truth = batch[:, :, :DIM]
        observed_mask = batch[:, :, DIM:2 * DIM]
        times = batch[:, :, -1]

        holdout = make_fixed_interpolation_mask(
            batch, object_ids, seed_base=seed_base, strategy=strategy
        )
        context_mask = observed_mask * (1.0 - holdout)
        context_data = truth * context_mask

        encoded = rec(
            torch.cat((context_data, context_mask), dim=2),
            times,
        )
        mean = encoded[:, :, :cfg.latent_dim]
        logvar = encoded[:, :, cfg.latent_dim:].clamp(-8.0, 4.0)

        preds = []
        if cfg.deterministic_mc_eval:  # v8-S1
            noise = latent_mc_noise(
                object_ids, num_samples, mean.shape[1:], mc_tag, mean.device, mean.dtype
            )
            for sample_index in range(num_samples):
                latent = mean + noise[sample_index] * torch.exp(0.5 * logvar)
                preds.append(dec(latent, times))
        else:
            for _ in range(num_samples):
                eps = torch.randn_like(mean)
                latent = mean + eps * torch.exp(0.5 * logvar)
                preds.append(dec(latent, times))

        preds = torch.stack(preds, dim=0)
        pred_mean = preds.mean(dim=0)
        pred_var = preds.var(dim=0, unbiased=False).clamp_min(1e-6)
        pred_std = torch.sqrt(pred_var)

        abs_error = (pred_mean - truth).abs()
        sq_error = (pred_mean - truth).square()
        nll = 0.5 * (
            torch.log(2.0 * torch.tensor(np.pi, device=device) * pred_var)
            + sq_error / pred_var
        )

        for b in range(batch.shape[0]):
            object_id = object_ids[b]
            held_positions = torch.where(holdout[b] > 0)
            if held_positions[0].numel() == 0:
                continue

            sample_times = times[b].detach().cpu().numpy()
            all_context_idx = torch.where(context_mask[b].sum(dim=-1) > 0)[0]
            all_context_times = times[b, all_context_idx].detach().cpu().numpy()

            for t_idx, band_idx in zip(
                held_positions[0].detach().cpu().numpy(),
                held_positions[1].detach().cpu().numpy(),
            ):
                current_time = float(sample_times[int(t_idx)])
                band_idx = int(band_idx)

                # All-band gap: nearest context observation in any passband.
                left_all = all_context_times[all_context_times < current_time]
                right_all = all_context_times[all_context_times > current_time]
                all_gap_l = float(current_time - left_all.max()) if len(left_all) else np.nan
                all_gap_r = float(right_all.min() - current_time) if len(right_all) else np.nan
                all_gap_min = np.nanmin([all_gap_l, all_gap_r]) if (np.isfinite(all_gap_l) or np.isfinite(all_gap_r)) else np.nan
                all_gap_total = all_gap_l + all_gap_r if np.isfinite(all_gap_l) and np.isfinite(all_gap_r) else np.nan

                # Same-band gap: nearest context observation in the same passband.
                same_context_idx = torch.where(context_mask[b, :, band_idx] > 0)[0]
                same_context_times = times[b, same_context_idx].detach().cpu().numpy()
                left_same = same_context_times[same_context_times < current_time]
                right_same = same_context_times[same_context_times > current_time]
                same_gap_l = float(current_time - left_same.max()) if len(left_same) else np.nan
                same_gap_r = float(right_same.min() - current_time) if len(right_same) else np.nan
                same_gap_min = np.nanmin([same_gap_l, same_gap_r]) if (np.isfinite(same_gap_l) or np.isfinite(same_gap_r)) else np.nan
                same_gap_total = same_gap_l + same_gap_r if np.isfinite(same_gap_l) and np.isfinite(same_gap_r) else np.nan

                y_true = float(truth[b, t_idx, band_idx].detach().cpu())
                y_pred = float(pred_mean[b, t_idx, band_idx].detach().cpu())
                y_std = float(pred_std[b, t_idx, band_idx].detach().cpu())
                y_var = float(pred_var[b, t_idx, band_idx].detach().cpu())
                ae = float(abs_error[b, t_idx, band_idx].detach().cpu())
                se = float(sq_error[b, t_idx, band_idx].detach().cpu())
                point_nll = float(nll[b, t_idx, band_idx].detach().cpu())
                z_score = (y_true - y_pred) / max(y_std, 1e-6)

                records.append(
                    {
                        "object_id": str(object_id),
                        "time_norm": current_time,
                        "passband": BANDS[band_idx],
                        "truth": y_true,
                        "pred_mean": y_pred,
                        "pred_std": y_std,
                        "pred_var": y_var,
                        "abs_error": ae,
                        "squared_error": se,
                        "nll": point_nll,
                        "z_score": z_score,
                        "covered_1sigma": int(abs(z_score) <= 1.0),
                        "covered_2sigma": int(abs(z_score) <= 2.0),
                        # Backward-compatible gap columns now refer to same-band gap.
                        "gap_l_norm": same_gap_l,
                        "gap_r_norm": same_gap_r,
                        "gap_min_norm": same_gap_min,
                        "gap_total_norm": same_gap_total,
                        "same_band_gap_l_norm": same_gap_l,
                        "same_band_gap_r_norm": same_gap_r,
                        "same_band_gap_min_norm": same_gap_min,
                        "same_band_gap_total_norm": same_gap_total,
                        "all_band_gap_l_norm": all_gap_l,
                        "all_band_gap_r_norm": all_gap_r,
                        "all_band_gap_min_norm": all_gap_min,
                        "all_band_gap_total_norm": all_gap_total,
                        "holdout_strategy": strategy,  # v8-S6
                    }
                )

    result = pd.DataFrame(records)
    if save_path is not None:
        result.to_csv(save_path, index=False)
    return result


def summarize_imputation_quality(df, prefix="val"):
    """Summarize imputation correctness, calibration, and gap-awareness."""
    empty = {
        f"{prefix}_impute_mae": np.nan,
        f"{prefix}_impute_rmse": np.nan,
        f"{prefix}_impute_mse": np.nan,
        f"{prefix}_impute_nll": np.nan,
        f"{prefix}_coverage_1sigma": np.nan,
        f"{prefix}_coverage_2sigma": np.nan,
        f"{prefix}_calibration_error": np.nan,
        f"{prefix}_error_uncertainty_corr": np.nan,
        f"{prefix}_same_gap_error_corr": np.nan,
        f"{prefix}_same_gap_uncertainty_corr": np.nan,
        f"{prefix}_all_gap_error_corr": np.nan,
        f"{prefix}_all_gap_uncertainty_corr": np.nan,
        f"{prefix}_imputation_score": np.nan,
        f"{prefix}_n_holdout_points": 0,
    }
    if df is None or df.empty:
        return empty

    work = df.replace([np.inf, -np.inf], np.nan).copy()
    mse = float(work["squared_error"].mean())
    rmse = float(np.sqrt(mse))
    mae = float(work["abs_error"].mean())
    nll = float(work["nll"].dropna().mean())
    coverage_1 = float(work["covered_1sigma"].mean())
    coverage_2 = float(work["covered_2sigma"].mean())
    calibration_error = abs(coverage_1 - 0.68) + abs(coverage_2 - 0.95)

    def safe_corr(a, b):
        tmp = pd.DataFrame({"a": a, "b": b}).replace([np.inf, -np.inf], np.nan).dropna()
        if len(tmp) < 3 or tmp["a"].std() <= 0 or tmp["b"].std() <= 0:
            return np.nan
        return float(tmp["a"].corr(tmp["b"]))

    error_uncertainty_corr = safe_corr(work["pred_std"], work["abs_error"])
    same_gap_col = "same_band_gap_total_norm" if "same_band_gap_total_norm" in work.columns else "gap_total_norm"
    all_gap_col = "all_band_gap_total_norm" if "all_band_gap_total_norm" in work.columns else "gap_total_norm"
    same_gap_error_corr = safe_corr(work[same_gap_col], work["abs_error"]) if same_gap_col in work.columns else np.nan
    same_gap_uncertainty_corr = safe_corr(work[same_gap_col], work["pred_std"]) if same_gap_col in work.columns else np.nan
    all_gap_error_corr = safe_corr(work[all_gap_col], work["abs_error"]) if all_gap_col in work.columns else np.nan
    all_gap_uncertainty_corr = safe_corr(work[all_gap_col], work["pred_std"]) if all_gap_col in work.columns else np.nan

    # Lower is better. The score rewards low error, calibrated uncertainty,
    # positive error-uncertainty correlation, and positive gap-uncertainty relation.
    corr_penalty = 0.0 if np.isfinite(error_uncertainty_corr) and error_uncertainty_corr > 0 else cfg.imputation_score_corr_weight
    gap_penalty = 0.0 if np.isfinite(same_gap_uncertainty_corr) and same_gap_uncertainty_corr > 0 else cfg.imputation_score_gap_weight
    imputation_score = (
        rmse
        + cfg.imputation_score_calibration_weight * calibration_error
        + cfg.imputation_score_nll_weight * max(nll, 0.0)
        + corr_penalty
        + gap_penalty
    )

    return {
        f"{prefix}_impute_mae": mae,
        f"{prefix}_impute_rmse": rmse,
        f"{prefix}_impute_mse": mse,
        f"{prefix}_impute_nll": nll,
        f"{prefix}_coverage_1sigma": coverage_1,
        f"{prefix}_coverage_2sigma": coverage_2,
        f"{prefix}_calibration_error": calibration_error,
        f"{prefix}_error_uncertainty_corr": error_uncertainty_corr,
        f"{prefix}_same_gap_error_corr": same_gap_error_corr,
        f"{prefix}_same_gap_uncertainty_corr": same_gap_uncertainty_corr,
        f"{prefix}_all_gap_error_corr": all_gap_error_corr,
        f"{prefix}_all_gap_uncertainty_corr": all_gap_uncertainty_corr,
        f"{prefix}_imputation_score": float(imputation_score),
        f"{prefix}_n_holdout_points": int(len(work)),
    }


def _prefixed(name):
    """v8-S12: prepend cfg.file_prefix unless the name already carries it."""
    name = str(name)
    return name if name.startswith(cfg.file_prefix) else f"{cfg.file_prefix}{name}"


def grouped_imputation_report(df, save_prefix, save=True):
    """Create passband, same-band gap, and all-band gap reports.

    The same-band gap report is the most important one for Mallorn because each
    passband is sampled irregularly and differently.

    v8-S12: files go to cfg.work_dir/<cfg.file_prefix><save_prefix>_*.csv
    (prefix added if missing); save=False only returns the tables.
    """
    if df is None or df.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    work = df.replace([np.inf, -np.inf], np.nan).copy()

    def rmse_agg(x):
        return float(np.sqrt(np.mean(x)))

    has_raw_flux = {"abs_error_raw_flux", "squared_error_raw_flux", "pred_std_raw_flux", "pred_var_raw_flux"}.issubset(work.columns)

    def agg_table(group_col):
        table = (
            work.groupby(group_col, observed=False)
            .agg(
                mae_norm=("abs_error", "mean"),
                rmse_norm=("squared_error", rmse_agg),
                nll=("nll", "mean"),
                pred_std_norm_mean=("pred_std", "mean"),
                pred_var_norm_mean=("pred_var", "mean"),
                coverage_1sigma=("covered_1sigma", "mean"),
                coverage_2sigma=("covered_2sigma", "mean"),
                n=("abs_error", "size"),
            )
            .reset_index()
        )
        # Backward-compatible names plus explicit normalized names.
        table["mae"] = table["mae_norm"]
        table["rmse"] = table["rmse_norm"]
        table["pred_std_mean"] = table["pred_std_norm_mean"]
        table["pred_var_mean"] = table["pred_var_norm_mean"]
        if has_raw_flux:
            raw = (
                work.groupby(group_col, observed=False)
                .agg(
                    mae_raw_flux=("abs_error_raw_flux", "mean"),
                    rmse_raw_flux=("squared_error_raw_flux", rmse_agg),
                    pred_std_raw_flux_mean=("pred_std_raw_flux", "mean"),
                    pred_var_raw_flux_mean=("pred_var_raw_flux", "mean"),
                )
                .reset_index()
            )
            table = table.merge(raw, on=group_col, how="left")
        return table

    by_band = agg_table("passband")

    gap_bins = list(cfg.eval_gap_bins_norm)
    gap_labels = ["very_short", "short", "medium", "long"]

    # Same-band gap bins: primary report.
    same_col = "same_band_gap_total_norm" if "same_band_gap_total_norm" in work.columns else "gap_total_norm"
    work["same_band_gap_bin"] = pd.cut(
        work[same_col],
        bins=gap_bins,
        labels=gap_labels,
        include_lowest=True,
    )
    by_same_gap = agg_table("same_band_gap_bin")

    # All-band gap bins: useful secondary diagnostic.
    all_col = "all_band_gap_total_norm" if "all_band_gap_total_norm" in work.columns else same_col
    work["all_band_gap_bin"] = pd.cut(
        work[all_col],
        bins=gap_bins,
        labels=gap_labels,
        include_lowest=True,
    )
    by_all_gap = agg_table("all_band_gap_bin")

    # Joint band x same-gap report helps reveal which filters break in long gaps.
    by_band_same_gap = (
        work.groupby(["passband", "same_band_gap_bin"], observed=False)
        .agg(
            mae_norm=("abs_error", "mean"),
            rmse_norm=("squared_error", rmse_agg),
            nll=("nll", "mean"),
            pred_std_norm_mean=("pred_std", "mean"),
            coverage_1sigma=("covered_1sigma", "mean"),
            coverage_2sigma=("covered_2sigma", "mean"),
            n=("abs_error", "size"),
        )
        .reset_index()
    )
    by_band_same_gap["mae"] = by_band_same_gap["mae_norm"]
    by_band_same_gap["rmse"] = by_band_same_gap["rmse_norm"]
    by_band_same_gap["pred_std_mean"] = by_band_same_gap["pred_std_norm_mean"]
    if has_raw_flux:
        raw_band_gap = (
            work.groupby(["passband", "same_band_gap_bin"], observed=False)
            .agg(
                mae_raw_flux=("abs_error_raw_flux", "mean"),
                rmse_raw_flux=("squared_error_raw_flux", rmse_agg),
                pred_std_raw_flux_mean=("pred_std_raw_flux", "mean"),
            )
            .reset_index()
        )
        by_band_same_gap = by_band_same_gap.merge(raw_band_gap, on=["passband", "same_band_gap_bin"], how="left")

    if not save:
        return by_band, by_same_gap, by_all_gap
    save_prefix = _prefixed(save_prefix)  # v8-S12
    by_band.to_csv(Path(cfg.work_dir) / f"{save_prefix}_by_band.csv", index=False)
    # Backward-compatible name plus explicit names.
    by_same_gap.to_csv(Path(cfg.work_dir) / f"{save_prefix}_by_gap.csv", index=False)
    by_same_gap.to_csv(Path(cfg.work_dir) / f"{save_prefix}_by_same_band_gap.csv", index=False)
    by_all_gap.to_csv(Path(cfg.work_dir) / f"{save_prefix}_by_all_band_gap.csv", index=False)
    by_band_same_gap.to_csv(Path(cfg.work_dir) / f"{save_prefix}_by_band_same_gap.csv", index=False)

    return by_band, by_same_gap, by_all_gap


def _imputation_nll_np(abs_error, sigma):
    sigma = np.asarray(sigma, dtype=np.float64)
    abs_error = np.asarray(abs_error, dtype=np.float64)
    sigma = np.maximum(sigma, 1e-6)
    return 0.5 * (np.log(2.0 * np.pi * sigma ** 2) + (abs_error ** 2) / (sigma ** 2))


def _calibration_objective(abs_error, raw_std, gap_total, scale, floor, gap_gamma):
    raw_std = np.asarray(raw_std, dtype=np.float64)
    abs_error = np.asarray(abs_error, dtype=np.float64)
    gap_total = np.nan_to_num(np.asarray(gap_total, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    sigma = np.sqrt((scale * np.maximum(raw_std, 1e-6)) ** 2 + floor ** 2 + gap_gamma * np.maximum(gap_total, 0.0))
    z = abs_error / np.maximum(sigma, 1e-6)
    cov1 = float(np.mean(z <= 1.0))
    cov2 = float(np.mean(z <= 2.0))
    cal_error = abs(cov1 - 0.68) + abs(cov2 - 0.95)
    nll = float(np.mean(_imputation_nll_np(abs_error, sigma)))
    if np.std(sigma) > 0 and np.std(abs_error) > 0:
        corr = float(np.corrcoef(sigma, abs_error)[0, 1])
    else:
        corr = np.nan
    corr_penalty = 0.0 if np.isfinite(corr) and corr > 0 else cfg.imputation_calibration_corr_weight
    objective = (
        cfg.imputation_calibration_error_weight * cal_error
        + cfg.imputation_calibration_nll_weight * max(nll, 0.0)
        + corr_penalty
    )
    return objective, cov1, cov2, nll, corr


def fit_imputation_uncertainty_calibrator(df):
    """Fit post-hoc uncertainty calibration on validation holdout predictions.

    This does not change pred_mean. It only rescales pred_std so the empirical
    1-sigma/2-sigma coverage becomes closer to 68%/95%. Calibration is fit per
    passband, with a global fallback when a band has too few holdout points.
    The calibrated variance is:

        sigma_cal^2 = (scale_band * sigma_raw)^2
                      + floor_band^2
                      + gap_gamma_band * same_band_gap_total_norm

    This directly addresses the Mallorn issue: long same-band gaps should have
    larger uncertainty.
    """
    if df is None or df.empty:
        return pd.DataFrame()

    work = df.replace([np.inf, -np.inf], np.nan).copy()
    gap_col = "same_band_gap_total_norm" if "same_band_gap_total_norm" in work.columns else "gap_total_norm"
    required = ["passband", "abs_error", "pred_std", gap_col]
    work = work.dropna(subset=["passband", "abs_error", "pred_std"])
    if work.empty:
        return pd.DataFrame()

    def fit_subset(subset, passband_name):
        abs_error = subset["abs_error"].to_numpy(np.float64)
        raw_std = subset["pred_std"].to_numpy(np.float64)
        gap_total = subset[gap_col].fillna(0.0).to_numpy(np.float64)
        best = None
        for scale in cfg.imputation_calibration_scales:
            for floor in cfg.imputation_calibration_floors:
                for gap_gamma in cfg.imputation_calibration_gap_gammas:
                    obj, cov1, cov2, nll, corr = _calibration_objective(
                        abs_error, raw_std, gap_total, float(scale), float(floor), float(gap_gamma)
                    )
                    row = {
                        "passband": passband_name,
                        "scale": float(scale),
                        "floor": float(floor),
                        "gap_gamma": float(gap_gamma),
                        "objective": float(obj),
                        "coverage_1sigma": cov1,
                        "coverage_2sigma": cov2,
                        "nll": nll,
                        "error_uncertainty_corr": corr,
                        "n": int(len(subset)),
                    }
                    if best is None or row["objective"] < best["objective"]:
                        best = row
        return best

    rows = []
    global_row = fit_subset(work, "__global__")
    rows.append(global_row)
    for band in BANDS:
        subset = work[work["passband"] == band]
        if len(subset) >= cfg.imputation_calibration_min_points_per_band:
            rows.append(fit_subset(subset, band))
        else:
            fallback = dict(global_row)
            fallback["passband"] = band
            fallback["n"] = int(len(subset))
            fallback["used_global_fallback"] = True
            rows.append(fallback)
    out = pd.DataFrame(rows)
    if "used_global_fallback" not in out.columns:
        out["used_global_fallback"] = False
    out["used_global_fallback"] = out["used_global_fallback"].fillna(False)
    return out


def apply_imputation_uncertainty_calibration(df, calibrator):
    """Apply calibrated pred_std/pred_var/NLL/coverage to a holdout DataFrame."""
    if df is None or df.empty or calibrator is None or calibrator.empty:
        return df
    work = df.replace([np.inf, -np.inf], np.nan).copy()
    gap_col = "same_band_gap_total_norm" if "same_band_gap_total_norm" in work.columns else "gap_total_norm"

    # Preserve raw uncertainty columns before overwriting calibrated ones.
    for col in ["pred_std", "pred_var", "nll", "z_score", "covered_1sigma", "covered_2sigma"]:
        raw_col = f"raw_{col}"
        if col in work.columns and raw_col not in work.columns:
            work[raw_col] = work[col]

    cal_map = {str(row["passband"]): row for _, row in calibrator.iterrows()}
    global_row = cal_map.get("__global__")
    new_std = []
    scales = []
    floors = []
    gammas = []
    for _, row in work.iterrows():
        band = str(row.get("passband", ""))
        cal = cal_map.get(band, global_row)
        if cal is None:
            scale, floor, gap_gamma = 1.0, 0.0, 0.0
        else:
            scale = float(cal["scale"])
            floor = float(cal["floor"])
            gap_gamma = float(cal["gap_gamma"])
        raw_std = float(row.get("raw_pred_std", row.get("pred_std", 0.0)))
        gap_total = row.get(gap_col, 0.0)
        if not np.isfinite(gap_total):
            gap_total = 0.0
        sigma = math.sqrt((scale * max(raw_std, 1e-6)) ** 2 + floor ** 2 + gap_gamma * max(float(gap_total), 0.0))
        new_std.append(sigma)
        scales.append(scale)
        floors.append(floor)
        gammas.append(gap_gamma)

    work["calibration_scale"] = scales
    work["calibration_floor"] = floors
    work["calibration_gap_gamma"] = gammas
    work["pred_std"] = np.asarray(new_std, dtype=np.float64)
    work["pred_var"] = work["pred_std"] ** 2
    err = work["truth"] - work["pred_mean"]
    work["z_score"] = err / work["pred_std"].clip(lower=1e-6)
    work["covered_1sigma"] = (work["z_score"].abs() <= 1.0).astype(int)
    work["covered_2sigma"] = (work["z_score"].abs() <= 2.0).astype(int)
    work["nll"] = _imputation_nll_np(work["abs_error"].to_numpy(), work["pred_std"].to_numpy())
    return work


def calibrate_and_save_imputation_holdout(raw_df, prefix, calibrator=None, save_csv=None):
    """Fit/apply calibration on validation holdout and save raw+calibrated reports.

    v8-S2: pass ``calibrator`` (fit elsewhere, e.g. on the selection mask via
    fit_calibrator_on_selection_mask) to APPLY it instead of fitting on raw_df
    (fix9 fit and applied on the same reporting-mask predictions).
    v8-S12: per-point prediction CSVs are written only when ``save_csv`` is True
    (None -> cfg.save_debug_csv); the small calibrator CSV is written when fitted.
    """
    save_csv = cfg.save_debug_csv if save_csv is None else bool(save_csv)
    prefix = _prefixed(prefix)
    if raw_df is not None and not raw_df.empty:
        raw_df = add_holdout_raw_flux_columns(raw_df, band_scaler)
    if raw_df is None or raw_df.empty or not cfg.use_imputation_uncertainty_calibration:
        if save_csv and raw_df is not None:
            raw_df.to_csv(Path(cfg.work_dir) / f"{prefix}_holdout_predictions.csv", index=False)
        return raw_df, pd.DataFrame()
    if calibrator is None or calibrator.empty:
        calibrator = fit_imputation_uncertainty_calibrator(raw_df)
        calibrator.to_csv(Path(cfg.work_dir) / f"{prefix}_uncertainty_calibrator.csv", index=False)
    calibrated = apply_imputation_uncertainty_calibration(raw_df, calibrator)
    calibrated = add_holdout_raw_flux_columns(calibrated, band_scaler)
    if save_csv:
        raw_df.to_csv(Path(cfg.work_dir) / f"{prefix}_holdout_predictions_raw.csv", index=False)
        calibrated.to_csv(Path(cfg.work_dir) / f"{prefix}_holdout_predictions.csv", index=False)
    return calibrated, calibrator


def fit_calibrator_on_selection_mask(
    rec, dec, val_loader, device, strategy=None, num_samples=None, set_current=True,
):
    """v8-S2/S3: fit the uncertainty calibrator on VALIDATION holdout predictions
    built with selection mask cfg.selection_mask_seeds[0] (fix9/legacy: the
    reporting mask cfg.eval_mask_seed) and, by default, register it as the
    current calibrator used by generate_pseudo_points.

    Returns (calibrator DataFrame, raw holdout DataFrame used for the fit).
    """
    seed = (
        int(cfg.selection_mask_seeds[0])
        if cfg.calibrator_fit_on_selection_mask
        else int(cfg.eval_mask_seed)
    )
    raw = evaluate_imputation_holdout_detailed(
        rec, dec, val_loader, device,
        num_samples=num_samples or cfg.imputation_eval_samples,
        desc="Calibrator-fit validation holdout",
        seed_base=seed, strategy=strategy, mc_tag="calibfit",
    )
    calibrator = fit_imputation_uncertainty_calibrator(raw)
    if set_current:
        set_current_calibrator(calibrator)
    return calibrator, raw


@torch.no_grad()
def encode_object(rec, rows, device):
    rows = rows.sort_values("mjd").reset_index(drop=True)
    if len(rows) > cfg.max_seq_len:
        keep = np.linspace(0, len(rows) - 1, cfg.max_seq_len).round().astype(int)
        rows = rows.iloc[keep].reset_index(drop=True)
    mjd = rows["mjd"].to_numpy(np.float32)
    t0 = float(mjd.min())
    span = max(float(mjd.max() - t0), 1.0)
    times = torch.tensor(
        ((mjd - t0) / span)[None, :],
        dtype=torch.float32,
        device=device,
    )
    band_idx = rows["passband"].map(BAND2IDX).to_numpy(np.int64)
    values = np.zeros((1, len(rows), DIM), dtype=np.float32)
    masks = np.zeros_like(values)
    values[0, np.arange(len(rows)), band_idx] = rows["flux_norm"].to_numpy(
        np.float32
    )
    masks[0, np.arange(len(rows)), band_idx] = 1.0
    encoded = rec(
        torch.cat(
            [
                torch.from_numpy(values).to(device),
                torch.from_numpy(masks).to(device),
            ],
            dim=2,
        ),
        times,
    )
    mean = encoded[:, :, :cfg.latent_dim]
    logvar = encoded[:, :, cfg.latent_dim:].clamp(-8.0, 4.0)
    return rows, mean, logvar, t0, span


@rng_isolated  # v8-S1
@torch.no_grad()
def generate_pseudo_points(rec, dec, frame, object_ids, device, desc, mc_tag="pseudo", calibrator=None):
    """MC pseudo points at the midpoint of same-band gaps in [min_gap_days, max_gap_days].

    v8-S1: deterministic per-object latent MC noise (tag f"{mc_tag}:{object_id}").
    v8-S3: columns ``pred_var_raw`` (MC variance, fix9 ``pred_var``) and
    ``pred_var`` = calibrated variance from ``calibrator`` (None ->
    get_current_calibrator()) using the calibrator's gap feature
    ``same_band_gap_total_norm`` = (right - left) / span, span = max(mjd range, 1)
    of the encoded object (identical to the holdout definition, where left/right
    are the nearest same-band context observations). ``flux_err_norm`` =
    sqrt(pred_var). Also ``pred_std_raw``, ``pred_std_calibrated`` and the boolean
    ``variance_calibrated``. With cfg.use_calibrated_pseudo_variance False or no
    calibrator, pred_var = pred_var_raw (fix9; warning when the flag is on).
    """
    global _CALIBRATOR_WARNED
    rec.eval()
    dec.eval()
    use_calibration = bool(cfg.use_calibrated_pseudo_variance)
    if use_calibration:
        calibrator = get_current_calibrator() if calibrator is None else calibrator
        if calibrator is None or (hasattr(calibrator, "empty") and calibrator.empty):
            if not _CALIBRATOR_WARNED:
                warnings.warn(
                    "generate_pseudo_points: use_calibrated_pseudo_variance=True but no "
                    "calibrator has been fit; falling back to raw MC variance."
                )
                _CALIBRATOR_WARNED = True
            use_calibration = False
    wanted = set(map(str, object_ids))
    groups = frame[frame["object_id"].isin(wanted)].groupby(
        "object_id", sort=False
    )
    records = []
    for object_id, original_rows in tqdm(groups, desc=desc):
        if len(original_rows) < 3:
            continue
        rows, mean, logvar, t0, span = encode_object(
            rec, original_rows, device
        )
        queries = []
        for band_index, band in enumerate(BANDS):
            band_times = (
                original_rows.loc[
                    original_rows["passband"] == band, "mjd"
                ]
                .sort_values()
                .to_numpy(np.float32)
            )
            for left, right in zip(band_times[:-1], band_times[1:]):
                gap = float(right - left)
                if gap < cfg.min_gap_days or gap > cfg.max_gap_days:
                    continue
                query_times = np.linspace(
                    left,
                    right,
                    cfg.pseudo_points_per_gap + 2,
                    dtype=np.float32,
                )[1:-1]
                queries.extend(
                    (float(t), band_index, float(left), float(right))
                    for t in query_times
                )
        if not queries:
            continue
        if len(queries) > cfg.pseudo_max_per_object:
            keep = np.linspace(
                0, len(queries) - 1, cfg.pseudo_max_per_object
            ).round().astype(int)
            queries = [queries[index] for index in keep]

        query_mjd = np.asarray([item[0] for item in queries], np.float32)
        query_norm = torch.tensor(
            ((query_mjd - t0) / span)[None, :],
            dtype=torch.float32,
            device=device,
        )
        samples = []
        if cfg.deterministic_mc_eval:  # v8-S1
            noise = latent_mc_noise(
                [object_id], cfg.pseudo_mc_samples, mean.shape[1:], mc_tag,
                mean.device, mean.dtype,
            )[:, 0]
            for sample_index in range(cfg.pseudo_mc_samples):
                latent = mean + noise[sample_index:sample_index + 1] * torch.exp(0.5 * logvar)
                samples.append(dec(latent, query_norm)[0])
        else:
            for _ in range(cfg.pseudo_mc_samples):
                epsilon = torch.randn_like(mean)
                latent = mean + epsilon * torch.exp(0.5 * logvar)
                samples.append(dec(latent, query_norm)[0])
        stacked = torch.stack(samples, dim=0)
        pred_mean = stacked.mean(dim=0).cpu().numpy()
        pred_var = stacked.var(dim=0, unbiased=False).clamp_min(1e-6).cpu().numpy()

        for index, (mjd, band_index, left, right) in enumerate(queries):
            band = BANDS[band_index]
            variance_raw = float(pred_var[index, band_index])
            # v8-S3: same-band gap feature of the calibrator, in normalised time.
            gap_total_norm = float(right - left) / float(span)
            if use_calibration:
                variance = float(
                    calibrated_variance(variance_raw, band, gap_total_norm, calibrator)
                )
            else:
                variance = variance_raw
            records.append(
                {
                    "object_id": str(object_id),
                    "mjd": mjd,
                    "passband": band,
                    "flux_norm": float(pred_mean[index, band_index]),
                    "flux_err_norm": math.sqrt(variance),
                    "pred_var": variance,
                    "mask": 0.0,
                    "gap_l": mjd - left,
                    "gap_r": right - mjd,
                    # v8-S3 provenance columns.
                    "pred_var_raw": variance_raw,
                    "pred_std_raw": math.sqrt(variance_raw),
                    "pred_std_calibrated": math.sqrt(variance),
                    "same_band_gap_total_norm": gap_total_norm,
                    "variance_calibrated": bool(use_calibration),
                }
            )
    if not records:
        return pd.DataFrame()
    return prepare_pseudo_point_frame(pd.DataFrame(records), source_kind="pseudo_fill")


def filter_pseudo_by_train_uncertainty(train_pseudo, *others):
    if train_pseudo.empty:
        return (train_pseudo,) + others, float("nan")
    threshold = float(
        train_pseudo["pred_var"].quantile(cfg.pseudo_var_quantile)
    )
    outputs = []
    for frame in (train_pseudo,) + others:
        if frame.empty:
            outputs.append(frame)
        else:
            outputs.append(
                frame[
                    (frame["pred_var"] <= threshold)
                    & (frame["gap_l"] >= 0)
                    & (frame["gap_r"] >= 0)
                ].copy()
            )
    return tuple(outputs), threshold


FEAT_DIM = 16
# v8-S8: kept for backward compatibility only (fix9 value). The real global
# feature dimension is get_global_dim() = len(cfg.global_feature_columns), read
# by ReliabilityModelC at construction time and by collate_classifier per batch.
GLOBAL_DIM = 3


def fit_global_stats(log_frame, object_ids):
    """Train-split mean/std per global feature (v8-S8: cfg.global_feature_columns).

    v8-S8: robust to missing or all-NaN columns (mean 0, std 1) and to a
    non-finite/zero std (std 1).
    """
    subset = log_frame[
        log_frame["object_id"].astype(str).isin(set(map(str, object_ids)))
    ]
    stats = {}
    for column in tuple(cfg.global_feature_columns):
        if column not in subset.columns:
            stats[column] = (0.0, 1.0)
            continue
        values = pd.to_numeric(subset[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
        mean = float(values.mean()) if values.notna().any() else 0.0
        std = float(values.std()) if values.notna().sum() > 1 else 1.0
        if not np.isfinite(mean):
            mean = 0.0
        if not np.isfinite(std) or std <= 0:
            std = 1.0
        stats[column] = (mean, std)
    return stats


def fit_reliability_var_tau(train_pseudo_frame):
    """v8-S4: tau_v = median (calibrated) pred_var of the TRAIN pseudo points of
    the current round. Falls back to cfg.reliability_var_tau when empty/invalid."""
    if train_pseudo_frame is None or train_pseudo_frame.empty or "pred_var" not in train_pseudo_frame:
        return float(cfg.reliability_var_tau)
    values = pd.to_numeric(train_pseudo_frame["pred_var"], errors="coerce")
    values = values[np.isfinite(values)]
    tau = float(values.median()) if len(values) else float("nan")
    if not np.isfinite(tau) or tau <= 0:
        return float(cfg.reliability_var_tau)
    return tau


def resolve_reliability_var_tau(reliability_var_tau=None, train_pseudo_frame=None):
    """v8-S4: explicit tau wins; else train-median when
    cfg.reliability_var_tau_mode == "train_median" and train pseudo exist; else
    cfg.reliability_var_tau (fix9)."""
    if reliability_var_tau is not None:
        return float(reliability_var_tau)
    if cfg.reliability_var_tau_mode == "train_median" and train_pseudo_frame is not None:
        return fit_reliability_var_tau(train_pseudo_frame)
    return float(cfg.reliability_var_tau)


def compute_pseudo_reliability(pred_var, min_gap, var_tau=None, confidence=1.0, mode=None, override=None):
    """v8-S4: point reliability of pseudo observations (before the final
    clip(reliability_floor, 1)).

    "scaled_product" (v8): r = clip(cap * exp(-v/tau_v) * exp(-gap/tau_gap) [* c], floor, cap)
    "fix9_min_cap" (fix9): r = min(cap, exp(-v/tau_v) * exp(-gap/tau_gap) * c)
    ``confidence`` c is applied only if cfg.use_confidence_in_reliability.
    ``override`` (float) forces r = override (K1 arm: 1.0).
    """
    pred_var = np.asarray(pred_var, dtype=np.float32)
    min_gap = np.asarray(min_gap, dtype=np.float32)
    if override is not None:
        return np.full(pred_var.shape, float(override), dtype=np.float32)
    mode = cfg.reliability_mode if mode is None else mode
    var_tau = float(cfg.reliability_var_tau if var_tau is None else var_tau)
    c = float(confidence) if cfg.use_confidence_in_reliability else 1.0
    base = np.exp(-pred_var / var_tau) * np.exp(-min_gap / cfg.reliability_gap_tau) * c
    if mode == "fix9_min_cap":
        return np.minimum(base, cfg.pseudo_reliability_cap).astype(np.float32)
    if mode == "scaled_product":
        return np.clip(
            cfg.pseudo_reliability_cap * base,
            cfg.reliability_floor,
            cfg.pseudo_reliability_cap,
        ).astype(np.float32)
    raise ValueError(f"unknown reliability_mode {mode!r}")


def summarize_pseudo_reliability(pseudo_frame, var_tau=None, prefix="train", override=None):
    """v8-S4: per-round reliability quantiles and fraction at floor/cap."""
    keys = ["q05", "q25", "q50", "q75", "q95"]
    out = {f"{prefix}_reliability_{k}": np.nan for k in keys}
    out.update({
        f"{prefix}_reliability_frac_floor": np.nan,
        f"{prefix}_reliability_frac_cap": np.nan,
        f"{prefix}_reliability_var_tau": float(var_tau) if var_tau is not None else np.nan,
        f"{prefix}_reliability_n": 0,
    })
    if pseudo_frame is None or pseudo_frame.empty:
        return out
    min_gap = np.minimum(
        pseudo_frame["gap_l"].fillna(0.0).to_numpy(np.float32),
        pseudo_frame["gap_r"].fillna(0.0).to_numpy(np.float32),
    )
    r = compute_pseudo_reliability(
        pseudo_frame["pred_var"].fillna(0.0).to_numpy(np.float32), min_gap,
        var_tau=var_tau, override=override,
    )
    r = np.clip(r, cfg.reliability_floor, 1.0)
    for key, q in zip(keys, [0.05, 0.25, 0.50, 0.75, 0.95]):
        out[f"{prefix}_reliability_{key}"] = float(np.quantile(r, q))
    out[f"{prefix}_reliability_frac_floor"] = float(np.mean(np.isclose(r, cfg.reliability_floor, atol=1e-7)))
    out[f"{prefix}_reliability_frac_cap"] = float(np.mean(np.isclose(r, cfg.pseudo_reliability_cap, atol=1e-7)))
    out[f"{prefix}_reliability_n"] = int(len(r))
    return out


class ReliabilitySequenceDataset(Dataset):
    def __init__(
        self,
        real_frame,
        log_frame,
        object_ids,
        global_stats,
        pseudo_frame=None,
        object_confidence=None,
        fake_frame=None,
        reliability_var_tau=None,
        pseudo_reliability_override=None,
        include_pseudo=True,
    ):
        """v8-S4: ``reliability_var_tau`` (None -> cfg.reliability_var_tau; the
        driver/build_classifier_datasets pass the train-median tau),
        ``pseudo_reliability_override`` (float, K1 arm: 1.0), ``include_pseudo``.
        v8-S7: fakes are presented like real objects; their reliability is
        returned as ``sample_weight`` (cfg.block7_fake_reliability_as_loss_weight).
        """
        self.reliability_var_tau = float(
            cfg.reliability_var_tau if reliability_var_tau is None else reliability_var_tau
        )
        self.pseudo_reliability_override = (
            None if pseudo_reliability_override is None else float(pseudo_reliability_override)
        )
        self.include_pseudo = bool(include_pseudo)
        if not self.include_pseudo:
            pseudo_frame = None
        wanted = set(map(str, object_ids))
        self.real_groups = {
            oid: group.sort_values("mjd").reset_index(drop=True)
            for oid, group in real_frame[
                real_frame["object_id"].isin(wanted)
            ].groupby("object_id", sort=False)
        }
        self.pseudo_groups = {}
        if pseudo_frame is not None and not pseudo_frame.empty:
            self.pseudo_groups = {
                oid: group.sort_values("mjd").reset_index(drop=True)
                for oid, group in pseudo_frame[
                    pseudo_frame["object_id"].isin(wanted)
                ].groupby("object_id", sort=False)
            }

        self.fake_groups = {}
        self.fake_meta = {}
        if fake_frame is not None and not fake_frame.empty:
            fake_work = fake_frame.copy()
            fake_work["object_id"] = fake_work["object_id"].astype(str)
            self.fake_groups = {
                oid: group.sort_values("mjd").reset_index(drop=True)
                for oid, group in fake_work.groupby("object_id", sort=False)
            }
            for oid, group in fake_work.groupby("object_id", sort=False):
                first = group.iloc[0]
                meta = {
                    "target": int(first.get("target", -1)),
                    "fake_reliability": float(
                        group.get("fake_reliability", pd.Series([cfg.fake_reliability_floor])).mean()
                    ),
                }
                for column in cfg.fake_metadata_columns:
                    meta[column] = first.get(column, np.nan)
                self.fake_meta[str(oid)] = meta

        self.log = log_frame.set_index("object_id")
        self.real_objects = [
            str(oid) for oid in object_ids if str(oid) in self.real_groups
        ]
        # Fake trajectories are additional object-level training examples.
        # They are never added to validation/internal-test loaders.
        self.fake_objects = list(self.fake_groups.keys())
        self.objects = self.real_objects + self.fake_objects
        self.global_stats = global_stats
        self.object_confidence = object_confidence or {}
        self.labels = np.array(
            [self._label_for_object(oid) for oid in self.objects],
            dtype=np.int64,
        )

    def _label_for_object(self, object_id):
        if object_id in self.fake_meta:
            return int(self.fake_meta[object_id].get("target", -1))
        if object_id in self.log.index and "target" in self.log.columns:
            value = self.log.loc[object_id, "target"]
            return int(value) if pd.notna(value) else -1
        return -1

    def _metadata_for_object(self, object_id):
        if object_id in self.fake_meta:
            return self.fake_meta[object_id]
        return self.log.loc[object_id]

    def __len__(self):
        return len(self.objects)

    def __getitem__(self, index):
        object_id = self.objects[index]
        is_fake_object = object_id in self.fake_groups
        fake_as_real = bool(is_fake_object and cfg.block7_fake_reliability_as_loss_weight)
        if fake_as_real:
            # v8-S7.1: present fakes exactly like real objects.
            rows = self.fake_groups[object_id].copy()
            rows["mask"] = 1.0
            rows["fake_flag"] = 0.0
            rows["pred_var"] = 0.0
            rows["gap_l"] = 0.0
            rows["gap_r"] = 0.0
        elif is_fake_object:
            rows = self.fake_groups[object_id].copy()
            rows["mask"] = 0.0
            rows["fake_flag"] = 1.0
            rows["pred_var"] = rows.get("pred_var", 0.0)
            rows["gap_l"] = rows.get("gap_l", 0.0)
            rows["gap_r"] = rows.get("gap_r", 0.0)
        else:
            real = self.real_groups[object_id].copy()
            real["mask"] = 1.0
            real["fake_flag"] = 0.0
            real["pred_var"] = 0.0
            real["gap_l"] = 0.0
            real["gap_r"] = 0.0
            pseudo = self.pseudo_groups.get(object_id)
            if pseudo is not None:
                pseudo = pseudo.copy()
                pseudo["fake_flag"] = 0.0
                rows = pd.concat([real, pseudo], ignore_index=True, sort=False)
            else:
                rows = real
        rows = rows.sort_values(["mjd", "passband"]).reset_index(drop=True)

        if len(rows) > cfg.classifier_max_seq_len:
            keep = np.linspace(
                0, len(rows) - 1, cfg.classifier_max_seq_len
            ).round().astype(int)
            rows = rows.iloc[keep].reset_index(drop=True)

        mjd = rows["mjd"].to_numpy(np.float32)
        t0 = float(mjd.min())
        span = max(float(mjd.max() - t0), 1.0)
        time_norm = ((mjd - t0) / span).astype(np.float32)
        dt_norm = np.diff(time_norm, prepend=time_norm[0]).astype(np.float32)
        band_idx = rows["passband"].map(BAND2IDX).fillna(0).to_numpy(np.int64)
        band_onehot = np.eye(DIM, dtype=np.float32)[band_idx]
        real_mask = rows["mask"].fillna(1.0).to_numpy(np.float32)
        fake_flag = rows["fake_flag"].fillna(0.0).to_numpy(np.float32)
        pred_var = rows["pred_var"].fillna(0.0).to_numpy(np.float32)
        gap_l = rows["gap_l"].fillna(0.0).to_numpy(np.float32)
        gap_r = rows["gap_r"].fillna(0.0).to_numpy(np.float32)
        min_gap = np.minimum(gap_l, gap_r)
        reliability = np.ones(len(rows), dtype=np.float32)
        sample_weight = 1.0  # v8-S7.1: object loss weight (1 for real objects)
        if is_fake_object:
            fake_reliability = float(
                rows.get("fake_reliability", pd.Series([cfg.fake_reliability_floor])).mean()
            )
            fake_reliability = float(np.clip(
                fake_reliability,
                cfg.fake_reliability_floor,
                cfg.fake_reliability_cap,
            ))
            if fake_as_real:
                sample_weight = fake_reliability  # v8-S7.1: inputs keep reliability 1
            else:
                reliability[:] = fake_reliability
        else:
            pseudo_index = real_mask < 0.5
            confidence = float(self.object_confidence.get(object_id, 1.0))
            if np.any(pseudo_index):
                # Critical guardrail: pseudo-points are never allowed to behave like
                # ground-truth observations. Even a low-variance generated point is
                # capped below real data reliability.
                # v8-S4: formula in compute_pseudo_reliability (fix9_min_cap = fix9).
                reliability[pseudo_index] = compute_pseudo_reliability(
                    pred_var[pseudo_index],
                    min_gap[pseudo_index],
                    var_tau=self.reliability_var_tau,
                    confidence=confidence,
                    override=self.pseudo_reliability_override,
                )
        reliability = np.clip(
            reliability, cfg.reliability_floor, 1.0
        ).astype(np.float32)
        flux_error = rows["flux_err_norm"].fillna(0.0).to_numpy(np.float32)
        features = np.concatenate(
            [
                rows["flux_norm"].to_numpy(np.float32)[:, None],
                flux_error[:, None],
                band_onehot,
                real_mask[:, None],
                fake_flag[:, None],
                pred_var[:, None],
                time_norm[:, None],
                dt_norm[:, None],
                (gap_l / cfg.max_gap_days)[:, None],
                (gap_r / cfg.max_gap_days)[:, None],
                reliability[:, None],
            ],
            axis=1,
        )
        log_row = self._metadata_for_object(object_id)
        global_features = []
        for column in tuple(cfg.global_feature_columns):  # v8-S8
            mean, std = self.global_stats.get(column, (0.0, 1.0))
            if isinstance(log_row, dict):
                raw_value = log_row.get(column, np.nan)
            else:
                raw_value = log_row.get(column, np.nan)
            value = pd.to_numeric(raw_value, errors="coerce")
            value = mean if pd.isna(value) else float(value)
            global_features.append((value - mean) / std)
        label = self._label_for_object(object_id)
        return {
            "features": torch.from_numpy(features),
            "reliability": torch.from_numpy(reliability),
            "global_features": torch.tensor(
                global_features, dtype=torch.float32
            ),
            "label": torch.tensor(label, dtype=torch.long),
            "object_id": object_id,
            "sample_weight": torch.tensor(sample_weight, dtype=torch.float32),  # v8-S7.1
            "is_fake": torch.tensor(bool(is_fake_object)),  # v8-S7.1
        }


def collate_classifier(batch):
    batch_size = len(batch)
    max_length = max(item["features"].shape[0] for item in batch)
    features = torch.zeros(batch_size, max_length, FEAT_DIM)
    reliability = torch.zeros(batch_size, max_length)
    padding_mask = torch.ones(batch_size, max_length, dtype=torch.bool)
    # v8-S8: global dim from the items (len(cfg.global_feature_columns)).
    global_dim = int(batch[0]["global_features"].shape[0]) if batch else get_global_dim()
    global_features = torch.zeros(batch_size, global_dim)
    labels = torch.full((batch_size,), -1, dtype=torch.long)
    sample_weight = torch.ones(batch_size, dtype=torch.float32)  # v8-S7.1
    is_fake = torch.zeros(batch_size, dtype=torch.bool)  # v8-S7.1
    object_ids = []
    for index, item in enumerate(batch):
        length = item["features"].shape[0]
        features[index, :length] = item["features"]
        reliability[index, :length] = item["reliability"]
        padding_mask[index, :length] = False
        global_features[index] = item["global_features"]
        labels[index] = item["label"]
        if "sample_weight" in item:
            sample_weight[index] = item["sample_weight"]
        if "is_fake" in item:
            is_fake[index] = item["is_fake"]
        object_ids.append(item["object_id"])
    return {
        "features": features,
        "reliability": reliability,
        "padding_mask": padding_mask,
        "global_features": global_features,
        "labels": labels,
        "object_ids": object_ids,
        "sample_weight": sample_weight,
        "is_fake": is_fake,
    }


def make_classifier_loader(dataset, shuffle, balanced=False):
    sampler = None
    if balanced:
        counts = np.bincount(dataset.labels, minlength=2)
        weights = 1.0 / np.maximum(counts, 1)
        sample_weights = weights[dataset.labels]
        sampler = WeightedRandomSampler(
            sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
        )
        shuffle = False
    return DataLoader(
        dataset,
        batch_size=cfg.classifier_batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=cfg.num_workers,
        collate_fn=collate_classifier,
        pin_memory=torch.cuda.is_available(),
    )


class ReliabilityAttentionPooling(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.score = nn.Linear(hidden, 1)

    def forward(self, hidden, reliability, padding_mask):
        scores = self.score(hidden).squeeze(-1)
        scores = scores + torch.log(reliability.clamp_min(1e-4))
        scores = scores.masked_fill(
            padding_mask, torch.finfo(scores.dtype).min
        )
        weights = F.softmax(scores, dim=-1)
        return (weights.unsqueeze(-1) * hidden).sum(dim=1), weights


class ReliabilityModelC(nn.Module):
    def __init__(self, global_dim=None):
        super().__init__()
        hidden = cfg.classifier_hidden
        # v8-S8: global feature dim read at construction (not at import).
        self.global_dim = int(get_global_dim() if global_dim is None else global_dim)
        self.input_projection = nn.Sequential(
            nn.Linear(FEAT_DIM, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=cfg.classifier_heads,
            dim_feedforward=hidden * 3,
            dropout=cfg.classifier_dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=cfg.classifier_layers
        )
        self.pool = ReliabilityAttentionPooling(hidden)
        self.global_projection = nn.Sequential(
            nn.Linear(self.global_dim, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, hidden),
        )
        self.fusion = nn.LayerNorm(hidden)
        self.classifier = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(cfg.classifier_dropout),
            nn.Linear(hidden // 2, 2),
        )

    def forward(self, batch):
        reliability = batch["reliability"]
        hidden = self.input_projection(batch["features"])
        gate = cfg.reliability_floor + (
            1.0 - cfg.reliability_floor
        ) * reliability
        hidden = hidden * gate.unsqueeze(-1)
        hidden = self.encoder(
            hidden, src_key_padding_mask=batch["padding_mask"]
        )
        pooled, attention = self.pool(
            hidden, reliability, batch["padding_mask"]
        )
        pooled = self.fusion(
            pooled + self.global_projection(batch["global_features"])
        )
        logits = self.classifier(pooled)
        return {
            "logits": logits,
            "probs": F.softmax(logits, dim=-1),
            "attention": attention,
        }


def move_classifier_batch(batch, device):
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


@rng_isolated  # v8-S1
@torch.no_grad()
def collect_classifier_logits(model, loader, device):
    """Collect deterministic logits for calibration."""
    model.eval()
    object_ids = []
    labels = []
    logits_list = []
    for batch in loader:
        batch = move_classifier_batch(batch, device)
        output = model(batch)
        logits_list.append(output["logits"].detach().cpu())
        object_ids.extend(batch["object_ids"])
        labels.extend(batch["labels"].detach().cpu().numpy())
    logits = torch.cat(logits_list, dim=0)
    labels = np.asarray(labels, dtype=np.int64)
    return object_ids, labels, logits


def fit_temperature_scaling(model, val_loader, device):
    """Fit a scalar temperature on validation logits to reduce over-confidence.

    Temperature > 1 softens probabilities. This is useful when the classifier
    produces false positives with very high confidence.
    """
    if not cfg.use_temperature_scaling:
        return 1.0
    _, labels_np, logits_cpu = collect_classifier_logits(model, val_loader, device)
    logits = logits_cpu.to(device)
    labels = torch.tensor(labels_np, dtype=torch.long, device=device)
    log_temperature = nn.Parameter(torch.zeros(1, device=device))
    optimizer = optim.LBFGS(
        [log_temperature],
        lr=0.05,
        max_iter=cfg.calibration_max_iter,
        line_search_fn="strong_wolfe",
    )
    criterion = nn.CrossEntropyLoss()

    def closure():
        optimizer.zero_grad()
        temperature = torch.exp(log_temperature).clamp(
            cfg.temperature_min, cfg.temperature_max
        )
        loss = criterion(logits / temperature, labels)
        loss.backward()
        return loss

    try:
        optimizer.step(closure)
        temperature = float(
            torch.exp(log_temperature)
            .clamp(cfg.temperature_min, cfg.temperature_max)
            .detach()
            .cpu()
            .item()
        )
    except Exception as exc:
        print("Temperature scaling failed, using T=1.0 |", repr(exc))
        temperature = 1.0
    model.eval()
    return temperature


def _inverse_softplus(value):
    return float(value + math.log(-math.expm1(-value)))


def fit_platt_scaling(model, val_loader, device):
    """v8-S5: Platt scaling on validation logits.

    z = logit_1 - logit_0 (so softmax p_1 = sigmoid(z)); p = sigmoid(a * z + b)
    with a = softplus(alpha) > 0, fit by LBFGS on BCE. Unlike temperature
    scaling, the intercept b can remove the prior shift of the balanced sampler.
    Returns a plain dict {"method": "platt", "a": float, "b": float, ...}
    (picklable with weights_only, JSON-safe). Identity (a=1, b=0) on failure or
    single-class validation labels.
    """
    _, labels_np, logits_cpu = collect_classifier_logits(model, val_loader, device)
    labels_np = np.asarray(labels_np, dtype=np.int64)
    identity = {"method": "platt", "a": 1.0, "b": 0.0, "n": int(len(labels_np)), "fit_ok": False}
    valid = labels_np >= 0
    if valid.sum() < 2 or len(np.unique(labels_np[valid])) < 2:
        return identity
    margin = (logits_cpu[:, 1] - logits_cpu[:, 0]).double()[torch.from_numpy(valid)]
    target = torch.tensor(labels_np[valid], dtype=torch.float64)
    alpha = torch.tensor([_inverse_softplus(1.0)], dtype=torch.float64, requires_grad=True)
    beta = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    optimizer = optim.LBFGS(
        [alpha, beta], lr=0.5, max_iter=int(cfg.platt_max_iter),
        line_search_fn="strong_wolfe",
    )

    def closure():
        optimizer.zero_grad()
        scaled = F.softplus(alpha) * margin + beta
        loss = F.binary_cross_entropy_with_logits(scaled, target)
        loss.backward()
        return loss

    try:
        optimizer.step(closure)
        a = float(F.softplus(alpha).detach().item())
        b = float(beta.detach().item())
        if not (np.isfinite(a) and np.isfinite(b)):
            return identity
    except Exception as exc:
        print("Platt scaling failed, using identity |", repr(exc))
        return identity
    model.eval()
    return {"method": "platt", "a": a, "b": b, "n": int(valid.sum()), "fit_ok": True}


def fit_classifier_calibration(model, val_loader, device):
    """v8-S5: dispatch on cfg.classifier_calibration ("platt" -> dict,
    "temperature" -> float as in fix9, "none" -> 1.0)."""
    method = str(cfg.classifier_calibration).lower()
    if method == "platt":
        return fit_platt_scaling(model, val_loader, device)
    if method == "temperature":
        return fit_temperature_scaling(model, val_loader, device)
    if method == "none":
        return 1.0
    raise ValueError(f"unknown classifier_calibration {cfg.classifier_calibration!r}")


def calibrated_positive_probability(logits, calibration=1.0):
    """v8-S5: P(class 1) from logits under a float temperature (fix9) or a
    calibration dict ({"method": "platt", "a", "b"} or {"method": "temperature", "T"})."""
    if isinstance(calibration, dict):
        method = calibration.get("method", "platt")
        if method == "platt":
            margin = logits[:, 1] - logits[:, 0]
            return torch.sigmoid(float(calibration["a"]) * margin + float(calibration["b"]))
        if method == "temperature":
            calibration = float(calibration.get("T", calibration.get("temperature", 1.0)))
        else:
            raise ValueError(f"unknown calibration method {method!r}")
    temperature = max(float(1.0 if calibration is None else calibration), 1e-6)
    return F.softmax(logits / temperature, dim=-1)[:, 1]


def calibration_summary(calibration):
    """v8-S5: flat, JSON/CSV-friendly description of a calibration object."""
    if isinstance(calibration, dict):
        return {
            "calibration_method": calibration.get("method", "platt"),
            "calibration_temperature": float(calibration.get("T", np.nan)),
            "platt_a": float(calibration.get("a", np.nan)),
            "platt_b": float(calibration.get("b", np.nan)),
        }
    return {
        "calibration_method": "temperature",
        "calibration_temperature": float(1.0 if calibration is None else calibration),
        "platt_a": np.nan,
        "platt_b": np.nan,
    }


@torch.no_grad()
def classifier_probabilities(model, loader, device, mc_runs=1, temperature=1.0, mc_tag="mcdrop"):
    """v8-S5: ``temperature`` is a float (fix9) or a calibration dict (Platt).
    v8-S1: MC-dropout runs (mc_runs > 1) execute inside deterministic_mc(mc_tag)."""
    object_ids = []
    labels = []
    probability_runs = []
    calibration = 1.0 if temperature is None else temperature
    if not isinstance(calibration, dict):
        calibration = max(float(calibration), 1e-6)
    # v8-S1: always isolated (loader iteration also consumes the global RNG);
    # the seed only matters for MC dropout (mc_runs > 1).
    with deterministic_mc(mc_tag):
        _classifier_probability_runs(
            model, loader, device, mc_runs, calibration, probability_runs,
            object_ids, labels,
        )
    object_ids = object_ids[0] if object_ids else []
    labels = np.asarray(labels[0]) if labels else np.asarray([])
    stacked = np.stack(probability_runs, axis=0)
    mean_probability = stacked.mean(axis=0)
    variance = stacked.var(axis=0)
    entropy = -(
        mean_probability * np.log(mean_probability + 1e-8)
        + (1.0 - mean_probability)
        * np.log(1.0 - mean_probability + 1e-8)
    )
    model.eval()
    return object_ids, labels, mean_probability, variance, entropy


def _classifier_probability_runs(model, loader, device, mc_runs, calibration, probability_runs, object_ids, labels):
    for run_index in range(mc_runs):
        if mc_runs > 1:
            model.train()  # keep dropout active for MC uncertainty
        else:
            model.eval()
        run_probabilities = []
        run_ids = []
        run_labels = []
        for batch in loader:
            batch = move_classifier_batch(batch, device)
            logits = model(batch)["logits"]
            probabilities = calibrated_positive_probability(logits, calibration)  # v8-S5
            run_probabilities.append(probabilities.detach().cpu().numpy())
            run_ids.extend(batch["object_ids"])
            run_labels.extend(batch["labels"].detach().cpu().numpy())
        probability_runs.append(np.concatenate(run_probabilities))
        if run_index == 0:
            object_ids.append(run_ids)
            labels.append(np.asarray(run_labels))


def choose_validation_threshold(labels, probabilities):
    """Choose a recall-constrained threshold for the minority class.

    fix2 avoids the previous failure mode where a high threshold produced clean
    precision but missed most positives. The preferred solution must satisfy a
    recall floor and a bounded positive rate; if impossible, the floor is relaxed
    before falling back to all thresholds.
    """
    labels = np.asarray(labels).astype(int)
    probabilities = np.asarray(probabilities).astype(float)
    thresholds = np.linspace(cfg.threshold_min, cfg.threshold_max, 289)
    rows = []
    for threshold in thresholds:
        predictions = (probabilities >= threshold).astype(int)
        positive_rate = float(predictions.mean())
        row = {
            "threshold": float(threshold),
            "precision": precision_score(labels, predictions, zero_division=0),
            "recall": recall_score(labels, predictions, zero_division=0),
            "f1": f1_score(labels, predictions, zero_division=0),
            "f2": fbeta_score(labels, predictions, beta=cfg.threshold_beta, zero_division=0),
            "positive_rate": positive_rate,
            "positive_predictions": int(predictions.sum()),
        }
        recall_gap = max(0.0, cfg.threshold_min_recall - row["recall"])
        row["threshold_score"] = (
            1.60 * row["f2"]
            + cfg.threshold_recall_weight * row["recall"]
            + cfg.threshold_precision_weight * row["precision"]
            + cfg.threshold_f1_weight * row["f1"]
            - cfg.threshold_positive_rate_penalty * row["positive_rate"]
            - 1.25 * recall_gap
        )
        rows.append(row)
    table = pd.DataFrame(rows)
    feasible = table[
        (table["recall"] >= cfg.threshold_min_recall)
        & (table["precision"] >= cfg.threshold_min_precision)
        & (table["positive_rate"] >= cfg.threshold_min_positive_rate)
        & (table["positive_rate"] <= cfg.threshold_max_positive_rate)
    ].copy()
    if feasible.empty:
        feasible = table[
            (table["recall"] >= cfg.threshold_relaxed_min_recall)
            & (table["positive_rate"] >= cfg.threshold_min_positive_rate)
            & (table["positive_rate"] <= cfg.threshold_max_positive_rate)
        ].copy()
    if feasible.empty:
        feasible = table[
            (table["positive_rate"] >= cfg.threshold_min_positive_rate)
            & (table["positive_rate"] <= cfg.threshold_max_positive_rate)
        ].copy()
    if feasible.empty:
        feasible = table.copy()
    best_idx = feasible.sort_values(
        ["threshold_score", "recall", "f2", "f1", "precision"],
        ascending=False,
    ).index[0]
    return float(table.loc[best_idx, "threshold"]), table

def choose_f1_threshold(labels, probabilities):
    # Kept for compatibility. New code uses choose_validation_threshold().
    threshold, _ = choose_validation_threshold(labels, probabilities)
    return threshold


def binary_metrics(labels, probabilities, threshold):
    labels = np.asarray(labels).astype(int)
    probabilities = np.asarray(probabilities).astype(float)
    predictions = (probabilities >= threshold).astype(int)
    tn = int(((labels == 0) & (predictions == 0)).sum())
    fp = int(((labels == 0) & (predictions == 1)).sum())
    fn = int(((labels == 1) & (predictions == 0)).sum())
    tp = int(((labels == 1) & (predictions == 1)).sum())
    return {
        "roc_auc": roc_auc_score(labels, probabilities),
        "pr_auc": average_precision_score(labels, probabilities),
        "f1": f1_score(labels, predictions, zero_division=0),
        "f2": fbeta_score(labels, predictions, beta=cfg.threshold_beta, zero_division=0),
        "precision": precision_score(labels, predictions, zero_division=0),
        "recall": recall_score(labels, predictions, zero_division=0),
        "accuracy": accuracy_score(labels, predictions),
        "brier": float(np.mean((probabilities - labels) ** 2)),
        "threshold": float(threshold),
        "positive_predictions": int(predictions.sum()),
        "positive_rate": float(predictions.mean()),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def classifier_confusion_matrix_frame(labels, probabilities, threshold):
    labels = np.asarray(labels).astype(int)
    probabilities = np.asarray(probabilities).astype(float)
    predictions = (probabilities >= threshold).astype(int)
    matrix = pd.DataFrame(
        [
            [
                int(((labels == 0) & (predictions == 0)).sum()),
                int(((labels == 0) & (predictions == 1)).sum()),
            ],
            [
                int(((labels == 1) & (predictions == 0)).sum()),
                int(((labels == 1) & (predictions == 1)).sum()),
            ],
        ],
        index=pd.Index(["true_0", "true_1"], name="actual"),
        columns=pd.Index(["pred_0", "pred_1"], name="predicted"),
    )
    return matrix


def train_classifier(
    train_loader,
    val_loader,
    device,
    name,
    model=None,
    epochs=None,
    learning_rate=None,
    deadline_epoch=None,
):
    if model is None:
        model = maybe_data_parallel(ReliabilityModelC().to(device))
    epochs = epochs or cfg.classifier_epochs
    learning_rate = learning_rate or cfg.classifier_lr
    optimizer = optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=cfg.classifier_weight_decay,
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-5
    )
    best_auc = -float("inf")
    best_state = None
    no_improve = 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        count = 0
        for batch in tqdm(
            train_loader, desc=f"{name} epoch {epoch}/{epochs}", leave=False
        ):
            batch = move_classifier_batch(batch, device)
            output = model(batch)
            # The training loader already uses a balanced sampler. Applying
            # inverse-frequency class weights here would double-correct TDEs.
            loss = F.cross_entropy(output["logits"], batch["labels"])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            running_loss += float(loss.detach().cpu()) * len(
                batch["labels"]
            )
            count += len(batch["labels"])
        _, val_labels, val_probs, _, _ = classifier_probabilities(
            model, val_loader, device
        )
        val_auc = roc_auc_score(val_labels, val_probs)
        val_pr_auc = average_precision_score(val_labels, val_probs)
        scheduler.step(val_auc)
        row = {
            "model": name,
            "epoch": epoch,
            "train_loss": running_loss / max(count, 1),
            "val_auc": val_auc,
            "val_pr_auc": val_pr_auc,
            "lr": optimizer.param_groups[0]["lr"],
            "stopped_by_deadline": False,  # v8-S13
        }
        history.append(row)
        print(row)
        if val_auc > best_auc + 1e-4:
            best_auc = val_auc
            best_state = deepcopy(unwrap_model(model).state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= cfg.classifier_patience:
                print(f"{name}: early stopping")
                break
        if _deadline_passed(deadline_epoch):  # v8-S13
            history[-1]["stopped_by_deadline"] = True
            print(f"{name}: stopped by deadline")
            break
    if best_state is not None:
        load_unwrapped_state(model, best_state)
    return model, pd.DataFrame(history)


def build_classifier_datasets(
    train_frame,
    log_frame,
    split_map,
    global_stats,
    pseudo_map=None,
    confidence_map=None,
    fake_map=None,
    reliability_var_tau=None,
    pseudo_reliability_override=None,
    include_pseudo=True,
):
    """v8-S4: tau_v = ``reliability_var_tau`` if given, else (train_median mode)
    the median pred_var of pseudo_map["train"], else cfg.reliability_var_tau.
    The SAME tau is used for every split; it is exposed as
    ``datasets[split].reliability_var_tau`` so the driver can reuse it for the
    official test set. ``pseudo_reliability_override`` (K1: 1.0) and
    ``include_pseudo`` are forwarded to every split.
    """
    pseudo_map = pseudo_map or {}
    fake_map = fake_map or {}
    if include_pseudo:
        reliability_var_tau = resolve_reliability_var_tau(
            reliability_var_tau, pseudo_map.get("train")
        )
    elif reliability_var_tau is None:
        reliability_var_tau = float(cfg.reliability_var_tau)
    datasets = {}
    for split_name, object_ids in split_map.items():
        # Fake trajectories are synthetic object-level examples for classifier
        # training only. Validation/internal-test remain real+pseudo so metrics
        # are measured on genuine objects.
        fake_frame = fake_map.get(split_name) if split_name == "train" else None
        datasets[split_name] = ReliabilitySequenceDataset(
            train_frame,
            log_frame,
            object_ids,
            global_stats,
            pseudo_frame=pseudo_map.get(split_name),
            object_confidence=(
                confidence_map if split_name == "train" else None
            ),
            fake_frame=fake_frame,
            reliability_var_tau=reliability_var_tau,
            pseudo_reliability_override=pseudo_reliability_override,
            include_pseudo=include_pseudo,
        )
    return datasets



# ============================================================
# EM-like full-loop utilities
# ============================================================
def safe_display(obj):
    try:
        display(obj)
    except NameError:
        print(obj)


def object_confidence_weights(object_ids, confidence_map, device):
    """Object-level weights coming from the classifier E-step.

    confidence_map is produced from MC-dropout entropy. High confidence means
    the current pseudo-augmented sequence is more reliable for that object.
    The floor prevents uncertain objects from being completely ignored.
    """
    if not confidence_map:
        return None
    weights = [
        float(np.clip(confidence_map.get(str(object_id), 1.0),
                      cfg.em_confidence_floor, 1.0))
        for object_id in object_ids
    ]
    return torch.tensor(weights, dtype=torch.float32, device=device)


def iwae_object_loss(logpx, analytic_kl, kl_coefficient, weights=None):
    """IWAE/ELBO loss with optional object-level EM confidence weights."""
    per_object_elbo = (
        torch.logsumexp(
            logpx - kl_coefficient * analytic_kl.unsqueeze(0),
            dim=0,
        )
        - math.log(cfg.k_iwae)
    )
    if weights is None:
        return -per_object_elbo.mean()
    weights = weights / weights.mean().clamp_min(1e-6)
    return -(per_object_elbo * weights).mean()


def train_imputer_phase(
    rec,
    dec,
    train_loader,
    val_loader,
    device,
    phase_name,
    max_iters,
    learning_rate,
    confidence_map=None,
    patience=None,
    snapshot_iters=(),
    selection_seed_bases=None,
    deadline_epoch=None,
):
    """Train/fine-tune mTAN imputer.

    Pretrain phase: confidence_map=None.
    EM M-step phase: confidence_map comes from classifier uncertainty, so the
    imputer is fine-tuned with object-level feedback from Model C.

    v8-S2: best iteration / early stopping / LR scheduler use the selection
    metric = mean latent-mean masked MSE over ``selection_seed_bases``
    (None -> pretrain_selection_mask_seeds(): cfg.selection_mask_seeds in v8,
    the reporting mask in legacy fix9) on the validation loader.
    v8-S10: ``snapshot_iters`` (e.g. (180,)) -> an extra 6th return item
    ``snapshots = {k: {"rec", "dec", "best_iteration", "best_val_mse", "reached"}}``
    with the BEST-SO-FAR state at the end of iteration k (= what this function
    would return with max_iters=k). If training ends before k (max_iters,
    early stop, deadline) the snapshot is the final best state, reached=False.
    Default (no snapshot_iters): return arity unchanged (5 items).
    v8-S13: ``deadline_epoch`` stops after the current iteration; history
    column ``stopped_by_deadline``.
    """
    selection_seed_bases = tuple(selection_seed_bases or pretrain_selection_mask_seeds())
    snapshot_iters = tuple(sorted({int(k) for k in (snapshot_iters or ())}))
    snapshots = {}
    stopped_by_deadline = False
    optimizer = optim.Adam(
        list(rec.parameters()) + list(dec.parameters()),
        lr=learning_rate,
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=cfg.scheduler_factor,
        patience=max(2, min(cfg.scheduler_patience, max_iters // 3)),
        min_lr=cfg.min_lr,
    )
    patience = patience or cfg.patience
    feedback_phase = bool(
        confidence_map is not None
        and getattr(cfg, "block8_imputer_acceptance_gate", False)
    )
    best_iteration = 0
    best_rec = deepcopy(rec.state_dict())
    best_dec = deepcopy(dec.state_dict())
    no_improve = 0
    history = []

    # Fix9: compare every Block 8 candidate against the pre-update imputer on
    # deterministic fixed masks and latent means. If no candidate improves MSE
    # while respecting the MAE guard, the original states are restored.
    if feedback_phase:
        baseline_val_metrics = evaluate_selection_metrics(  # v8-S2
            rec, dec, val_loader, device, seed_bases=selection_seed_bases
        )
        best_val_mse = float(baseline_val_metrics["masked_mse"])
        baseline_val_mae = float(baseline_val_metrics["masked_mae"])
        history.append(
            {
                "phase": phase_name,
                "iteration": 0,
                "train_loss": np.nan,
                "train_mse": np.nan,
                **{f"val_{key}": value for key, value in baseline_val_metrics.items()},
                "lr": learning_rate,
                "seconds": 0.0,
                "has_classifier_feedback": True,
                "block8_candidate_mse_improved": False,
                "block8_candidate_mae_guard_passed": True,
                "block8_candidate_accepted": False,
                "block8_update_status": "baseline_before_feedback",
            }
        )
    else:
        baseline_val_metrics = None
        baseline_val_mae = float("inf")
        best_val_mse = float("inf")

    for iteration in range(1, max_iters + 1):
        rec.train()
        dec.train()
        started = time.time()
        total_loss = 0.0
        total_mse = 0.0
        count = 0
        kl_coefficient = (
            0.0
            if iteration < 10 and phase_name.lower().startswith("pretrain")
            else 1.0 - 0.99 ** max(iteration - 10, 1)
        )
        progress = tqdm(
            train_loader,
            desc=f"{phase_name} {iteration}/{max_iters}",
            leave=False,
        )
        for batch, object_ids in progress:
            batch = batch.to(device)
            prediction, mean, logvar = model_forward(
                rec, dec, batch, cfg.k_iwae, device
            )
            logpx, analytic_kl = compute_losses(
                batch, mean, logvar, prediction, device
            )
            weights = object_confidence_weights(
                object_ids, confidence_map, device
            )
            loss = iwae_object_loss(
                logpx, analytic_kl, kl_coefficient, weights
            )
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(
                list(rec.parameters()) + list(dec.parameters()),
                cfg.grad_clip,
            )
            optimizer.step()

            batch_size = batch.shape[0]
            mse = mean_squared_error(
                batch[:, :, :DIM],
                prediction.mean(0),
                batch[:, :, DIM:2 * DIM],
            )
            total_loss += float(loss.detach().cpu()) * batch_size
            total_mse += float(mse.detach().cpu()) * batch_size
            count += batch_size
            progress.set_postfix(
                loss=total_loss / max(count, 1),
                mse=total_mse / max(count, 1),
            )

        val_metrics = evaluate_selection_metrics(  # v8-S2
            rec, dec, val_loader, device, seed_bases=selection_seed_bases
        )
        scheduler.step(val_metrics["masked_mse"])
        mse_min_delta = (
            cfg.block8_imputer_min_mse_improvement
            if feedback_phase
            else cfg.min_delta
        )
        candidate_mse_improved = bool(
            val_metrics["masked_mse"] < best_val_mse - mse_min_delta
        )
        candidate_mae_guard_passed = bool(
            not feedback_phase
            or val_metrics["masked_mae"]
            <= baseline_val_mae + cfg.block8_imputer_max_mae_degradation
        )
        candidate_accepted = bool(
            candidate_mse_improved and candidate_mae_guard_passed
        )
        row = {
            "phase": phase_name,
            "iteration": iteration,
            "train_loss": total_loss / max(count, 1),
            "train_mse": total_mse / max(count, 1),
            **{f"val_{key}": value for key, value in val_metrics.items()},
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": time.time() - started,
            "has_classifier_feedback": confidence_map is not None,
            "block8_candidate_mse_improved": candidate_mse_improved,
            "block8_candidate_mae_guard_passed": candidate_mae_guard_passed,
            "block8_candidate_accepted": candidate_accepted,
            "block8_update_status": (
                "accepted_candidate"
                if candidate_accepted
                else "rejected_candidate"
                if feedback_phase
                else "standard_training_iteration"
            ),
        }
        history.append(row)
        print(row)

        row["stopped_by_deadline"] = False  # v8-S13
        if candidate_accepted:
            best_val_mse = float(val_metrics["masked_mse"])
            best_iteration = iteration
            best_rec = deepcopy(rec.state_dict())
            best_dec = deepcopy(dec.state_dict())
            no_improve = 0
        else:
            no_improve += 1
        if iteration in snapshot_iters:  # v8-S10: best-so-far at end of iteration k
            snapshots[iteration] = {
                "rec": deepcopy(best_rec),
                "dec": deepcopy(best_dec),
                "best_iteration": int(best_iteration),
                "best_val_mse": float(best_val_mse),
                "reached": True,
            }
        if not candidate_accepted and no_improve >= patience:
            print(f"{phase_name}: early stopping")
            break
        if _deadline_passed(deadline_epoch):  # v8-S13
            stopped_by_deadline = True
            row["stopped_by_deadline"] = True
            print(f"{phase_name}: stopped by deadline")
            break

    rec.load_state_dict(best_rec)
    dec.load_state_dict(best_dec)
    for k in snapshot_iters:  # v8-S10: not reached -> final best state
        if k not in snapshots:
            snapshots[k] = {
                "rec": deepcopy(best_rec),
                "dec": deepcopy(best_dec),
                "best_iteration": int(best_iteration),
                "best_val_mse": float(best_val_mse),
                "reached": False,
            }
    if feedback_phase:
        accepted_update = bool(best_iteration > 0)
        history.append(
            {
                "phase": phase_name,
                "iteration": -1,
                "train_loss": np.nan,
                "train_mse": np.nan,
                "val_masked_mse": float(best_val_mse),
                "val_masked_rmse": math.sqrt(float(best_val_mse)),
                "val_masked_mae": (
                    float(baseline_val_mae)
                    if not accepted_update
                    else np.nan
                ),
                "val_n_masked": int(baseline_val_metrics["n_masked"]),
                "lr": optimizer.param_groups[0]["lr"],
                "seconds": 0.0,
                "has_classifier_feedback": True,
                "block8_candidate_mse_improved": accepted_update,
                "block8_candidate_mae_guard_passed": accepted_update,
                "block8_candidate_accepted": accepted_update,
                "block8_update_status": (
                    "accepted_best_candidate"
                    if accepted_update
                    else "rollback_to_pre_feedback_imputer"
                ),
                "stopped_by_deadline": bool(stopped_by_deadline),
            }
        )
        print(
            phase_name,
            "| Block8 imputer update accepted:", accepted_update,
            "| selected iteration:", best_iteration,
            "| selected masked MSE:", best_val_mse,
        )
    history_frame = pd.DataFrame(history)
    if "stopped_by_deadline" in history_frame.columns:
        history_frame["stopped_by_deadline"] = history_frame["stopped_by_deadline"].fillna(False).astype(bool)
    else:
        history_frame["stopped_by_deadline"] = False
    if snapshot_iters:
        return rec, dec, history_frame, best_val_mse, best_iteration, snapshots
    return rec, dec, history_frame, best_val_mse, best_iteration


# ============================================================
# Fix9 Block 8: controlled generalized-EM imputer candidates.
# ============================================================
def block8_relative_object_reliability(feedback, round_token):
    """Rank current-round accepted evidence instead of using an absolute 0.5.

    Classifier confidence is deliberately excluded: class certainty is not the
    same quantity as flux-imputation reliability. Only accepted Block 7 evidence
    can select an object for the C2 auxiliary pseudo-point loss.
    """
    rows = []
    round_token = str(round_token)
    for object_id, value in dict(feedback or {}).items():
        evidence_round = str(value.get("imputer_evidence_round", ""))
        evidence_strength = float(value.get("imputer_evidence_strength", 0.0))
        accepted_count = int(value.get("accepted_fake_objects", 0))
        if (
            evidence_round != round_token
            or evidence_strength < cfg.block8_min_imputer_evidence
            or accepted_count <= 0
        ):
            continue
        score = float(value.get("imputer_score", np.nan))
        usefulness = float(value.get("last_usefulness", np.nan))
        consistency = float(value.get("last_label_consistency", np.nan))
        reliability = float(value.get("last_reliability", np.nan))
        if not np.isfinite(score):
            continue
        quality = float(np.clip(0.65 * score + 0.35 * evidence_strength, 0.0, 1.0))
        rows.append(
            {
                "object_id": str(object_id),
                "block8_absolute_score": score,
                "block8_evidence_strength": evidence_strength,
                "block8_relative_quality": quality,
                "block7_usefulness": usefulness,
                "block7_label_consistency": consistency,
                "block7_fake_reliability": reliability,
                "block7_accepted_fake_objects": accepted_count,
                "block8_feedback_reason": value.get("imputer_feedback_reason", ""),
            }
        )
    columns = [
        "object_id", "block8_absolute_score", "block8_evidence_strength",
        "block8_relative_quality", "block8_relative_rank",
        "block8_selected_for_auxiliary", "block8_aux_object_reliability",
        "block7_usefulness", "block7_label_consistency",
        "block7_fake_reliability", "block7_accepted_fake_objects",
        "block8_feedback_reason",
    ]
    if not rows:
        return {}, pd.DataFrame(columns=columns)
    audit = pd.DataFrame(rows).sort_values(
        ["block8_relative_quality", "object_id"], ascending=[False, True]
    ).reset_index(drop=True)
    audit["block8_relative_rank"] = audit["block8_relative_quality"].rank(
        method="first", pct=True
    )
    n_keep = max(
        int(cfg.block8_fix9_aux_min_objects),
        int(math.ceil(len(audit) * cfg.block8_fix9_aux_top_object_fraction)),
    )
    n_keep = min(n_keep, len(audit))
    audit["block8_selected_for_auxiliary"] = False
    audit.loc[: n_keep - 1, "block8_selected_for_auxiliary"] = True
    selected = audit.loc[audit["block8_selected_for_auxiliary"]].copy()
    q_min = float(selected["block8_relative_quality"].min())
    q_max = float(selected["block8_relative_quality"].max())
    if q_max - q_min <= 1e-12:
        selected["block8_aux_object_reliability"] = 1.0
    else:
        selected["block8_aux_object_reliability"] = (
            0.5
            + 0.5
            * (selected["block8_relative_quality"] - q_min)
            / (q_max - q_min)
        )
    audit["block8_aux_object_reliability"] = 0.0
    audit.loc[
        selected.index, "block8_aux_object_reliability"
    ] = selected["block8_aux_object_reliability"]
    reliability_map = {
        str(row.object_id): float(row.block8_aux_object_reliability)
        for row in audit.loc[audit["block8_selected_for_auxiliary"]].itertuples(
            index=False
        )
    }
    return reliability_map, audit[columns]


def build_block8_pseudo_target_store(train_pseudo, train_frame, object_reliability):
    """Build point-level weak targets for selected objects only."""
    columns = [
        "object_id", "mjd", "passband", "time_norm", "flux_norm",
        "pred_var", "gap_total_days", "object_reliability",
        "point_reliability",
    ]
    if train_pseudo is None or train_pseudo.empty or not object_reliability:
        return {}, pd.DataFrame(columns=columns)
    work = train_pseudo.copy()
    work["object_id"] = work["object_id"].astype(str)
    work = work[work["object_id"].isin(set(object_reliability))].copy()
    if work.empty:
        return {}, pd.DataFrame(columns=columns)
    frame = train_frame.copy()
    frame["object_id"] = frame["object_id"].astype(str)
    norms = (
        frame[frame["object_id"].isin(set(object_reliability))]
        .groupby("object_id")["mjd"]
        .agg(["min", "max"])
    )
    work["t0"] = work["object_id"].map(norms["min"])
    work["span"] = (
        work["object_id"].map(norms["max"])
        - work["object_id"].map(norms["min"])
    ).clip(lower=1.0)
    work = work.dropna(subset=["t0", "span", "mjd", "flux_norm", "pred_var"])
    work = (
        work.sort_values(["object_id", "pred_var", "mjd"])
        .groupby("object_id", sort=False)
        .head(int(cfg.block8_fix9_aux_max_points_per_object))
        .copy()
    )
    if work.empty:
        return {}, pd.DataFrame(columns=columns)
    variance_scale = max(float(work["pred_var"].median()), 1e-6)
    work["time_norm"] = ((work["mjd"] - work["t0"]) / work["span"]).clip(0.0, 1.0)
    work["gap_total_days"] = (
        pd.to_numeric(work.get("gap_l", 0.0), errors="coerce").fillna(0.0)
        + pd.to_numeric(work.get("gap_r", 0.0), errors="coerce").fillna(0.0)
    )
    work["object_reliability"] = work["object_id"].map(object_reliability).astype(float)
    uncertainty_weight = np.exp(-work["pred_var"].astype(float) / variance_scale)
    gap_weight = np.exp(
        -work["gap_total_days"].astype(float) / max(2.0 * cfg.max_gap_days, 1e-6)
    )
    work["point_reliability"] = (
        work["object_reliability"] * uncertainty_weight * gap_weight
    ).clip(0.01, 1.0)
    work = work[columns].reset_index(drop=True)
    store = {}
    for object_id, group in work.groupby("object_id", sort=False):
        store[str(object_id)] = {
            "time_norm": group["time_norm"].to_numpy(np.float32),
            "band_index": group["passband"].map(BAND2IDX).to_numpy(np.int64),
            "target": group["flux_norm"].to_numpy(np.float32),
            "weight": group["point_reliability"].to_numpy(np.float32),
        }
    return store, work


def _set_fix9_candidate_seed(seed):
    random.seed(int(seed))
    np.random.seed(int(seed) % (2**32))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _block8_proximal_penalty(parameters, references):
    numerator = torch.zeros((), device=parameters[0].device)
    denominator = torch.zeros((), device=parameters[0].device)
    for parameter, reference in zip(parameters, references):
        numerator = numerator + (parameter - reference).square().sum()
        denominator = denominator + reference.square().sum()
    return numerator / denominator.clamp_min(1e-8)


def _block8_pseudo_auxiliary_loss(dec, latent_mean, object_ids, pseudo_store, device):
    weighted_errors = []
    weights = []
    n_points = 0
    for batch_index, object_id in enumerate(object_ids):
        target = pseudo_store.get(str(object_id)) if pseudo_store else None
        if target is None or len(target["target"]) == 0:
            continue
        query_times = torch.tensor(
            target["time_norm"], dtype=torch.float32, device=device
        )[None, :]
        prediction = dec(latent_mean[batch_index : batch_index + 1], query_times)[0]
        band_index = torch.tensor(
            target["band_index"], dtype=torch.long, device=device
        )
        point_index = torch.arange(len(band_index), device=device)
        point_prediction = prediction[point_index, band_index]
        point_target = torch.tensor(
            target["target"], dtype=torch.float32, device=device
        )
        point_weight = torch.tensor(
            target["weight"], dtype=torch.float32, device=device
        )
        weighted_errors.append((point_prediction - point_target).square() * point_weight)
        weights.append(point_weight)
        n_points += int(len(band_index))
    if not weighted_errors:
        return torch.zeros((), device=device), 0
    return torch.cat(weighted_errors).sum() / torch.cat(weights).sum().clamp_min(1e-6), n_points


def train_fix9_imputer_candidate(
    rec,
    dec,
    train_loader,
    val_loader,
    device,
    candidate_name,
    pseudo_store=None,
    training_seed=0,
    em_round=None,
    deadline_epoch=None,
):
    """Train C1/C2 from the same accepted model using aligned masked MSE.

    v8-S2: training masks. fix9 used base seed cfg.block8_fix9_train_mask_seed
    for EVERY round (iteration i -> base + 100003*(i-1)), so every round saw the
    same masks (only the data order changed via training_seed). v8
    (cfg.block8_train_mask_per_round and em_round given): base =
    stable_seed(cfg.block8_fix9_train_mask_seed, em_round).
    Inner best-iteration uses block8_validation_mask_seeds()[0]; the returned
    metrics are the multi-mask mean over block8_validation_mask_seeds()
    (selection masks in v8; fix9 included the reporting mask 20260621).
    v8-S13: ``deadline_epoch`` stops after the current iteration.
    """
    validation_seeds = block8_validation_mask_seeds()
    if cfg.block8_train_mask_per_round and em_round is not None:
        train_mask_base = stable_seed(cfg.block8_fix9_train_mask_seed, f"round:{int(em_round)}")
    else:
        train_mask_base = int(cfg.block8_fix9_train_mask_seed)
    stopped_by_deadline = False
    _set_fix9_candidate_seed(training_seed)
    candidate_rec = deepcopy(rec).to(device)
    candidate_dec = deepcopy(dec).to(device)
    parameters = list(candidate_rec.parameters()) + list(candidate_dec.parameters())
    references = [parameter.detach().clone() for parameter in parameters]
    optimizer = optim.Adam(parameters, lr=cfg.block8_fix9_candidate_lr)
    best_mse = float("inf")
    best_iteration = 0
    best_rec_state = deepcopy(candidate_rec.state_dict())
    best_dec_state = deepcopy(candidate_dec.state_dict())
    history = []
    use_auxiliary = bool(pseudo_store)

    for iteration in range(1, int(cfg.block8_fix9_candidate_iters) + 1):
        candidate_rec.train()
        candidate_dec.train()
        totals = {"loss": 0.0, "real": 0.0, "aux": 0.0, "prox": 0.0}
        n_batches = 0
        n_aux_points = 0
        train_seed = int(train_mask_base + 100003 * (iteration - 1))  # v8-S2
        for batch, object_ids in tqdm(
            train_loader,
            desc=f"Fix9 {candidate_name} {iteration}/{cfg.block8_fix9_candidate_iters}",
            leave=False,
        ):
            batch = batch.to(device)
            truth = batch[:, :, :DIM]
            observed_mask = batch[:, :, DIM:2 * DIM]
            times = batch[:, :, -1]
            holdout = make_fixed_interpolation_mask(
                batch, object_ids, seed_base=train_seed
            )
            if float(holdout.sum().detach().cpu()) <= 0:
                continue
            context_mask = observed_mask * (1.0 - holdout)
            context_data = truth * context_mask
            encoded = candidate_rec(
                torch.cat((context_data, context_mask), dim=2), times
            )
            latent_mean = encoded[:, :, :cfg.latent_dim]
            prediction = candidate_dec(latent_mean, times)
            real_loss = (
                (prediction - truth).square() * holdout
            ).sum() / holdout.sum().clamp_min(1.0)
            auxiliary_loss, aux_points = _block8_pseudo_auxiliary_loss(
                candidate_dec, latent_mean, object_ids, pseudo_store, device
            )
            proximal_loss = _block8_proximal_penalty(parameters, references)
            loss = (
                real_loss
                + float(cfg.block8_fix9_aux_weight) * auxiliary_loss
                + float(cfg.block8_fix9_proximal_weight) * proximal_loss
            )
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(parameters, cfg.grad_clip)
            optimizer.step()
            totals["loss"] += float(loss.detach().cpu())
            totals["real"] += float(real_loss.detach().cpu())
            totals["aux"] += float(auxiliary_loss.detach().cpu())
            totals["prox"] += float(proximal_loss.detach().cpu())
            n_batches += 1
            n_aux_points += int(aux_points)

        primary_seed = int(validation_seeds[0])  # v8-S2
        val_metrics = evaluate_masked_interpolation(
            candidate_rec, candidate_dec, val_loader, device, seed_base=primary_seed
        )
        row = {
            "candidate": candidate_name,
            "iteration": iteration,
            "train_total_loss": totals["loss"] / max(n_batches, 1),
            "train_real_masked_mse": totals["real"] / max(n_batches, 1),
            "train_auxiliary_mse": totals["aux"] / max(n_batches, 1),
            "train_proximal_penalty": totals["prox"] / max(n_batches, 1),
            "train_auxiliary_points": int(n_aux_points),
            "uses_auxiliary_feedback": bool(use_auxiliary),
            **{f"val_{key}": value for key, value in val_metrics.items()},
            "train_mask_seed": int(train_seed),
            "stopped_by_deadline": False,
        }
        history.append(row)
        print(row)
        if val_metrics["masked_mse"] < best_mse - cfg.min_delta:
            best_mse = float(val_metrics["masked_mse"])
            best_iteration = int(iteration)
            best_rec_state = deepcopy(candidate_rec.state_dict())
            best_dec_state = deepcopy(candidate_dec.state_dict())
        if _deadline_passed(deadline_epoch):  # v8-S13
            stopped_by_deadline = True
            row["stopped_by_deadline"] = True
            break

    candidate_rec.load_state_dict(best_rec_state)
    candidate_dec.load_state_dict(best_dec_state)
    multi_metrics = evaluate_masked_interpolation_multi(
        candidate_rec,
        candidate_dec,
        val_loader,
        device,
        seed_bases=validation_seeds,  # v8-S2
    )
    result = {
        "name": candidate_name,
        "available": True,
        "stopped_by_deadline": bool(stopped_by_deadline),
        "best_iteration": int(best_iteration),
        "metrics": multi_metrics,
        "rec_state_dict": deepcopy(best_rec_state),
        "dec_state_dict": deepcopy(best_dec_state),
        "history": pd.DataFrame(history),
    }
    del candidate_rec, candidate_dec
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def select_fix9_block8_candidate(baseline_metrics, candidates):
    """Pure deterministic C0/C1/C2 selection used by runtime and tests."""
    evaluated = []
    for candidate in candidates:
        if not candidate.get("available", False):
            continue
        metrics = candidate["metrics"]
        mse_improved = bool(
            metrics["masked_mse"]
            < baseline_metrics["masked_mse"]
            - cfg.block8_imputer_min_mse_improvement
        )
        mae_guard = bool(
            metrics["masked_mae"]
            <= baseline_metrics["masked_mae"]
            + cfg.block8_imputer_max_mae_degradation
        )
        band_degradations = []
        for band in BANDS:
            key = f"band_{band}_mse"
            baseline_band = float(baseline_metrics.get(key, np.nan))
            candidate_band = float(metrics.get(key, np.nan))
            if np.isfinite(baseline_band) and baseline_band > 0 and np.isfinite(candidate_band):
                band_degradations.append(candidate_band / baseline_band - 1.0)
        worst_band_degradation = max(band_degradations) if band_degradations else 0.0
        band_guard = bool(
            worst_band_degradation <= cfg.block8_fix9_max_band_mse_degradation
        )
        candidate["mse_improved"] = mse_improved
        candidate["mae_guard"] = mae_guard
        candidate["band_guard"] = band_guard
        candidate["worst_band_mse_degradation"] = float(worst_band_degradation)
        candidate["eligible"] = bool(mse_improved and mae_guard and band_guard)
        evaluated.append(candidate)
    eligible = [candidate for candidate in evaluated if candidate["eligible"]]
    if not eligible:
        return {
            "accepted": False,
            "selected_candidate": "C0_no_update",
            "selected_iteration": 0,
            "selected_metrics": dict(baseline_metrics),
            "selected": None,
            "evaluated": evaluated,
        }
    selected = min(eligible, key=lambda item: item["metrics"]["masked_mse"])
    return {
        "accepted": True,
        "selected_candidate": selected["name"],
        "selected_iteration": int(selected["best_iteration"]),
        "selected_metrics": dict(selected["metrics"]),
        "selected": selected,
        "evaluated": evaluated,
    }


def run_fix9_block8_candidates(
    rec,
    dec,
    train_loader,
    val_loader,
    device,
    pseudo_store,
    em_round,
    deadline_epoch=None,
):
    """Run fair C0/C1/C2 candidates and load only a validated improvement.

    C2 is trained only when ``pseudo_store`` is non-empty; with an empty/None
    store the decision is between C0 and C1 (C1-only arms of E1).
    v8-S2: baseline/acceptance on block8_validation_mask_seeds() (selection
    masks); per-round training masks (see train_fix9_imputer_candidate).
    v8-S13: ``deadline_epoch`` is forwarded; C2 is skipped when the deadline has
    passed after C1; decision["stopped_by_deadline"] records it.
    """
    baseline_metrics = evaluate_masked_interpolation_multi(
        rec,
        dec,
        val_loader,
        device,
        seed_bases=block8_validation_mask_seeds(),  # v8-S2
    )
    shared_seed = int(cfg.seed + 1009 * int(em_round))
    c1 = train_fix9_imputer_candidate(
        rec,
        dec,
        train_loader,
        val_loader,
        device,
        candidate_name="C1_real_masked",
        pseudo_store=None,
        training_seed=shared_seed,
        em_round=em_round,
        deadline_epoch=deadline_epoch,
    )
    candidates = [c1]
    stopped_by_deadline = bool(c1.get("stopped_by_deadline", False))
    c2_skipped_by_deadline = False
    if pseudo_store and _deadline_passed(deadline_epoch):
        c2_skipped_by_deadline = True
        stopped_by_deadline = True
    elif pseudo_store:
        c2 = train_fix9_imputer_candidate(
            rec,
            dec,
            train_loader,
            val_loader,
            device,
            candidate_name="C2_reliability_auxiliary",
            pseudo_store=pseudo_store,
            training_seed=shared_seed,
            em_round=em_round,
            deadline_epoch=deadline_epoch,
        )
        candidates.append(c2)
        stopped_by_deadline = stopped_by_deadline or bool(c2.get("stopped_by_deadline", False))
    decision = select_fix9_block8_candidate(baseline_metrics, candidates)
    decision["stopped_by_deadline"] = bool(stopped_by_deadline)  # v8-S13
    decision["c2_skipped_by_deadline"] = bool(c2_skipped_by_deadline)
    decision["c2_trained"] = any(c["name"].startswith("C2") for c in candidates)
    decision["validation_mask_seeds"] = tuple(block8_validation_mask_seeds())
    if decision["accepted"]:
        rec.load_state_dict(decision["selected"]["rec_state_dict"])
        dec.load_state_dict(decision["selected"]["dec_state_dict"])
    history_frames = []
    baseline_row = {
        "candidate": "C0_no_update",
        "iteration": 0,
        "uses_auxiliary_feedback": False,
        **{f"val_{key}": value for key, value in baseline_metrics.items()},
    }
    history_frames.append(pd.DataFrame([baseline_row]))
    history_frames.extend(candidate["history"] for candidate in candidates)
    history = pd.concat(history_frames, ignore_index=True, sort=False)
    return rec, dec, history, baseline_metrics, decision


def classifier_mask_reliability_loss(output, batch):
    """Reliability-aware focal classification loss.

    Fixes two earlier problems:
    1) pseudo-points are represented but cannot dominate real observations;
    2) the rare positive class receives more attention via focal loss.
    """
    logits = output["logits"]
    labels = batch["labels"]
    per_object_ce = F.cross_entropy(logits, labels, reduction="none")

    if cfg.use_focal_loss:
        pt = torch.exp(-per_object_ce).clamp(1e-6, 1.0)
        alpha = torch.where(
            labels == 1,
            torch.tensor(cfg.focal_alpha_pos, device=logits.device),
            torch.tensor(cfg.focal_alpha_neg, device=logits.device),
        )
        per_object_ce = alpha * (1.0 - pt).pow(cfg.focal_gamma) * per_object_ce

    class_multiplier = torch.where(
        labels == 1,
        torch.tensor(cfg.positive_class_loss_multiplier, device=logits.device),
        torch.tensor(1.0, device=logits.device),
    )
    per_object_ce = per_object_ce * class_multiplier

    valid = (~batch["padding_mask"]).float()
    mean_reliability = (
        batch["reliability"] * valid
    ).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
    object_weight = cfg.em_object_loss_floor + (
        1.0 - cfg.em_object_loss_floor
    ) * mean_reliability
    # v8-S7.1: per-object sample_weight (1 for real objects, r_fake for fakes,
    # whose input reliability is 1 so their fix9 factor is exactly 1).
    # Legacy datasets give sample_weight = 1 everywhere -> fix9 loss.
    sample_weight = batch.get("sample_weight")
    if sample_weight is not None:
        object_weight = object_weight * sample_weight.to(object_weight.dtype)
    return (per_object_ce * object_weight).sum() / object_weight.sum().clamp_min(1e-6)


def train_classifier_em(
    train_loader,
    val_loader,
    device,
    name,
    model=None,
    epochs=None,
    learning_rate=None,
    deadline_epoch=None,
):
    """Train Model C with reliability-aware focal loss and PR/F2 monitoring.

    Early stopping: cfg.classifier_patience epochs without monitor-score
    improvement (> 1e-4); the best-monitor epoch state is restored at the end.
    v8-S13: ``deadline_epoch`` stops after the current epoch (best state still
    restored); history column ``stopped_by_deadline``.
    """
    if model is None:
        model = maybe_data_parallel(ReliabilityModelC().to(device))
    epochs = epochs or cfg.classifier_epochs
    learning_rate = learning_rate or cfg.classifier_lr
    optimizer = optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=cfg.classifier_weight_decay,
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-5
    )
    best_score = -float("inf")
    best_state = deepcopy(unwrap_model(model).state_dict())
    no_improve = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        count = 0
        for batch in tqdm(
            train_loader,
            desc=f"{name} epoch {epoch}/{epochs}",
            leave=False,
        ):
            batch = move_classifier_batch(batch, device)
            output = model(batch)
            loss = classifier_mask_reliability_loss(output, batch)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            running_loss += float(loss.detach().cpu()) * len(batch["labels"])
            count += len(batch["labels"])

        _, val_labels, val_probs, val_var, val_ent = classifier_probabilities(
            model, val_loader, device, mc_runs=1, temperature=1.0
        )
        val_threshold, _ = choose_validation_threshold(val_labels, val_probs)
        val_metrics = binary_metrics(val_labels, val_probs, val_threshold)
        monitor_score = block7_classifier_loop_score(
            {
                "val_pr_auc": val_metrics["pr_auc"],
                "val_f2": val_metrics["f2"],
                "val_recall": val_metrics["recall"],
                "val_f1": val_metrics["f1"],
                "val_precision": val_metrics["precision"],
                "val_brier": val_metrics["brier"],
                "val_positive_rate": val_metrics["positive_rate"],
            }
        )
        scheduler.step(monitor_score)
        row = {
            "model": name,
            "epoch": epoch,
            "train_loss": running_loss / max(count, 1),
            "val_auc": val_metrics["roc_auc"],
            "val_pr_auc": val_metrics["pr_auc"],
            "val_f1": val_metrics["f1"],
            "val_f2": val_metrics["f2"],
            "val_recall": val_metrics["recall"],
            "val_precision": val_metrics["precision"],
            "val_threshold": val_threshold,
            "val_entropy_mean": float(np.mean(val_ent)),
            "monitor_score": monitor_score,
            "lr": optimizer.param_groups[0]["lr"],
            "stopped_by_deadline": False,  # v8-S13
        }
        history.append(row)
        print(row)

        if monitor_score > best_score + 1e-4:
            best_score = monitor_score
            best_state = deepcopy(unwrap_model(model).state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= cfg.classifier_patience:
                print(f"{name}: early stopping")
                break
        if _deadline_passed(deadline_epoch):  # v8-S13
            history[-1]["stopped_by_deadline"] = True
            print(f"{name}: stopped by deadline")
            break

    load_unwrapped_state(model, best_state)
    return model, pd.DataFrame(history)


def make_confidence_map_from_entropy(object_ids, entropy):
    max_entropy = math.log(2.0)
    return {
        str(object_id): float(
            np.clip(1.0 - float(ent) / max_entropy,
                    cfg.em_confidence_floor,
                    1.0)
        )
        for object_id, ent in zip(object_ids, entropy)
    }


def summarize_pseudo_uncertainty(pseudo_frame, prefix):
    if pseudo_frame is None or pseudo_frame.empty:
        return {
            f"{prefix}_pseudo_count": 0,
            f"{prefix}_pred_var_mean": np.nan,
            f"{prefix}_pred_var_median": np.nan,
            f"{prefix}_pred_var_q75": np.nan,
            f"{prefix}_gap_mean": np.nan,
            f"{prefix}_gap_median": np.nan,
        }
    min_gap = np.minimum(
        pseudo_frame["gap_l"].to_numpy(np.float32),
        pseudo_frame["gap_r"].to_numpy(np.float32),
    )
    return {
        f"{prefix}_pseudo_count": int(len(pseudo_frame)),
        f"{prefix}_pred_var_mean": float(pseudo_frame["pred_var"].mean()),
        f"{prefix}_pred_var_median": float(pseudo_frame["pred_var"].median()),
        f"{prefix}_pred_var_q75": float(pseudo_frame["pred_var"].quantile(0.75)),
        f"{prefix}_gap_mean": float(np.mean(min_gap)),
        f"{prefix}_gap_median": float(np.median(min_gap)),
    }


def summarize_classifier_uncertainty(entropy, variance, prefix):
    return {
        f"{prefix}_entropy_mean": float(np.mean(entropy)),
        f"{prefix}_entropy_median": float(np.median(entropy)),
        f"{prefix}_mc_variance_mean": float(np.mean(variance)),
        f"{prefix}_mc_variance_median": float(np.median(variance)),
    }


# ============================================================
# Block 7: Imbalance-aware fake trajectory generation
# ============================================================
def infer_block7_minority_label(log_frame, object_ids=None):
    """Infer the minority target label from object-level counts."""
    frame = log_frame.copy()
    frame["object_id"] = frame["object_id"].astype(str)
    if object_ids is not None:
        wanted = set(str(x) for x in object_ids)
        frame = frame[frame["object_id"].isin(wanted)]
    counts = frame.groupby("target")["object_id"].nunique().sort_values()
    if counts.empty:
        return 1
    return int(counts.index[0])


def _empty_block7_fake_summary():
    return {
        "block7_hard_objects": 0,  # backward-compatible name; equals source count in fix4
        "block7_source_objects": 0,
        "block7_candidate_fake_objects": 0,
        "block7_candidate_fake_rows": 0,
        "block7_accepted_fake_objects": 0,
        "block7_accepted_fake_rows": 0,
        "block7_fake_bank_objects": 0,
        "block7_fake_bank_rows": 0,
        "block7_fake_reliability_mean": np.nan,
        "block7_fake_var_mean": np.nan,
        "block7_fake_shape_corr_mean": np.nan,
        "block7_usefulness_kept_objects": 0,
        "block7_usefulness_rejected_objects": 0,
        "block7_classifier_usefulness_mean": np.nan,
        "block7_classifier_label_consistency_mean": np.nan,
        "block7_minority_label": np.nan,
        "block7_generator_feedback_objects": 0,
        "block7_generator_feedback_score_mean": np.nan,
        "block7_inner_iters_completed": 0,
        "block7_inner_best_score": np.nan,
        "block7_inner_last_score": np.nan,
        "block7_inner_no_improve": 0,
        "block7_inner_stop_reason": "",
    }


def _safe_corr_np(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return 0.0
    a = a[ok]
    b = b[ok]
    if np.std(a) <= 1e-8 or np.std(b) <= 1e-8:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


@torch.no_grad()
def build_block7_class_latent_bank(
    rec, train_frame, train_log, train_object_ids, device, rng
):
    """Encode real training objects into per-class latent banks for Block 7."""
    log_index = train_log.copy()
    log_index["object_id"] = log_index["object_id"].astype(str)
    log_index = log_index.set_index("object_id")
    wanted = [str(oid) for oid in train_object_ids if str(oid) in log_index.index]
    frame = train_frame[train_frame["object_id"].astype(str).isin(wanted)].copy()
    groups = {
        oid: group.sort_values("mjd").reset_index(drop=True)
        for oid, group in frame.groupby("object_id", sort=False)
    }
    ids_by_label = {0: [], 1: []}
    for oid in wanted:
        if oid not in groups:
            continue
        label = int(log_index.loc[oid].get("target", 0))
        if label in ids_by_label:
            ids_by_label[label].append(oid)

    bank = {0: [], 1: []}
    stats = {}
    for label, ids in ids_by_label.items():
        if len(ids) > cfg.fake_class_bank_max_per_class:
            ids = list(
                rng.choice(
                    np.asarray(ids, dtype=object),
                    size=cfg.fake_class_bank_max_per_class,
                    replace=False,
                )
            )
        for oid in ids:
            try:
                rows, mean, logvar, _, _ = encode_object(
                    rec, groups[oid], device
                )
            except Exception:
                continue
            if len(rows) < 3:
                continue
            bank[label].append(
                {
                    "object_id": oid,
                    "mean": mean.detach().cpu(),
                    "logvar": logvar.detach().cpu(),
                }
            )
        if bank[label]:
            means = torch.cat([item["mean"] for item in bank[label]], dim=0)
            center = means.mean(dim=0, keepdim=True)
            scale = means.std(dim=0, keepdim=True).clamp_min(0.05)
            stats[label] = {
                "center": center,
                "scale": scale,
                "n": len(bank[label]),
            }
    return bank, stats


def select_block7_minority_sources(
    object_ids,
    labels,
    probabilities=None,
    entropy=None,
    threshold=None,
    minority_label=None,
):
    """Select all minority-class training objects as Block 7 fake sources.

    In fix4, class imbalance itself defines the hard class. Therefore every
    training object with target == minority_label is a source candidate for fake
    trajectory generation. Classifier probabilities/entropy are optional
    diagnostics only; they no longer decide which source objects are used.
    """
    if object_ids is None or len(object_ids) == 0:
        return pd.DataFrame()
    labels_arr = np.asarray(labels, dtype=np.int64)
    if minority_label is None or int(minority_label) < 0:
        values, counts = np.unique(labels_arr, return_counts=True)
        minority_label = int(values[np.argmin(counts)]) if len(values) else 1
    minority_label = int(minority_label)
    n_items = len(labels_arr)

    if probabilities is None:
        probabilities_arr = np.full(n_items, np.nan, dtype=np.float64)
    else:
        probabilities_arr = np.asarray(probabilities, dtype=np.float64)
        if len(probabilities_arr) != n_items:
            probabilities_arr = np.full(n_items, np.nan, dtype=np.float64)

    if entropy is None:
        entropy_arr = np.full(n_items, np.nan, dtype=np.float64)
    else:
        entropy_arr = np.asarray(entropy, dtype=np.float64)
        if len(entropy_arr) != n_items:
            entropy_arr = np.full(n_items, np.nan, dtype=np.float64)

    threshold_value = float(threshold) if threshold is not None and np.isfinite(threshold) else np.nan
    if np.isfinite(threshold_value):
        prediction = (probabilities_arr >= threshold_value).astype(int)
    else:
        prediction = np.full(n_items, -1, dtype=np.int64)

    frame = pd.DataFrame(
        {
            "object_id": [str(x) for x in object_ids],
            "target": labels_arr,
            "probability_tde": probabilities_arr,
            "predictive_entropy": entropy_arr,
            "prediction": prediction,
        }
    )
    frame["is_rare"] = frame["target"] == minority_label
    sources = frame[frame["is_rare"]].copy() if cfg.block7_minority_only else frame.copy()
    if sources.empty:
        return pd.DataFrame()

    # Backward-compatible diagnostics for existing reports. These columns no
    # longer control source selection in fix4.
    sources["rare_missed"] = (
        sources["prediction"].ge(0) & (sources["prediction"] != sources["target"])
    )
    sources["high_entropy"] = False
    sources["near_boundary"] = False
    sources["hard_object"] = sources["is_rare"]
    sources["minority_source"] = sources["is_rare"]
    sources["source_selection"] = "all_minority_by_target"
    sources["priority"] = 1.0
    sources["minority_label"] = minority_label
    sources = sources.sort_values("object_id").reset_index(drop=True)
    if cfg.fake_max_hard_objects_per_round and cfg.fake_max_hard_objects_per_round > 0:
        sources = sources.head(cfg.fake_max_hard_objects_per_round).reset_index(drop=True)
    return sources

def _add_same_band_fake_gaps(frame):
    if frame.empty:
        return frame
    out = frame.sort_values(["object_id", "mjd", "passband"]).copy()
    out["gap_l"] = 0.0
    out["gap_r"] = 0.0
    for _, group in out.groupby(["object_id", "passband"], sort=False):
        indices = group.sort_values("mjd").index.to_list()
        times = out.loc[indices, "mjd"].to_numpy(np.float64)
        for local_index, row_index in enumerate(indices):
            if local_index > 0:
                out.loc[row_index, "gap_l"] = float(times[local_index] - times[local_index - 1])
            if local_index + 1 < len(indices):
                out.loc[row_index, "gap_r"] = float(times[local_index + 1] - times[local_index])
    return out.reset_index(drop=True)


@torch.no_grad()
def generate_fake_trajectories(
    rec,
    dec,
    train_frame,
    train_log,
    hard_df,
    device,
    round_name,
    train_object_ids=None,
    minority_label=None,
    generator_feedback=None,
):
    """Generate complete fake light-curve variants from minority source objects.

    Block 7 is intentionally different from pseudo-point generation. It creates
    object-level synthetic trajectories from class-consistent mTAN latent
    perturbations, then later filters them before classifier retraining.
    """
    if hard_df is None or hard_df.empty:
        return pd.DataFrame()
    if minority_label is None or int(minority_label) < 0:
        minority_label = infer_block7_minority_label(train_log, train_object_ids)
    minority_label = int(minority_label)
    generator_feedback = generator_feedback or {}
    rec.eval()
    dec.eval()
    wanted = set(hard_df["object_id"].astype(str))
    source_groups = {
        oid: group.sort_values("mjd").reset_index(drop=True)
        for oid, group in train_frame[
            train_frame["object_id"].isin(wanted)
        ].groupby("object_id", sort=False)
    }
    log_index = train_log.copy()
    log_index["object_id"] = log_index["object_id"].astype(str)
    log_index = log_index.set_index("object_id")
    hard_index = hard_df.set_index("object_id")
    rng_seed = (cfg.seed + zlib.crc32(str(round_name).encode("utf-8"))) % (2**32)
    rng = np.random.default_rng(rng_seed)
    bank_ids = train_object_ids if train_object_ids is not None else wanted
    class_bank, class_stats = build_block7_class_latent_bank(
        rec, train_frame, train_log, bank_ids, device, rng
    )
    records = []

    for object_id, original_rows in tqdm(
        source_groups.items(), desc=f"Block7 fake trajectories | {round_name}"
    ):
        object_id = str(object_id)
        if len(original_rows) < 3 or object_id not in log_index.index:
            continue
        label = int(log_index.loc[object_id].get("target", 0))
        if cfg.block7_minority_only and label != minority_label:
            continue
        feedback = generator_feedback.get(object_id, {})
        feedback_score = float(feedback.get("score", 0.5))
        if not np.isfinite(feedback_score):
            feedback_score = 0.5
        feedback_score = float(np.clip(feedback_score, 0.0, 1.0))
        n_fake = int(cfg.fake_max_per_object)
        if label == minority_label:
            n_fake *= int(cfg.fake_minority_multiplier)
        if cfg.block7_minority_only:
            n_fake = max(1, int(cfg.fake_max_per_object) * int(cfg.fake_minority_multiplier))
        if feedback_score >= cfg.block7_feedback_extra_fake_min_score:
            n_fake += 1
        elif feedback_score < cfg.block7_feedback_low_score:
            n_fake = max(1, n_fake - 1)
        rows, mean, logvar, t0, span = encode_object(rec, original_rows, device)
        if len(rows) > cfg.classifier_max_seq_len:
            keep = np.linspace(
                0, len(rows) - 1, cfg.classifier_max_seq_len
            ).round().astype(int)
            rows = rows.iloc[keep].reset_index(drop=True)
        base_mjd_all = rows["mjd"].to_numpy(np.float32)
        base_flux_all = rows["flux_norm"].to_numpy(np.float32)
        band_idx_all = rows["passband"].map(BAND2IDX).fillna(0).to_numpy(np.int64)
        band_names_all = rows["passband"].astype(str).to_numpy()
        # v8-S7.2: source real flux_err_norm per band, resampled for the fakes.
        source_err_by_band = {}
        if "flux_err_norm" in rows.columns:
            for band_name, band_rows in rows.groupby("passband", sort=False):
                values = pd.to_numeric(band_rows["flux_err_norm"], errors="coerce").to_numpy(np.float64)
                values = values[np.isfinite(values)]
                if len(values):
                    source_err_by_band[str(band_name)] = values
        mjd_span = max(float(base_mjd_all.max() - base_mjd_all.min()), 1.0)
        hard_row = hard_index.loc[object_id] if object_id in hard_index.index else {}
        source_prob = float(getattr(hard_row, "get", lambda k, d=None: d)("probability_tde", np.nan))
        source_entropy = float(getattr(hard_row, "get", lambda k, d=None: d)("predictive_entropy", np.nan))

        for fake_index in range(n_fake):
            class_items = class_bank.get(label, [])
            class_stat = class_stats.get(label)
            has_class_bank = (
                class_stat is not None
                and len(class_items) >= cfg.fake_min_class_bank_size
            )
            if has_class_bank:
                guide = class_items[int(rng.integers(0, len(class_items)))]
                guide_mean = guide["mean"].to(device)
                guide_logvar = guide["logvar"].to(device)
                class_center = class_stat["center"].to(device)
                class_scale = class_stat["scale"].to(device)
                mix = float(cfg.fake_class_mix_weight)
                # If earlier fake variants from this source were weak, pull the
                # next latent sample closer to the class-consistent region.
                mix = float(
                    np.clip(
                        mix
                        + cfg.block7_feedback_mix_boost
                        * max(0.0, 0.5 - feedback_score),
                        0.0,
                        0.85,
                    )
                )
                latent_base = (1.0 - mix) * mean + mix * guide_mean
                latent_logvar = (1.0 - mix) * logvar + mix * guide_logvar
                class_neighbor_id = guide["object_id"]
                class_bank_size = int(class_stat["n"])
            else:
                latent_base = mean
                latent_logvar = logvar
                class_center = mean
                class_scale = torch.exp(0.5 * logvar).clamp_min(0.05)
                class_neighbor_id = object_id
                class_bank_size = len(class_items)
                mix = 0.0

            noise_multiplier = (
                cfg.block7_feedback_noise_floor
                + (cfg.block7_feedback_noise_ceiling - cfg.block7_feedback_noise_floor)
                * feedback_score
            )
            noise_scale = float(cfg.fake_latent_noise_scale * noise_multiplier)
            eps = torch.randn_like(latent_base) * noise_scale
            latent = latent_base + eps * torch.exp(0.5 * latent_logvar)
            source_scale = torch.exp(0.5 * logvar).clamp_min(0.05)
            latent_distance = float(
                torch.sqrt(
                    torch.mean(((latent - mean) / source_scale).detach() ** 2)
                ).cpu().item()
            )
            class_center_distance = float(
                torch.sqrt(
                    torch.mean(((latent - class_center) / class_scale).detach() ** 2)
                ).cpu().item()
            )
            shift = rng.uniform(
                -cfg.fake_time_shift_max,
                cfg.fake_time_shift_max,
            ) * mjd_span
            jitter = rng.normal(
                0.0,
                cfg.fake_time_jitter_std * mjd_span,
                size=len(base_mjd_all),
            ).astype(np.float32)
            fake_mjd = base_mjd_all + shift + jitter
            raw_query_norm = ((fake_mjd - t0) / span).astype(np.float32)
            keep_points = np.ones(len(fake_mjd), dtype=bool)
            if cfg.fake_time_drop_out_of_range:
                # v8-S7.3: drop points shifted outside the encoded window instead
                # of clipping them onto t=0/1 (fix9 clip created duplicate query
                # times with identical decoded flux).
                inside = (raw_query_norm >= 0.0) & (raw_query_norm <= 1.0)
                if inside.sum() >= 3:
                    keep_points = inside
            fake_mjd = fake_mjd[keep_points]
            base_mjd = base_mjd_all[keep_points]
            base_flux = base_flux_all[keep_points]
            band_idx = band_idx_all[keep_points]
            band_names = band_names_all[keep_points]
            if cfg.fake_time_drop_out_of_range:
                query_norm_np = raw_query_norm[keep_points].astype(np.float32)
            else:
                query_norm_np = np.clip(raw_query_norm, 0.0, 1.0).astype(np.float32)
            query_norm = torch.tensor(
                query_norm_np[None, :], dtype=torch.float32, device=device
            )
            samples = []
            n_samples = max(2, int(cfg.pseudo_mc_samples // 2))
            for sample_index in range(n_samples):
                if sample_index == 0:
                    latent_sample = latent
                else:
                    latent_sample = latent + (
                        torch.randn_like(latent)
                        * torch.exp(0.5 * logvar)
                        * 0.10
                    )
                samples.append(dec(latent_sample, query_norm)[0])
            stacked = torch.stack(samples, dim=0)
            pred_mean = stacked.mean(dim=0).cpu().numpy()
            pred_var = stacked.var(dim=0, unbiased=False).clamp_min(1e-6).cpu().numpy()
            n_points = len(fake_mjd)
            selected_flux = pred_mean[np.arange(n_points), band_idx]
            selected_var = pred_var[np.arange(n_points), band_idx]
            shape_corr = _safe_corr_np(base_flux, selected_flux)
            fake_var_mean = float(np.mean(selected_var))
            flux_range_ok = bool(
                np.isfinite(selected_flux).all()
                and np.nanmax(np.abs(selected_flux)) <= cfg.fake_flux_abs_max
            )
            fake_id = f"fake_{round_name}_src_{object_id}_n{fake_index}"
            log_row = log_index.loc[object_id]
            fake_flux_err = np.sqrt(selected_var.astype(np.float64))
            if cfg.fake_resample_flux_err and source_err_by_band:
                # v8-S7.2: resample the source's real same-band flux_err_norm
                # (with replacement); separate seeded RNG keeps the main stream intact.
                err_rng = np.random.default_rng(stable_seed(cfg.seed, f"fakeerr:{fake_id}"))
                for point_index in range(n_points):
                    pool = source_err_by_band.get(str(band_names[point_index]))
                    if pool is not None:
                        fake_flux_err[point_index] = float(pool[int(err_rng.integers(0, len(pool)))])
            for row_index in range(n_points):
                record = {
                    "object_id": fake_id,
                    "source_object_id": object_id,
                    "mjd": float(fake_mjd[row_index]),
                    "passband": str(band_names[row_index]),
                    "flux_norm": float(selected_flux[row_index]),
                    "flux_err_norm": float(fake_flux_err[row_index]),
                    "pred_var": float(selected_var[row_index]),
                    "mask": 0.0,
                    "fake_flag": 1.0,
                    "target": label,
                    "minority_label": minority_label,
                    "fake_round": round_name,
                    "fake_index": fake_index,
                    "generator_feedback_score": feedback_score,
                    "generator_noise_scale": noise_scale,
                    "generator_mix_weight": mix,
                    "source_probability": source_prob,
                    "source_entropy": source_entropy,
                    "latent_distance": latent_distance,
                    "class_center_distance": class_center_distance,
                    "class_neighbor_id": class_neighbor_id,
                    "class_bank_size": class_bank_size,
                    "shape_corr": shape_corr,
                    "fake_var_mean": fake_var_mean,
                    "flux_range_ok": flux_range_ok,
                }
                for column in cfg.fake_metadata_columns:
                    record[column] = log_row.get(column, np.nan)
                records.append(record)
    if not records:
        return pd.DataFrame()
    fake_points = _add_same_band_fake_gaps(pd.DataFrame(records))
    return prepare_pseudo_point_frame(fake_points, source_kind="fake_trajectory")


def filter_fake_trajectories(fake_frame):
    """Accept/reweight only plausible and useful Block 7 fake trajectories."""
    summary = _empty_block7_fake_summary()
    if fake_frame is None or fake_frame.empty:
        return pd.DataFrame(), summary
    group = (
        fake_frame.groupby("object_id", sort=False)
        .agg(
            source_object_id=("source_object_id", "first"),
            target=("target", "first"),
            fake_rows=("flux_norm", "size"),
            fake_var_mean=("fake_var_mean", "first"),
            shape_corr=("shape_corr", "first"),
            latent_distance=("latent_distance", "first"),
            class_center_distance=("class_center_distance", "first"),
            flux_range_ok=("flux_range_ok", "first"),
            source_entropy=("source_entropy", "first"),
        )
        .reset_index()
    )
    var_cut = float(group["fake_var_mean"].quantile(cfg.fake_var_quantile))
    if not np.isfinite(var_cut):
        var_cut = float(group["fake_var_mean"].mean())
    var_cut = max(var_cut, 1e-6)
    group["accepted"] = (
        (group["fake_var_mean"] <= var_cut)
        & (group["latent_distance"] <= cfg.fake_latent_distance_max)
        & (group["class_center_distance"] <= cfg.fake_class_center_distance_max)
        & (group["shape_corr"] >= cfg.fake_shape_corr_min)
        & (group["flux_range_ok"].astype(bool))
    )
    accepted_group = group[group["accepted"]].copy()
    if accepted_group.empty:
        summary.update(
            {
                "block7_candidate_fake_objects": int(len(group)),
                "block7_candidate_fake_rows": int(len(fake_frame)),
            }
        )
        return pd.DataFrame(), summary

    shape_quality = (
        (accepted_group["shape_corr"] - cfg.fake_shape_corr_min)
        / max(1.0 - cfg.fake_shape_corr_min, 1e-6)
    ).clip(0.0, 1.0)
    var_quality = np.exp(-accepted_group["fake_var_mean"] / var_cut)
    latent_quality = np.exp(
        -accepted_group["latent_distance"]
        / max(cfg.fake_latent_distance_max, 1e-6)
    )
    class_quality = np.exp(
        -accepted_group["class_center_distance"]
        / max(cfg.fake_class_center_distance_max, 1e-6)
    )
    entropy_quality = (
        accepted_group["source_entropy"].fillna(math.log(2.0) * 0.5)
        / math.log(2.0)
    ).clip(0.20, 1.0)
    reliability = (
        shape_quality
        * var_quality
        * latent_quality
        * class_quality
        * entropy_quality
    )
    accepted_group["fake_reliability"] = np.clip(
        reliability,
        cfg.fake_reliability_floor,
        cfg.fake_reliability_cap,
    )
    reliability_map = accepted_group.set_index("object_id")["fake_reliability"].to_dict()
    accepted = fake_frame[fake_frame["object_id"].isin(reliability_map)].copy()
    accepted["fake_reliability"] = accepted["object_id"].map(reliability_map).astype(float)
    summary.update(
        {
            "block7_candidate_fake_objects": int(len(group)),
            "block7_candidate_fake_rows": int(len(fake_frame)),
            "block7_accepted_fake_objects": int(len(accepted_group)),
            "block7_accepted_fake_rows": int(len(accepted)),
            "block7_fake_reliability_mean": float(accepted_group["fake_reliability"].mean()),
            "block7_fake_var_mean": float(accepted_group["fake_var_mean"].mean()),
            "block7_fake_shape_corr_mean": float(accepted_group["shape_corr"].mean()),
        }
    )
    return accepted.reset_index(drop=True), summary


@torch.no_grad()
def filter_fake_by_classifier_usefulness(
    fake_frame,
    classifier_model,
    train_frame,
    train_log,
    global_stats,
    device,
    threshold,
    temperature,
    round_name,
):
    """Keep useful minority fake trajectories, including hard/boundary cases.

    v8-S5: ``temperature`` may be a float or a Platt dict. v8-S1: MC dropout
    under deterministic_mc(f"fakeuse:{round_name}"). v8-S12: the per-object
    usefulness CSV is written only with cfg.save_debug_csv.
    """
    summary = {
        "block7_usefulness_kept_objects": 0,
        "block7_usefulness_rejected_objects": 0,
        "block7_classifier_usefulness_mean": np.nan,
        "block7_classifier_label_consistency_mean": np.nan,
    }
    if fake_frame is None or fake_frame.empty or classifier_model is None:
        return pd.DataFrame(), summary

    empty_real = train_frame.iloc[0:0].copy()
    fake_dataset = ReliabilitySequenceDataset(
        empty_real,
        train_log,
        [],
        global_stats,
        pseudo_frame=None,
        object_confidence=None,
        fake_frame=fake_frame,
    )
    if len(fake_dataset) == 0:
        return pd.DataFrame(), summary
    fake_loader = make_classifier_loader(fake_dataset, shuffle=False)
    ids, labels, probs, var, entropy = classifier_probabilities(
        classifier_model,
        fake_loader,
        device,
        mc_runs=cfg.fake_usefulness_mc_runs,
        temperature=temperature,
        mc_tag=f"fakeuse:{round_name}",  # v8-S1
    )
    labels = np.asarray(labels, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    entropy = np.asarray(entropy, dtype=np.float64)
    minority_label = int(cfg.block7_minority_label) if int(cfg.block7_minority_label) >= 0 else 1
    label_consistency = np.where(labels == minority_label, probs, 1.0 - probs)
    boundary_score = 1.0 - np.clip(
        np.abs(probs - threshold) / max(cfg.fake_boundary_margin, 1e-6),
        0.0,
        1.0,
    )
    entropy_score = np.clip(entropy / math.log(2.0), 0.0, 1.0)
    hard_minority = ((labels == minority_label) & (probs < threshold)).astype(float)
    usefulness = (
        0.30 * boundary_score
        + 0.25 * entropy_score
        + 0.30 * hard_minority
        + 0.15 * label_consistency
    )
    report = pd.DataFrame(
        {
            "object_id": [str(x) for x in ids],
            "target": labels,
            "classifier_fake_probability": probs,
            "classifier_fake_variance": var,
            "classifier_fake_entropy": entropy,
            "classifier_label_consistency": label_consistency,
            "classifier_boundary_score": boundary_score,
            "classifier_entropy_score": entropy_score,
            "classifier_hard_minority": hard_minority,
            "classifier_usefulness": usefulness,
        }
    )
    standard_keep = (
        (report["classifier_usefulness"] >= cfg.fake_usefulness_min_score)
        & (report["classifier_label_consistency"] >= cfg.fake_min_label_consistency)
    )
    boundary_keep = (
        (report["target"] == minority_label)
        & (report["classifier_boundary_score"] >= cfg.fake_boundary_keep_min_score)
    )
    entropy_keep = (
        (report["target"] == minority_label)
        & (report["classifier_entropy_score"] >= cfg.fake_entropy_keep_min_score)
        & (report["classifier_label_consistency"] >= cfg.fake_min_label_consistency)
    )
    hard_keep = (
        cfg.fake_hard_minority_keep
        & (report["target"] == minority_label)
        & (report["classifier_fake_probability"] < threshold)
    )
    report["keep_fake"] = standard_keep | boundary_keep | entropy_keep | hard_keep
    suffix = str(round_name).replace(" ", "_").replace("/", "_")
    if cfg.save_debug_csv:  # v8-S12
        report.to_csv(out_path(f"{suffix}_fake_usefulness_report.csv"), index=False)
    keep_ids = set(report.loc[report["keep_fake"], "object_id"])
    kept = fake_frame[fake_frame["object_id"].astype(str).isin(keep_ids)].copy()
    if not kept.empty:
        useful_map = report.set_index("object_id")["classifier_usefulness"].to_dict()
        consistency_map = report.set_index("object_id")[
            "classifier_label_consistency"
        ].to_dict()
        prob_map = report.set_index("object_id")[
            "classifier_fake_probability"
        ].to_dict()
        boundary_map = report.set_index("object_id")["classifier_boundary_score"].to_dict()
        hard_map = report.set_index("object_id")["classifier_hard_minority"].to_dict()
        kept["classifier_usefulness"] = kept["object_id"].map(useful_map).astype(float)
        kept["classifier_label_consistency"] = (
            kept["object_id"].map(consistency_map).astype(float)
        )
        kept["classifier_fake_probability"] = (
            kept["object_id"].map(prob_map).astype(float)
        )
        kept["classifier_boundary_score"] = kept["object_id"].map(boundary_map).astype(float)
        kept["classifier_hard_minority"] = kept["object_id"].map(hard_map).astype(float)
        usefulness_weight = (
            0.45
            + 0.35 * kept["classifier_usefulness"]
            + 0.20 * kept["classifier_boundary_score"]
        ).clip(0.45, 1.0)
        kept["fake_reliability"] = (
            kept["fake_reliability"] * usefulness_weight
        ).clip(cfg.fake_reliability_floor, cfg.fake_reliability_cap)

    summary.update(
        {
            "block7_usefulness_kept_objects": int(report["keep_fake"].sum()),
            "block7_usefulness_rejected_objects": int((~report["keep_fake"]).sum()),
            "block7_classifier_usefulness_mean": float(
                report["classifier_usefulness"].mean()
            ),
            "block7_classifier_label_consistency_mean": float(
                report["classifier_label_consistency"].mean()
            ),
        }
    )
    return kept.reset_index(drop=True), summary


def generate_filtered_fake_trajectory_map(
    rec,
    dec,
    train_frame,
    train_log,
    hard_df,
    device,
    round_name,
    train_object_ids=None,
    classifier_model=None,
    global_stats=None,
    threshold=0.5,
    temperature=1.0,
    minority_label=None,
    generator_feedback=None,
    deadline_epoch=None,
):
    """Generate -> quality filter -> classifier-usefulness filter (Block 7).

    v8-S7.5: summary adds per-stage counts (block7_quality_accepted_fake_objects,
    block7_usefulness_kept_objects, block7_final_accepted_fake_objects) and
    r_fake quantiles (block7_fake_reliability_q05..q95).
    v8-S12: candidate/accepted/summary CSVs only with cfg.save_debug_csv.
    v8-S13: if ``deadline_epoch`` has passed before starting, nothing is
    generated and summary["stopped_by_deadline"] = True.
    """
    summary = _empty_block7_fake_summary()
    summary["stopped_by_deadline"] = False
    if _deadline_passed(deadline_epoch):  # v8-S13
        summary["stopped_by_deadline"] = True
        return {"train": pd.DataFrame()}, summary
    if hard_df is None or hard_df.empty:
        return {"train": pd.DataFrame()}, summary
    if minority_label is None or int(minority_label) < 0:
        minority_label = infer_block7_minority_label(train_log, train_object_ids)
    minority_label = int(minority_label)
    summary["block7_hard_objects"] = int(len(hard_df))
    summary["block7_minority_label"] = minority_label
    suffix = str(round_name).replace(" ", "_").replace("/", "_")
    candidates = generate_fake_trajectories(
        rec,
        dec,
        train_frame,
        train_log,
        hard_df,
        device,
        round_name,
        train_object_ids=train_object_ids,
        minority_label=minority_label,
        generator_feedback=generator_feedback,
    )
    if not candidates.empty and cfg.save_debug_csv:  # v8-S12
        candidates.to_csv(out_path(f"{suffix}_candidate_fake_trajectories.csv"), index=False)
    accepted, quality_summary = filter_fake_trajectories(candidates)
    summary.update(quality_summary)
    summary["block7_quality_accepted_fake_objects"] = int(  # v8-S7.5
        accepted["object_id"].nunique() if not accepted.empty else 0
    )
    accepted, usefulness_summary = filter_fake_by_classifier_usefulness(
        accepted,
        classifier_model,
        train_frame,
        train_log,
        global_stats,
        device,
        threshold,
        temperature,
        round_name,
    )
    summary.update(usefulness_summary)
    summary["block7_hard_objects"] = int(len(hard_df))
    summary["block7_source_objects"] = int(len(hard_df))
    summary.update(summarize_fake_reliability(accepted, prefix="block7_fake_reliability"))  # v8-S7.5
    summary["block7_final_accepted_fake_objects"] = int(
        accepted["object_id"].nunique() if not accepted.empty else 0
    )
    if cfg.save_debug_csv:  # v8-S12
        if not accepted.empty:
            accepted.to_csv(out_path(f"{suffix}_accepted_fake_trajectories.csv"), index=False)
        pd.DataFrame([summary]).to_csv(out_path(f"{suffix}_fake_trajectory_summary.csv"), index=False)
    print(
        f"{round_name} Block7 fake trajectories | sources: {summary['block7_source_objects']}",
        f"candidates: {summary['block7_candidate_fake_objects']}",
        f"accepted: {summary['block7_accepted_fake_objects']}",
    )
    return {"train": accepted}, summary


def summarize_fake_reliability(fake_frame, prefix="block7_fake_reliability"):
    """v8-S7.5: object-level r_fake quantiles (q05/q25/q50/q75/q95) and count."""
    keys = ["q05", "q25", "q50", "q75", "q95"]
    out = {f"{prefix}_{k}": np.nan for k in keys}
    out[f"{prefix}_objects"] = 0
    if fake_frame is None or fake_frame.empty or "fake_reliability" not in fake_frame.columns:
        return out
    per_object = fake_frame.groupby("object_id", sort=False)["fake_reliability"].mean().to_numpy(np.float64)
    for key, q in zip(keys, [0.05, 0.25, 0.50, 0.75, 0.95]):
        out[f"{prefix}_{key}"] = float(np.quantile(per_object, q))
    out[f"{prefix}_objects"] = int(len(per_object))
    return out


def fake_bank_max_objects(n_train_positives):
    """v8-S7.4: bank cap = min(cfg.fake_bank_max_objects,
    ceil(cfg.fake_max_bank_ratio * n_train_positives)); ratio <= 0 -> fix9 cap."""
    cap = int(cfg.fake_bank_max_objects)
    if cfg.fake_max_bank_ratio and cfg.fake_max_bank_ratio > 0 and n_train_positives is not None:
        cap = min(cap, max(1, int(math.ceil(float(cfg.fake_max_bank_ratio) * int(n_train_positives)))))
    return cap


def cap_fake_bank(fake_bank, max_objects):
    """v8-S7.4: keep the max_objects fakes with highest mean fake_reliability
    (ties: lower fake_var_mean, then object_id) -- fix9's ranking rule."""
    if fake_bank is None or fake_bank.empty or fake_bank["object_id"].nunique() <= int(max_objects):
        return fake_bank
    agg = {"fake_reliability": ("fake_reliability", "mean")}
    if "fake_var_mean" in fake_bank.columns:
        agg["fake_var_mean"] = ("fake_var_mean", "first")
    rank = fake_bank.groupby("object_id", sort=False).agg(**agg).reset_index()
    sort_cols = ["fake_reliability"] + (["fake_var_mean"] if "fake_var_mean" in rank.columns else []) + ["object_id"]
    ascending = [False] + ([True] if "fake_var_mean" in rank.columns else []) + [True]
    keep = set(rank.sort_values(sort_cols, ascending=ascending).head(int(max_objects))["object_id"])
    return fake_bank[fake_bank["object_id"].isin(keep)].reset_index(drop=True)


def update_fake_bank(fake_bank, new_fakes, n_train_positives=None, new_round=False):
    """v8-S7.4: fake-bank update used by the driver after each Block 7 inner iteration.

    v8 (cfg.block7_persistent_fake_bank False): when ``new_round`` is True the
    previous bank is discarded first, so the bank of round t = union of the fakes
    accepted in round t's inner iterations. fix9: the bank persists across rounds.
    Cap: fake_bank_max_objects(n_train_positives), keeping the highest r_fake.
    Returns (bank, summary dict with bank size and r_fake quantiles).
    """
    if fake_bank is None or (new_round and not cfg.block7_persistent_fake_bank):
        fake_bank = pd.DataFrame()
    if new_fakes is not None and not new_fakes.empty:
        fake_bank = pd.concat([fake_bank, new_fakes], ignore_index=True)
        # The same fake id cannot be accepted twice within a round; keep the last rows.
        if "object_id" in fake_bank.columns and "mjd" in fake_bank.columns:
            fake_bank = fake_bank.drop_duplicates(["object_id", "mjd", "passband"], keep="last")
    cap = fake_bank_max_objects(n_train_positives)
    fake_bank = cap_fake_bank(fake_bank, cap)
    summary = {
        "block7_fake_bank_objects": int(fake_bank["object_id"].nunique()) if not fake_bank.empty else 0,
        "block7_fake_bank_rows": int(len(fake_bank)),
        "block7_fake_bank_cap": int(cap),
    }
    summary.update(summarize_fake_reliability(fake_bank, prefix="block7_fake_bank_reliability"))
    return fake_bank.reset_index(drop=True), summary


def update_block7_generator_feedback(
    feedback, hard_df, accepted_fake, round_token=None
):
    """Update Block 7 generator feedback and guarded Block 8 evidence.

    Fix9 separates two meanings that Fix9 mixed together:
    1) ``score`` still adapts the next fake-trajectory generation attempt;
    2) imputer feedback is current-round evidence only. A rejected/no-accepted
       fake trajectory is not evidence that the source light curve is bad for
       imputation, so its imputer signal is neutral with zero strength.
    """
    feedback = {str(key): dict(value) for key, value in dict(feedback or {}).items()}
    neutral = float(cfg.block8_feedback_neutral)

    round_token = str(round_token or "unknown_round")
    # Never reuse accepted-fake evidence from an earlier outer EM round. Inner
    # iterations from the same round may accumulate accepted evidence.
    for value in feedback.values():
        if str(value.get("imputer_evidence_round", "")) != round_token:
            value["imputer_score"] = neutral
            value["imputer_evidence_strength"] = 0.0
            value["imputer_feedback_reason"] = "stale_evidence_neutralized"
            value["accepted_fake_objects"] = 0
            value["imputer_evidence_round"] = round_token

    hard_ids = set()
    if hard_df is not None and not hard_df.empty and "object_id" in hard_df.columns:
        hard_ids = set(hard_df["object_id"].astype(str))

    accepted_sources = set()
    if accepted_fake is not None and not accepted_fake.empty:
        work = accepted_fake.copy()
        work["source_object_id"] = work["source_object_id"].astype(str)
        accepted_sources = set(work["source_object_id"])
        group = (
            work.groupby("source_object_id", sort=False)
            .agg(
                classifier_usefulness=("classifier_usefulness", "mean"),
                classifier_label_consistency=("classifier_label_consistency", "mean"),
                fake_reliability=("fake_reliability", "mean"),
                accepted_fake_objects=("object_id", "nunique"),
            )
            .reset_index()
        )
        for row in group.itertuples(index=False):
            reliability_score = float(row.fake_reliability) / max(
                cfg.fake_reliability_cap, 1e-6
            )
            current_score = float(
                np.clip(
                    0.50 * row.classifier_usefulness
                    + 0.30 * row.classifier_label_consistency
                    + 0.20 * reliability_score,
                    0.0,
                    1.0,
                )
            )
            old_generator_score = float(
                feedback.get(row.source_object_id, {}).get("score", neutral)
            )
            generator_score = float(
                np.clip(0.60 * old_generator_score + 0.40 * current_score, 0.0, 1.0)
            )
            # Strength expresses how much actual accepted evidence exists. The
            # score may be below neutral, but its effect is bounded later in Block 8.
            evidence_strength = float(
                np.clip(
                    0.50 * row.classifier_usefulness
                    + 0.35 * row.classifier_label_consistency
                    + 0.15 * reliability_score,
                    0.0,
                    1.0,
                )
            )
            previous = feedback.get(row.source_object_id, {})
            previous_strength = float(
                previous.get("imputer_evidence_strength", 0.0)
            ) if str(previous.get("imputer_evidence_round", "")) == round_token else 0.0
            if previous_strength > evidence_strength:
                selected_imputer_score = float(
                    previous.get("imputer_score", neutral)
                )
                selected_evidence_strength = previous_strength
                selected_reason = "accepted_fake_earlier_inner_iteration"
                accepted_fake_objects = int(
                    previous.get("accepted_fake_objects", 0)
                )
            else:
                selected_imputer_score = current_score
                selected_evidence_strength = evidence_strength
                selected_reason = "accepted_fake_current_inner_iteration"
                accepted_fake_objects = int(row.accepted_fake_objects)
            feedback[row.source_object_id] = {
                "score": generator_score,
                "imputer_score": selected_imputer_score,
                "imputer_evidence_strength": selected_evidence_strength,
                "imputer_feedback_reason": selected_reason,
                "accepted_fake_objects": accepted_fake_objects,
                "imputer_evidence_round": round_token,
                "last_usefulness": float(row.classifier_usefulness),
                "last_label_consistency": float(row.classifier_label_consistency),
                "last_reliability": float(row.fake_reliability),
            }

    for object_id in sorted(hard_ids - accepted_sources):
        previous = feedback.get(object_id, {})
        old_generator_score = float(previous.get("score", neutral))
        previous_is_current_evidence = bool(
            str(previous.get("imputer_evidence_round", "")) == round_token
            and float(previous.get("imputer_evidence_strength", 0.0)) > 0.0
        )
        feedback[object_id] = {
            # Keep negative feedback for improving the next generator attempt.
            "score": float(np.clip(0.70 * old_generator_score + 0.30 * 0.20, 0.0, 1.0)),
            # Preserve an accepted fake from an earlier inner iteration in this
            # outer round; otherwise rejection is neutral for the imputer.
            "imputer_score": float(previous.get("imputer_score", neutral))
            if previous_is_current_evidence else neutral,
            "imputer_evidence_strength": float(
                previous.get("imputer_evidence_strength", 0.0)
            ) if previous_is_current_evidence else 0.0,
            "imputer_feedback_reason": (
                "accepted_fake_earlier_inner_iteration"
                if previous_is_current_evidence
                else "no_accepted_fake_neutral_for_imputer"
            ),
            "accepted_fake_objects": int(
                previous.get("accepted_fake_objects", 0)
            ) if previous_is_current_evidence else 0,
            "imputer_evidence_round": round_token,
            "last_usefulness": float(previous.get("last_usefulness", 0.0))
            if previous_is_current_evidence else 0.0,
            "last_label_consistency": float(
                previous.get("last_label_consistency", 0.0)
            ) if previous_is_current_evidence else 0.0,
            "last_reliability": float(previous.get("last_reliability", 0.0))
            if previous_is_current_evidence else 0.0,
        }
    return feedback


def summarize_block7_generator_feedback(feedback):
    if not feedback:
        return {
            "block7_generator_feedback_objects": 0,
            "block7_generator_feedback_score_mean": np.nan,
        }
    scores = [float(value.get("score", np.nan)) for value in feedback.values()]
    scores = [score for score in scores if np.isfinite(score)]
    return {
        "block7_generator_feedback_objects": int(len(feedback)),
        "block7_generator_feedback_score_mean": float(np.mean(scores)) if scores else np.nan,
    }


def em_uncertainty_score(row):
    """Lower is better.

    In this imputation-first version, the outer EM loop is mainly judged by
    holdout imputation quality. Classification PR/F2 remains a downstream
    sanity check, not the primary criterion.
    """
    if "val_imputation_score" in row and np.isfinite(row["val_imputation_score"]):
        return float(row["val_imputation_score"])

    pred_var = row.get("train_pred_var_mean", np.nan)
    if not np.isfinite(pred_var):
        pred_var = 0.0
    pr_auc = row.get("val_pr_auc", 0.0)
    f2 = row.get("val_f2", 0.0)
    return float(
        row["val_entropy_mean"]
        + cfg.em_uncertainty_predvar_weight * pred_var
        + cfg.em_pr_auc_penalty_weight * (1.0 - pr_auc)
        + cfg.em_f2_penalty_weight * (1.0 - f2)
    )


def em_classifier_selection_score(row):
    """Validation-only classifier score for choosing the final EM classifier.

    Fix3 makes the score match the actual imbalanced-classification goal. A tiny
    PR-AUC/F2 validation difference should not override a round with the same or
    better minority recall and much better calibration.
    """
    recall = float(row.get("val_recall", 0.0))
    precision = float(row.get("val_precision", 0.0))
    positive_rate = float(row.get("val_positive_rate", 0.0))
    recall_floor_penalty = max(0.0, cfg.em_classifier_min_recall_floor - recall)
    precision_floor_penalty = max(0.0, cfg.em_classifier_min_precision_floor - precision)
    positive_rate_over = max(0.0, positive_rate - cfg.threshold_max_positive_rate)
    positive_rate_under = max(0.0, cfg.threshold_min_positive_rate - positive_rate)
    return float(
        cfg.em_classifier_pr_auc_weight * float(row.get("val_pr_auc", 0.0))
        + cfg.em_classifier_f2_weight * float(row.get("val_f2", 0.0))
        + cfg.em_classifier_f1_weight * float(row.get("val_f1", 0.0))
        + cfg.em_classifier_precision_weight * precision
        + cfg.em_classifier_recall_weight * recall
        - cfg.em_classifier_brier_weight * float(row.get("val_brier", 0.0))
        - cfg.em_classifier_positive_rate_penalty * positive_rate
        - 0.45 * recall_floor_penalty
        - 0.20 * precision_floor_penalty
        - 0.35 * positive_rate_over
        - 0.12 * positive_rate_under
    )


def block7_classifier_loop_score(row):
    """Classifier-first Block 7 score, intentionally biased toward rare-class recall."""
    return em_classifier_selection_score(row)


def should_update_best_classifier(candidate_row, candidate_score, best_row, best_score):
    """Decide whether a new EM round should become the final classifier.

    The first gate is validation score. If scores are close, use a deterministic
    imbalance-aware tie-break: higher recall, then higher F2, then lower Brier.
    This is designed for the severe minority-class setting where a near-tie with
    fewer false negatives is usually the scientifically better classifier.
    """
    if best_row is None or not np.isfinite(best_score):
        return True
    if candidate_score > best_score + cfg.em_min_delta:
        return True
    if candidate_score + cfg.em_classifier_tie_tolerance < best_score:
        return False

    cand_recall = float(candidate_row.get("val_recall", 0.0))
    best_recall = float(best_row.get("val_recall", 0.0))
    cand_f2 = float(candidate_row.get("val_f2", 0.0))
    best_f2 = float(best_row.get("val_f2", 0.0))
    cand_brier = float(candidate_row.get("val_brier", 1.0))
    best_brier = float(best_row.get("val_brier", 1.0))
    cand_precision = float(candidate_row.get("val_precision", 0.0))
    best_precision = float(best_row.get("val_precision", 0.0))
    cand_pos_rate = float(candidate_row.get("val_positive_rate", 1.0))
    best_pos_rate = float(best_row.get("val_positive_rate", 1.0))

    if cand_recall >= best_recall + cfg.em_classifier_tie_recall_gain:
        return True
    if cand_recall + cfg.em_classifier_tie_recall_gain < best_recall:
        return False
    if cand_f2 >= best_f2 + cfg.em_classifier_tie_f2_gain:
        return True
    if cand_f2 + cfg.em_classifier_tie_f2_gain < best_f2:
        return False
    if best_brier - cand_brier >= cfg.em_classifier_tie_brier_gain:
        return True
    if cand_brier - best_brier >= cfg.em_classifier_tie_brier_gain:
        return False
    if cand_precision > best_precision + 0.015:
        return True
    if abs(cand_precision - best_precision) <= 0.015:
        return cand_pos_rate <= best_pos_rate + 0.01
    return False



def _nan_get(row, key):
    if row is None:
        return np.nan
    value = row.get(key, np.nan)
    try:
        return float(value)
    except Exception:
        return value


def build_framework_progress_row(stage, em_round=None, classifier_stage=None, row=None, extra=None):
    """Compact full-framework timeline row for reading the iterative process.

    The raw CSVs already store every detailed artifact. This table keeps the
    metrics users usually need to answer: did imputation, pseudo filtering,
    Block 7 fake generation, and classifier quality improve across rounds?
    """
    row = row or {}
    extra = extra or {}
    out = {
        "stage": stage,
        "em_round": em_round,
        "classifier_stage": classifier_stage,
        "val_impute_mae": _nan_get(row, "val_impute_mae"),
        "val_impute_rmse": _nan_get(row, "val_impute_rmse"),
        "val_impute_nll": _nan_get(row, "val_impute_nll"),
        "val_coverage_1sigma": _nan_get(row, "val_coverage_1sigma"),
        "val_coverage_2sigma": _nan_get(row, "val_coverage_2sigma"),
        "val_imputation_score": _nan_get(row, "val_imputation_score"),
        "val_pr_auc": _nan_get(row, "val_pr_auc"),
        "val_f1": _nan_get(row, "val_f1"),
        "val_f2": _nan_get(row, "val_f2"),
        "val_precision": _nan_get(row, "val_precision"),
        "val_recall": _nan_get(row, "val_recall"),
        "val_brier": _nan_get(row, "val_brier"),
        "val_tn": _nan_get(row, "val_tn"),
        "val_fp": _nan_get(row, "val_fp"),
        "val_fn": _nan_get(row, "val_fn"),
        "val_tp": _nan_get(row, "val_tp"),
        "internal_pr_auc": _nan_get(row, "internal_pr_auc"),
        "internal_f1": _nan_get(row, "internal_f1"),
        "internal_f2": _nan_get(row, "internal_f2"),
        "internal_precision": _nan_get(row, "internal_precision"),
        "internal_recall": _nan_get(row, "internal_recall"),
        "internal_brier": _nan_get(row, "internal_brier"),
        "internal_tn": _nan_get(row, "internal_tn"),
        "internal_fp": _nan_get(row, "internal_fp"),
        "internal_fn": _nan_get(row, "internal_fn"),
        "internal_tp": _nan_get(row, "internal_tp"),
        "variance_threshold": _nan_get(row, "variance_threshold"),
        "train_pseudo": _nan_get(row, "train_pseudo"),
        "validation_pseudo": _nan_get(row, "validation_pseudo"),
        "internal_pseudo": _nan_get(row, "internal_pseudo"),
        "train_pred_var_mean": _nan_get(row, "train_pred_var_mean"),
        "block7_source_objects": _nan_get(row, "block7_source_objects"),
        "block7_candidate_fake_objects": _nan_get(row, "block7_candidate_fake_objects"),
        "block7_accepted_fake_objects": _nan_get(row, "block7_accepted_fake_objects"),
        "block7_fake_bank_objects": _nan_get(row, "block7_fake_bank_objects"),
        "block7_fake_bank_rows": _nan_get(row, "block7_fake_bank_rows"),
        "block7_fake_reliability_mean": _nan_get(row, "block7_fake_reliability_mean"),
        "block7_fake_shape_corr_mean": _nan_get(row, "block7_fake_shape_corr_mean"),
        "block7_inner_iters_completed": _nan_get(row, "block7_inner_iters_completed"),
        "block7_inner_best_score": _nan_get(row, "block7_inner_best_score"),
        "block7_inner_last_score": _nan_get(row, "block7_inner_last_score"),
        "block7_inner_no_improve": _nan_get(row, "block7_inner_no_improve"),
        "block7_inner_stop_reason": row.get("block7_inner_stop_reason", ""),
        "em_classifier_selection_score": _nan_get(row, "em_classifier_selection_score"),
        "neg_val_imputation_score": _nan_get(row, "neg_val_imputation_score"),
        "stop_imputation_score": extra.get("stop_imputation_score", np.nan),
        "stop_classifier_score": extra.get("stop_classifier_score", np.nan),
        "imputation_improved": extra.get("imputation_improved", np.nan),
        "classifier_improved": extra.get("classifier_improved", np.nan),
        "joint_no_improve": extra.get("joint_no_improve", np.nan),
        "early_stop_reason": extra.get("early_stop_reason", ""),
    }
    return out


def save_framework_progress_reports(progress_rows, stop_rows=None):
    progress = pd.DataFrame(progress_rows)
    if not progress.empty:
        progress.to_csv(
            out_path("framework_progress_timeline.csv"),
            index=False,
        )
        readable_cols = [
            "stage", "em_round", "classifier_stage",
            "val_impute_mae", "val_impute_rmse", "val_imputation_score",
            "val_pr_auc", "val_f2", "val_precision", "val_recall", "val_brier",
            "internal_pr_auc", "internal_f2", "internal_precision", "internal_recall", "internal_brier",
            "train_pseudo", "variance_threshold", "block7_source_objects",
            "block7_accepted_fake_objects", "block7_fake_bank_objects", "block7_fake_bank_rows",
            "stop_imputation_score", "stop_classifier_score", "joint_no_improve", "early_stop_reason",
        ]
        progress[[c for c in readable_cols if c in progress.columns]].to_csv(
            out_path("framework_progress_readable.csv"),
            index=False,
        )
    if stop_rows:
        pd.DataFrame(stop_rows).to_csv(
            out_path("early_stopping_trace.csv"),
            index=False,
        )


def generate_filtered_pseudo_map(
    rec,
    dec,
    train_frame,
    split_map,
    device,
    round_name,
    calibrator=None,
):
    """v8-S3: pseudo points use the calibrated variance (``calibrator`` None ->
    get_current_calibrator()); v8-S1: MC tags "pseudo:<split>";
    v8-S12: the three per-round pseudo CSVs only with cfg.save_debug_csv."""
    train_pseudo = generate_pseudo_points(
        rec, dec, train_frame, split_map["train"], device,
        f"pseudo train | {round_name}", mc_tag="pseudo:train", calibrator=calibrator,
    )
    val_pseudo = generate_pseudo_points(
        rec, dec, train_frame, split_map["validation"], device,
        f"pseudo validation | {round_name}", mc_tag="pseudo:validation", calibrator=calibrator,
    )
    internal_pseudo = generate_pseudo_points(
        rec, dec, train_frame, split_map["internal_test"], device,
        f"pseudo internal test | {round_name}", mc_tag="pseudo:internal_test", calibrator=calibrator,
    )
    (train_pseudo, val_pseudo, internal_pseudo), variance_threshold = (
        filter_pseudo_by_train_uncertainty(
            train_pseudo, val_pseudo, internal_pseudo
        )
    )
    print(
        f"{round_name} pseudo after filter | train: {len(train_pseudo)}",
        f"val: {len(val_pseudo)}",
        f"internal: {len(internal_pseudo)}",
        f"variance threshold: {variance_threshold}",
    )
    suffix = round_name.replace(" ", "_").replace("/", "_")
    if cfg.save_debug_csv:  # v8-S12
        train_pseudo.to_csv(out_path(f"{suffix}_train_pseudo_points.csv"), index=False)
        val_pseudo.to_csv(out_path(f"{suffix}_validation_pseudo_points.csv"), index=False)
        internal_pseudo.to_csv(out_path(f"{suffix}_internal_test_pseudo_points.csv"), index=False)
    return {
        "train": train_pseudo,
        "validation": val_pseudo,
        "internal_test": internal_pseudo,
    }, variance_threshold


def build_loaders_for_model_c(
    train_frame,
    train_log,
    split_map,
    global_stats,
    pseudo_map=None,
    confidence_map=None,
    fake_map=None,
    reliability_var_tau=None,
    pseudo_reliability_override=None,
    include_pseudo=True,
):
    """v8-S4: extra kwargs are forwarded to build_classifier_datasets."""
    datasets = build_classifier_datasets(
        train_frame,
        train_log,
        split_map,
        global_stats,
        pseudo_map=pseudo_map,
        confidence_map=confidence_map,
        fake_map=fake_map,
        reliability_var_tau=reliability_var_tau,
        pseudo_reliability_override=pseudo_reliability_override,
        include_pseudo=include_pseudo,
    )
    loaders = {
        "train": make_classifier_loader(
            datasets["train"], shuffle=True, balanced=True
        ),
        "validation": make_classifier_loader(
            datasets["validation"], shuffle=False
        ),
        "internal_test": make_classifier_loader(
            datasets["internal_test"], shuffle=False
        ),
    }
    return datasets, loaders


def evaluate_model_c_on_splits(
    model, loaders, device, prefix, calibration=None, save_csv=None,
    return_val_predictions=False,
):
    """Calibrate on validation, choose the threshold on validation (MC dropout),
    report validation + internal test.

    Returns (row, threshold, calibration, internal_predictions) -- fix9 order;
    the 3rd slot ("temperature" in fix9) carries the calibration object: a
    float (cfg.classifier_calibration == "temperature") or a Platt dict
    (v8-S5). With ``return_val_predictions=True`` a 5th item, the validation
    predictions DataFrame (same columns as internal_predictions), is appended.
    ``calibration`` given -> reused instead of refitting.
    v8-S1: MC-dropout tags "mcdrop:validation" / "mcdrop:internal_test".
    v8-S12: threshold table + confusion-matrix CSVs only when ``save_csv``
    (None -> cfg.save_debug_csv); the confusion counts are in the row anyway.
    """
    save_csv = cfg.save_debug_csv if save_csv is None else bool(save_csv)
    # Calibrate on validation to reduce over-confident false positives.
    if calibration is None:
        calibration = fit_classifier_calibration(model, loaders["validation"], device)  # v8-S5
    temperature = calibration
    val_ids, val_labels, val_probs, val_var, val_ent = classifier_probabilities(
        model,
        loaders["validation"],
        device,
        mc_runs=cfg.mc_dropout_runs,
        temperature=temperature,
        mc_tag="mcdrop:validation",
    )
    threshold, threshold_table = choose_validation_threshold(val_labels, val_probs)
    val_metrics = binary_metrics(val_labels, val_probs, threshold)

    safe_prefix = str(prefix).replace(" ", "_").replace("/", "_")
    val_matrix = classifier_confusion_matrix_frame(
        val_labels, val_probs, threshold
    )
    if save_csv:
        threshold_table.to_csv(out_path(f"{safe_prefix}_validation_threshold_table.csv"), index=False)
        val_matrix.to_csv(out_path(f"{safe_prefix}_validation_confusion_matrix.csv"))
    print(f"{prefix} VALIDATION CONFUSION MATRIX")
    safe_display(val_matrix)

    test_ids, test_labels, test_probs, test_var, test_ent = classifier_probabilities(
        model,
        loaders["internal_test"],
        device,
        mc_runs=cfg.mc_dropout_runs,
        temperature=temperature,
        mc_tag="mcdrop:internal_test",
    )
    test_metrics = binary_metrics(test_labels, test_probs, threshold)
    test_matrix = classifier_confusion_matrix_frame(
        test_labels, test_probs, threshold
    )
    if save_csv:
        test_matrix.to_csv(out_path(f"{safe_prefix}_internal_confusion_matrix.csv"))
    print(f"{prefix} INTERNAL TEST CONFUSION MATRIX")
    safe_display(test_matrix)
    cal_info = calibration_summary(temperature)
    row = {
        "prefix": prefix,
        **cal_info,
        **{f"val_{key}": value for key, value in val_metrics.items()},
        **summarize_classifier_uncertainty(val_ent, val_var, "val"),
        **{f"internal_{key}": value for key, value in test_metrics.items()},
        **summarize_classifier_uncertainty(test_ent, test_var, "internal"),
    }

    def _prediction_frame(ids, labels, probs, var, ent):
        frame = pd.DataFrame(
            {
                "object_id": ids,
                "target": labels,
                "probability_tde": probs,
                "mc_variance": var,
                "predictive_entropy": ent,
                "prediction": (probs >= threshold).astype(int),
                "threshold": threshold,
            }
        )
        for key, value in cal_info.items():
            frame[key] = value
        return frame

    predictions = _prediction_frame(test_ids, test_labels, test_probs, test_var, test_ent)
    if return_val_predictions:
        val_predictions = _prediction_frame(val_ids, val_labels, val_probs, val_var, val_ent)
        return row, threshold, temperature, predictions, val_predictions
    return row, threshold, temperature, predictions
