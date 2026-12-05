"""Per-round framework progress rows and report files."""

import numpy as np
import pandas as pd

from rapo_its.config import out_path
from rapo_its.utils import _nan_get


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
