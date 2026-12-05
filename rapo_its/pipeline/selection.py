"""Scores used by the outer loop to select classifiers and decide early stopping."""

import numpy as np

from rapo_its.config import cfg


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
