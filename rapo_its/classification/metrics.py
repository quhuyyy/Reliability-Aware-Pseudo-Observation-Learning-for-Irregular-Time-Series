"""Threshold selection, binary metrics and classifier-uncertainty summaries."""

import math

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, fbeta_score, precision_score, recall_score, roc_auc_score

from rapo_its.config import cfg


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


def summarize_classifier_uncertainty(entropy, variance, prefix):
    return {
        f"{prefix}_entropy_mean": float(np.mean(entropy)),
        f"{prefix}_entropy_median": float(np.median(entropy)),
        f"{prefix}_mc_variance_mean": float(np.mean(variance)),
        f"{prefix}_mc_variance_median": float(np.median(variance)),
    }
