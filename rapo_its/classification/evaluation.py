"""Evaluation of the classifier on validation and internal test."""

import pandas as pd

from rapo_its.config import cfg, out_path
from rapo_its.utils import safe_display
from rapo_its.classification.calibration import (
    calibration_summary,
    classifier_probabilities,
    fit_classifier_calibration,
)
from rapo_its.classification.metrics import (
    binary_metrics,
    choose_validation_threshold,
    classifier_confusion_matrix_frame,
    summarize_classifier_uncertainty,
)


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
