"""Passband- and gap-aware post-hoc calibration of the imputer's predictive variance."""

import math
from pathlib import Path

import numpy as np
import pandas as pd

from rapo_its import state
from rapo_its.config import BANDS, cfg
from rapo_its.state import get_current_calibrator, set_current_calibrator
from rapo_its.data.loading import add_holdout_raw_flux_columns
from rapo_its.imputation.evaluation import evaluate_imputation_holdout_detailed, _prefixed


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
        raw_df = add_holdout_raw_flux_columns(raw_df, state.band_scaler)
    if raw_df is None or raw_df.empty or not cfg.use_imputation_uncertainty_calibration:
        if save_csv and raw_df is not None:
            raw_df.to_csv(Path(cfg.work_dir) / f"{prefix}_holdout_predictions.csv", index=False)
        return raw_df, pd.DataFrame()
    if calibrator is None or calibrator.empty:
        calibrator = fit_imputation_uncertainty_calibrator(raw_df)
        calibrator.to_csv(Path(cfg.work_dir) / f"{prefix}_uncertainty_calibrator.csv", index=False)
    calibrated = apply_imputation_uncertainty_calibration(raw_df, calibrator)
    calibrated = add_holdout_raw_flux_columns(calibrated, state.band_scaler)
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
