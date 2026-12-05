"""Reading the Mallorn light curves, per-band flux scaling, metadata statistics and
raw-flux / calendar-time conversions."""

from pathlib import Path

import numpy as np
import pandas as pd

from rapo_its import state
from rapo_its.config import BANDS, cfg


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
        stats = state.band_scaler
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
