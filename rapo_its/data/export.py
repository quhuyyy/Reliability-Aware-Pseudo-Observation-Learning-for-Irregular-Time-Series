"""Tables of real + pseudo points for the official-test fill export."""

import numpy as np
import pandas as pd

from rapo_its.data.loading import add_mjd_calendar_columns, add_raw_flux_columns_from_norm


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
