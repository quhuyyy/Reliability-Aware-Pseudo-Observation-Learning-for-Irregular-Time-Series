"""RAPO-ITS v8 non-deep baselines (spec E1: B-mean / B-lin / B-GP, spec E3: G-GBM).

Imputation baselines are scored on EXACTLY the hidden points the mTAN arms are scored
on: the mask comes from the core's own ``make_fixed_interpolation_mask`` applied to the
batches of the core's ``MallornMTANDataset`` + ``make_loader(shuffle=False)`` (CPU), and
the per-point DataFrame reproduces the raw schema of
``evaluate_imputation_holdout_detailed`` (same columns, same gap-feature arithmetic), so
``summarize_imputation_quality``, ``grouped_imputation_report`` and the fix9 uncertainty
calibrator work unchanged on baseline predictions.

All public functions are pure (no module state is mutated, nothing is written unless an
``out_dir`` is passed). The core is ``import rapo_core`` when it imports; otherwise lines
1-4544 of ``new/reference/ver7_fix9_extracted.py`` (fix9 definitions) are exec'd into a
private module (``strategy`` other than gap_stratified/random is then unavailable).

CLI (full fix9-mask run, item 3 of the baseline task):
    python3 new/src/rapo_baselines.py fix9mask --out new/results/baselines_fix9mask
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import sys
import time
import types
import warnings
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
NEW_DIR = HERE.parent
TIME3_DIR = NEW_DIR.parent
REFERENCE_PATH = NEW_DIR / "reference" / "ver7_fix9_extracted.py"
REFERENCE_DEF_LINES = 4544
DEFAULT_DATA_ROOT = TIME3_DIR / "data" / "mallorn-astronomical-classification-challenge"
DEFAULT_SPLIT_CSV = TIME3_DIR / "main" / "code" / "output_ver7_fix9" / "ver7_fix9_official_train_object_split.csv"
FIX9_OUT_DIR = TIME3_DIR / "main" / "code" / "output_ver7_fix9"

# Raw per-point schema of fix9 evaluate_imputation_holdout_detailed (+ v8 holdout_strategy).
FIX9_RAW_COLUMNS = [
    "object_id", "time_norm", "passband", "truth", "pred_mean", "pred_std", "pred_var",
    "abs_error", "squared_error", "nll", "z_score", "covered_1sigma", "covered_2sigma",
    "gap_l_norm", "gap_r_norm", "gap_min_norm", "gap_total_norm",
    "same_band_gap_l_norm", "same_band_gap_r_norm", "same_band_gap_min_norm", "same_band_gap_total_norm",
    "all_band_gap_l_norm", "all_band_gap_r_norm", "all_band_gap_min_norm", "all_band_gap_total_norm",
]
RAW_COLUMNS = FIX9_RAW_COLUMNS + ["holdout_strategy"]
KEY_COLUMNS = ["object_id", "time_norm", "passband"]
BASELINE_NAMES = ("B-mean", "B-lin", "B-GP")
MIN_POINTS_PER_SIGMA_CELL = 30
# B-GP: RBF length scale in days (bounds 1..1000); WhiteKernel noise is in normalize_y units,
# its lower bound 1e-2 (noise std >= 10% of the object/band flux std) stops ML-II from
# collapsing the noise to ~0, which produced a few |z|>>10 points that dominated mean NLL.
GP_LENGTH_SCALE_INIT = 30.0
GP_NOISE_LOWER = 1e-2


# ----------------------------------------------------------------------------------------
# Core access
# ----------------------------------------------------------------------------------------
def load_reference_core(path=REFERENCE_PATH, n_lines=REFERENCE_DEF_LINES):
    """Exec the fix9 definitions (lines 1..n_lines) into a fresh private module."""
    path = Path(path)
    with open(path, "r", encoding="utf-8") as handle:
        source = "".join(handle.readlines()[:n_lines])
    name = "rapo_fix9_reference_core"
    module = types.ModuleType(name)
    module.__file__ = str(path)
    previous = sys.modules.get(name)
    sys.modules[name] = module  # dataclass machinery looks the module up by name
    try:
        exec(compile(source, str(path), "exec"), module.__dict__)
    except Exception:
        if previous is None:
            sys.modules.pop(name, None)
        raise
    module.IS_FIX9_REFERENCE = True
    return module


@lru_cache(maxsize=2)
def get_core(prefer="auto"):
    """Return ``rapo_core`` (prefer='auto'|'core') or the fix9 reference (prefer='reference').

    Env var RAPO_BASELINES_CORE=reference forces the reference loader.
    """
    prefer = os.environ.get("RAPO_BASELINES_CORE", prefer)
    if prefer != "reference":
        if str(HERE) not in sys.path:
            sys.path.insert(0, str(HERE))
        try:
            import rapo_core as rc  # noqa: WPS433
            rc.IS_FIX9_REFERENCE = getattr(rc, "IS_FIX9_REFERENCE", False)
            return rc
        except Exception as exc:  # core missing or mid-development
            if prefer == "core":
                raise
            warnings.warn(f"rapo_core unavailable ({type(exc).__name__}: {exc}); using fix9 reference")
    return load_reference_core()


def _mask_supports_strategy(core):
    try:
        return "strategy" in inspect.signature(core.make_fixed_interpolation_mask).parameters
    except (TypeError, ValueError):
        return False


@contextmanager
def _temporary_cfg(core, **overrides):
    old = {key: getattr(core.cfg, key) for key in overrides}
    try:
        for key, value in overrides.items():
            setattr(core.cfg, key, value)
        yield
    finally:
        for key, value in old.items():
            setattr(core.cfg, key, value)


def make_mask(core, batch, object_ids, seed_base, strategy):
    """Call the core's mask exactly as the core's evaluation does."""
    strategy = strategy or "gap_stratified"
    if _mask_supports_strategy(core):
        return core.make_fixed_interpolation_mask(batch, object_ids, seed_base=seed_base, strategy=strategy)
    if strategy not in ("gap_stratified", "random"):
        raise NotImplementedError(f"strategy={strategy!r} needs rapo_core (fix9 reference has no such mask)")
    with _temporary_cfg(core, eval_holdout_strategy=strategy):
        return core.make_fixed_interpolation_mask(batch, object_ids, seed_base=seed_base)


# ----------------------------------------------------------------------------------------
# Hidden-point extraction (same loader, same mask, same gap arithmetic as the core)
# ----------------------------------------------------------------------------------------
def _object_rows(core, dataset, object_id):
    rows = dataset.groups[object_id]
    if len(rows) > core.cfg.max_seq_len:
        idx = np.linspace(0, len(rows) - 1, core.cfg.max_seq_len).round().astype(int)
        rows = rows.iloc[idx].reset_index(drop=True)
    return rows


def extract_holdout_objects(frame, object_ids, seed_base=None, strategy="gap_stratified", core=None):
    """Run the core loader + mask and return per-object arrays and hidden-point records.

    Returns a list of dicts (one per object with >=1 hidden point) holding the object's
    per-row arrays (mjd, time_norm, band index, flux_norm, hidden flag) and the hidden
    point records with every fix9 gap column computed verbatim.
    """
    import torch

    core = core or get_core()
    bands = list(core.BANDS)
    dim = core.DIM
    strategy = strategy or "gap_stratified"
    dataset = core.MallornMTANDataset(frame, object_ids)
    loader = core.make_loader(dataset, shuffle=False)
    objects = []
    with torch.no_grad():
        for batch, batch_ids in loader:
            batch = batch.cpu()
            truth = batch[:, :, :dim]
            observed_mask = batch[:, :, dim:2 * dim]
            times = batch[:, :, -1]
            holdout = make_mask(core, batch, batch_ids, seed_base, strategy)
            context_mask = observed_mask * (1.0 - holdout)
            for b, object_id in enumerate(batch_ids):
                held = torch.where(holdout[b] > 0)
                if held[0].numel() == 0:
                    continue
                rows = _object_rows(core, dataset, object_id)
                n_rows = len(rows)
                sample_times = times[b].numpy()
                obs_b = observed_mask[b].numpy()
                ctx_b = context_mask[b].numpy()
                truth_b = truth[b].numpy()
                band_idx_rows = obs_b[:n_rows].argmax(axis=1)
                hidden_rows = np.zeros(n_rows, dtype=bool)
                all_context_idx = np.where(ctx_b.sum(axis=-1) > 0)[0]
                all_context_times = sample_times[all_context_idx]
                records = []
                for t_idx, band_idx in zip(held[0].numpy(), held[1].numpy()):
                    t_idx = int(t_idx)
                    band_idx = int(band_idx)
                    hidden_rows[t_idx] = True
                    current_time = float(sample_times[t_idx])
                    left_all = all_context_times[all_context_times < current_time]
                    right_all = all_context_times[all_context_times > current_time]
                    all_gap_l = float(current_time - left_all.max()) if len(left_all) else np.nan
                    all_gap_r = float(right_all.min() - current_time) if len(right_all) else np.nan
                    all_gap_min = np.nanmin([all_gap_l, all_gap_r]) if (np.isfinite(all_gap_l) or np.isfinite(all_gap_r)) else np.nan
                    all_gap_total = all_gap_l + all_gap_r if np.isfinite(all_gap_l) and np.isfinite(all_gap_r) else np.nan
                    same_context_idx = np.where(ctx_b[:, band_idx] > 0)[0]
                    same_context_times = sample_times[same_context_idx]
                    left_same = same_context_times[same_context_times < current_time]
                    right_same = same_context_times[same_context_times > current_time]
                    same_gap_l = float(current_time - left_same.max()) if len(left_same) else np.nan
                    same_gap_r = float(right_same.min() - current_time) if len(right_same) else np.nan
                    same_gap_min = np.nanmin([same_gap_l, same_gap_r]) if (np.isfinite(same_gap_l) or np.isfinite(same_gap_r)) else np.nan
                    same_gap_total = same_gap_l + same_gap_r if np.isfinite(same_gap_l) and np.isfinite(same_gap_r) else np.nan
                    records.append({
                        "object_id": str(object_id),
                        "time_norm": current_time,
                        "passband": bands[band_idx],
                        "truth": float(truth_b[t_idx, band_idx]),
                        "row": t_idx,
                        "band_idx": band_idx,
                        "mjd": float(rows["mjd"].iloc[t_idx]),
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
                    })
                objects.append({
                    "object_id": str(object_id),
                    "mjd": rows["mjd"].to_numpy(np.float64),
                    "band_idx": band_idx_rows.astype(np.int64),
                    "flux": truth_b[np.arange(n_rows), band_idx_rows].astype(np.float64),
                    "hidden": hidden_rows,
                    "records": records,
                })
    return objects


def hidden_point_table(frame, object_ids, seed_base=None, strategy="gap_stratified", core=None, objects=None):
    """Hidden points as a DataFrame: object_id, time_norm, passband, mjd, truth (+ gaps)."""
    if objects is None:
        objects = extract_holdout_objects(frame, object_ids, seed_base, strategy, core)
    records = [rec for obj in objects for rec in obj["records"]]
    out = pd.DataFrame(records)
    if out.empty:
        return out
    return out.drop(columns=["row", "band_idx"])


# ----------------------------------------------------------------------------------------
# Predictors (per object; pure numpy / sklearn)
# ----------------------------------------------------------------------------------------
def _predict_object_mean(obj, dim):
    out = {}
    for band in range(dim):
        in_band = obj["band_idx"] == band
        query = np.where(in_band & obj["hidden"])[0]
        if len(query) == 0:
            continue
        visible = in_band & ~obj["hidden"]
        value = float(obj["flux"][visible].mean()) if visible.any() else 0.0
        for row in query:
            out[int(row)] = (value, np.nan)
    return out


def _predict_object_lin(obj, dim):
    out = {}
    for band in range(dim):
        in_band = obj["band_idx"] == band
        query = np.where(in_band & obj["hidden"])[0]
        if len(query) == 0:
            continue
        visible = in_band & ~obj["hidden"]
        if not visible.any():
            for row in query:
                out[int(row)] = (0.0, np.nan)
            continue
        t_vis = obj["mjd"][visible]
        order = np.argsort(t_vis, kind="mergesort")
        pred = np.interp(obj["mjd"][query], t_vis[order], obj["flux"][visible][order])  # constant extrapolation
        for row, value in zip(query, pred):
            out[int(row)] = (float(value), np.nan)
    return out


def _predict_object_gp(obj, dim, length_scale_init=GP_LENGTH_SCALE_INIT, noise_lower=GP_NOISE_LOWER):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

    out = {}
    lin = None
    n_fit = n_fallback = 0
    for band in range(dim):
        in_band = obj["band_idx"] == band
        query = np.where(in_band & obj["hidden"])[0]
        if len(query) == 0:
            continue
        visible = in_band & ~obj["hidden"]
        if visible.sum() < 3:
            if lin is None:
                lin = _predict_object_lin(obj, dim)
            for row in query:
                out[int(row)] = (lin[int(row)][0], np.nan)  # sigma filled from B-lin table later
            n_fallback += 1
            continue
        t0 = float(obj["mjd"][visible].min())
        x_vis = (obj["mjd"][visible] - t0).reshape(-1, 1)
        y_vis = obj["flux"][visible]
        kernel = (
            ConstantKernel(1.0, (1e-3, 1e3))
            * RBF(length_scale=length_scale_init, length_scale_bounds=(1.0, 1000.0))
            + WhiteKernel(noise_level=0.1, noise_level_bounds=(noise_lower, 1e1))
        )
        gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=0, random_state=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            warnings.simplefilter("ignore", UserWarning)
            try:
                gp.fit(x_vis, y_vis)
                mean, std = gp.predict((obj["mjd"][query] - t0).reshape(-1, 1), return_std=True)
            except Exception:
                mean, std = None, None
        if mean is None or not np.all(np.isfinite(mean)) or not np.all(np.isfinite(std)):
            if lin is None:
                lin = _predict_object_lin(obj, dim)
            for row in query:
                out[int(row)] = (lin[int(row)][0], np.nan)
            n_fallback += 1
            continue
        n_fit += 1
        for row, m, s in zip(query, mean, std):
            out[int(row)] = (float(m), float(s))
    return out, n_fit, n_fallback


def _gp_chunk(chunk, dim, noise_lower=GP_NOISE_LOWER):
    results = []
    for obj in chunk:
        pred, n_fit, n_fb = _predict_object_gp(obj, dim, noise_lower=noise_lower)
        results.append((obj["object_id"], pred, n_fit, n_fb))
    return results


def _strip(obj):
    return {k: obj[k] for k in ("object_id", "mjd", "band_idx", "flux", "hidden")}


# ----------------------------------------------------------------------------------------
# Sigma tables (train split, same strategy + seed) and DataFrame assembly
# ----------------------------------------------------------------------------------------
def _gap_bin_labels(core, gap_total):
    bins = list(core.cfg.eval_gap_bins_norm)
    labels = ["very_short", "short", "medium", "long"]
    cut = pd.cut(pd.Series(gap_total, dtype=float), bins=bins, labels=labels, include_lowest=True)
    return cut.astype(object).where(cut.notna(), "nan").to_numpy()


def _residual_sigma(resid, stat):
    resid = np.asarray(resid, dtype=np.float64)
    resid = resid[np.isfinite(resid)]
    if len(resid) == 0:
        return np.nan
    if stat == "rms":
        return float(np.sqrt(np.mean(resid ** 2)))
    return float(np.std(resid))


def fit_residual_sigma_table(points, by_gap, core, stat="std", min_points=MIN_POINTS_PER_SIGMA_CELL):
    """Residual-sigma lookup per band (and same-band gap bin) with global/band fallbacks."""
    resid = points["truth"].to_numpy(np.float64) - points["pred_mean"].to_numpy(np.float64)
    work = pd.DataFrame({"passband": points["passband"].to_numpy(), "resid": resid})
    work["gap_bin"] = _gap_bin_labels(core, points["same_band_gap_total_norm"].to_numpy()) if by_gap else "all"
    rows = [{"passband": "__global__", "gap_bin": "all", "sigma": _residual_sigma(work["resid"], stat), "n": len(work), "level": "global"}]
    for band, sub in work.groupby("passband"):
        rows.append({"passband": band, "gap_bin": "all", "sigma": _residual_sigma(sub["resid"], stat), "n": len(sub), "level": "band"})
        if by_gap:
            for gap_bin, cell in sub.groupby("gap_bin"):
                rows.append({"passband": band, "gap_bin": gap_bin, "sigma": _residual_sigma(cell["resid"], stat), "n": len(cell), "level": "band_gap"})
    table = pd.DataFrame(rows)
    table["usable"] = table["n"] >= min_points
    return table


def lookup_sigma(table, passbands, gap_total, by_gap, core):
    def get(band, gap_bin):
        row = table[(table["passband"] == band) & (table["gap_bin"] == gap_bin) & table["usable"]]
        return float(row["sigma"].iloc[0]) if len(row) else None

    global_sigma = float(table.loc[table["passband"] == "__global__", "sigma"].iloc[0])
    gap_bins = _gap_bin_labels(core, gap_total) if by_gap else np.full(len(passbands), "all", dtype=object)
    cache = {}
    out = np.empty(len(passbands), dtype=np.float64)
    for i, (band, gap_bin) in enumerate(zip(passbands, gap_bins)):
        key = (band, gap_bin)
        if key not in cache:
            value = get(band, gap_bin) if by_gap else None
            if value is None:
                value = get(band, "all")
            if value is None:
                value = global_sigma
            cache[key] = value
        out[i] = cache[key]
    return out


def _assemble(objects, preds, strategy):
    """Per-point DataFrame in the exact raw schema from predictions {oid: {row: (mean, std)}}."""
    rows = []
    for obj in objects:
        pobj = preds[obj["object_id"]]
        for rec in obj["records"]:
            mean, std = pobj[rec["row"]]
            row = {k: rec[k] for k in FIX9_RAW_COLUMNS if k in rec}
            row["pred_mean"] = mean
            row["pred_std"] = std
            rows.append(row)
    df = pd.DataFrame(rows)
    df["holdout_strategy"] = strategy
    return df


def finalize_point_metrics(df):
    """Fill pred_var / errors / nll / z / coverage from truth, pred_mean, pred_std (fix9 formulas)."""
    df = df.copy()
    var = np.clip(df["pred_std"].to_numpy(np.float64) ** 2, 1e-6, None)
    std = np.sqrt(var)
    err = df["pred_mean"].to_numpy(np.float64) - df["truth"].to_numpy(np.float64)
    df["pred_var"] = var
    df["pred_std"] = std
    df["abs_error"] = np.abs(err)
    df["squared_error"] = err ** 2
    df["nll"] = 0.5 * (np.log(2.0 * np.pi * var) + err ** 2 / var)
    df["z_score"] = (-err) / np.maximum(std, 1e-6)
    df["covered_1sigma"] = (np.abs(df["z_score"]) <= 1.0).astype(int)
    df["covered_2sigma"] = (np.abs(df["z_score"]) <= 2.0).astype(int)
    return df[RAW_COLUMNS].reset_index(drop=True)


def _point_means(objects, method, dim):
    fn = _predict_object_mean if method == "mean" else _predict_object_lin
    return {obj["object_id"]: fn(obj, dim) for obj in objects}


# ----------------------------------------------------------------------------------------
# Public API: imputation baselines
# ----------------------------------------------------------------------------------------
def imputation_baselines(
    frame,
    object_ids,
    split_name,
    seed_base,
    strategy,
    train_frame_for_sigma,
    train_object_ids,
    baselines=BASELINE_NAMES,
    n_jobs=None,
    sigma_stat="std",
    gp_noise_lower=GP_NOISE_LOWER,
    core=None,
    out_dir=None,
    return_details=False,
    verbose=True,
):
    """B-mean / B-lin / B-GP on the core's hidden points of ``object_ids``.

    ``frame`` / ``train_frame_for_sigma`` must already carry ``flux_norm`` (apply_band_scaler
    with the train-split scaler). sigma for B-mean (per band) and B-lin (per band x same-band
    gap bin) = std (``sigma_stat='std'``; 'rms' also available) of the residuals of the same
    predictor on the hidden points of the TRAIN split under the same strategy and seed_base.
    B-GP uses the GP predictive std; bands with <3 visible points fall back to B-lin
    (mean and sigma).

    Returns {name: DataFrame[RAW_COLUMNS]}; with ``return_details=True`` returns
    (dict, details) where details holds wall times, sigma tables and GP fit counts.
    """
    from joblib import Parallel, delayed

    core = core or get_core()
    dim = core.DIM
    strategy = strategy or "gap_stratified"
    n_jobs = int(n_jobs or os.cpu_count() or 1)
    details = {"split": split_name, "strategy": strategy, "seed_base": seed_base, "wall_time_s": {}, "n_jobs": n_jobs,
               "sigma_stat": sigma_stat, "gp_noise_lower": gp_noise_lower, "gp_length_scale_init": GP_LENGTH_SCALE_INIT}
    log = print if verbose else (lambda *a, **k: None)

    t0 = time.perf_counter()
    objects = extract_holdout_objects(frame, object_ids, seed_base, strategy, core)
    details["wall_time_s"]["mask_extract"] = time.perf_counter() - t0
    n_points = sum(len(o["records"]) for o in objects)
    log(f"[baselines:{split_name}] {len(objects)} objects with hidden points, {n_points} hidden points "
        f"({details['wall_time_s']['mask_extract']:.1f}s)")

    need_train = any(name in baselines for name in ("B-mean", "B-lin", "B-GP"))
    sigma_tables = {}
    if need_train:
        t0 = time.perf_counter()
        train_objects = extract_holdout_objects(train_frame_for_sigma, train_object_ids, seed_base, strategy, core)
        for method, name, by_gap in (("mean", "B-mean", False), ("lin", "B-lin", True)):
            if name not in baselines and not (name == "B-lin" and "B-GP" in baselines):
                continue
            train_df = _assemble(train_objects, _point_means(train_objects, method, dim), strategy)
            sigma_tables[name] = fit_residual_sigma_table(train_df, by_gap, core, stat=sigma_stat)
        details["wall_time_s"]["train_sigma"] = time.perf_counter() - t0
        details["n_train_sigma_points"] = int(sum(len(o["records"]) for o in train_objects))
        log(f"[baselines:{split_name}] train sigma from {details['n_train_sigma_points']} train hidden points "
            f"({details['wall_time_s']['train_sigma']:.1f}s)")
    details["sigma_tables"] = sigma_tables

    results = {}
    for method, name, by_gap in (("mean", "B-mean", False), ("lin", "B-lin", True)):
        if name not in baselines:
            continue
        t0 = time.perf_counter()
        df = _assemble(objects, _point_means(objects, method, dim), strategy)
        df["pred_std"] = lookup_sigma(sigma_tables[name], df["passband"].to_numpy(), df["same_band_gap_total_norm"].to_numpy(), by_gap, core)
        results[name] = finalize_point_metrics(df)
        details["wall_time_s"][name] = time.perf_counter() - t0

    if "B-GP" in baselines:
        t0 = time.perf_counter()
        light = [_strip(o) for o in objects]
        n_chunks = max(1, min(len(light), n_jobs * 4))
        chunks = [light[i::n_chunks] for i in range(n_chunks)]
        if n_jobs == 1 or len(chunks) == 1:
            parts = [_gp_chunk(c, dim, gp_noise_lower) for c in chunks]
        else:
            parts = Parallel(n_jobs=n_jobs, backend="loky")(delayed(_gp_chunk)(c, dim, gp_noise_lower) for c in chunks)
        preds, n_fit, n_fb = {}, 0, 0
        for part in parts:
            for oid, pred, nf, nb in part:
                preds[oid] = pred
                n_fit += nf
                n_fb += nb
        df = _assemble(objects, preds, strategy)
        missing = ~np.isfinite(df["pred_std"].to_numpy(np.float64))
        if missing.any():  # B-lin fallback sigma
            df.loc[missing, "pred_std"] = lookup_sigma(
                sigma_tables["B-lin"], df.loc[missing, "passband"].to_numpy(),
                df.loc[missing, "same_band_gap_total_norm"].to_numpy(), True, core)
        results["B-GP"] = finalize_point_metrics(df)
        details["wall_time_s"]["B-GP"] = time.perf_counter() - t0
        details["gp_band_fits"] = n_fit
        details["gp_band_fallbacks"] = n_fb
        details["gp_points_fallback"] = int(missing.sum())
        log(f"[baselines:{split_name}] B-GP: {n_fit} band GPs, {n_fb} band fallbacks to B-lin, "
            f"{details['wall_time_s']['B-GP']:.1f}s on {n_jobs} jobs")

    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for name, df in results.items():
            df.to_csv(out / f"v8_{name}_{split_name}_{strategy}_holdout_predictions_raw.csv", index=False)
        for name, table in sigma_tables.items():
            table.to_csv(out / f"v8_{name}_{strategy}_train_sigma_table.csv", index=False)
    if return_details:
        return results, details
    return results


# ----------------------------------------------------------------------------------------
# Public API: G-GBM classification baseline
# ----------------------------------------------------------------------------------------
def object_summary_features(frame, log_frame, object_ids, bands=("u", "g", "r", "i", "z", "y"), global_cols=("Z", "EBV")):
    """Per-object features: per band n/mean/std/min/max/skew of flux_norm + mean flux_err_norm;
    overall time span (days) and n_obs; global metadata columns."""
    wanted = pd.Index(pd.Series(list(object_ids), dtype=str).unique())
    sub = frame[frame["object_id"].astype(str).isin(set(wanted))]
    err_col = "flux_err_norm" if "flux_err_norm" in sub.columns else "flux_err"
    grouped = sub.groupby(["object_id", "passband"])
    stats = grouped["flux_norm"].agg(["size", "mean", "std", "min", "max", "skew"])
    stats["err_mean"] = grouped[err_col].mean()
    stats = stats.rename(columns={"size": "n"}).unstack("passband")
    stats.columns = [f"{band}_{stat}" for stat, band in stats.columns]
    cols = [f"{band}_{stat}" for band in bands for stat in ("n", "mean", "std", "min", "max", "skew", "err_mean")]
    stats = stats.reindex(index=wanted, columns=cols)
    for band in bands:
        stats[f"{band}_n"] = stats[f"{band}_n"].fillna(0.0)
    overall = sub.groupby("object_id")["mjd"].agg(["min", "max", "size"])
    stats["time_span_days"] = (overall["max"] - overall["min"]).reindex(wanted)
    stats["n_obs"] = overall["size"].reindex(wanted).fillna(0.0)
    meta = log_frame.assign(object_id=log_frame["object_id"].astype(str)).set_index("object_id")
    for col in global_cols:
        stats[col] = pd.to_numeric(meta[col], errors="coerce").reindex(wanted)
    stats.index.name = "object_id"
    return stats.astype(float)


def _binary_metrics(labels, prob, threshold):
    from sklearn.metrics import average_precision_score, brier_score_loss, fbeta_score, precision_score, recall_score, roc_auc_score

    labels = np.asarray(labels, dtype=int)
    prob = np.asarray(prob, dtype=np.float64)
    pred = (prob >= threshold).astype(int)
    base = float(labels.mean())
    return {
        "n": int(len(labels)),
        "n_pos": int(labels.sum()),
        "pr_auc": float(average_precision_score(labels, prob)),
        "roc_auc": float(roc_auc_score(labels, prob)),
        "brier": float(brier_score_loss(labels, prob)),
        "base_rate_brier": float(np.mean((labels - base) ** 2)),
        "f2": float(fbeta_score(labels, pred, beta=2.0, zero_division=0)),
        "precision": float(precision_score(labels, pred, zero_division=0)),
        "recall": float(recall_score(labels, pred, zero_division=0)),
        "positive_rate": float(pred.mean()),
        "threshold": float(threshold),
    }


def classification_gbm_baseline(train_log, frame, split_map, global_cols=("Z", "EBV"), seed=0, out_dir=None):
    """G-GBM: HistGradientBoosting on per-object summary features, Platt-calibrated on
    validation decision scores, threshold = argmax F2 on validation over 0.01..0.99.

    Returns {"validation": df, "internal_test": df, "metrics": {split: dict}, "threshold": t,
    "feature_names": [...], "wall_time_s": s}; df columns: object_id, label, probability.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import fbeta_score

    t_start = time.perf_counter()
    label_map = train_log.assign(object_id=train_log["object_id"].astype(str)).set_index("object_id")["target"].astype(int)
    splits = {name: [str(o) for o in split_map[name]] for name in ("train", "validation", "internal_test")}
    feats = {name: object_summary_features(frame, train_log, ids, global_cols=global_cols) for name, ids in splits.items()}
    labels = {name: label_map.reindex(feats[name].index).to_numpy() for name in splits}

    model = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, early_stopping=False, class_weight="balanced", random_state=seed)
    model.fit(feats["train"].to_numpy(), labels["train"])
    scores = {name: model.decision_function(feats[name].to_numpy()) for name in ("validation", "internal_test")}
    platt = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    platt.fit(scores["validation"].reshape(-1, 1), labels["validation"])
    probs = {name: platt.predict_proba(s.reshape(-1, 1))[:, 1] for name, s in scores.items()}

    grid = np.round(np.arange(0.01, 0.99 + 1e-9, 0.01), 2)
    f2 = [fbeta_score(labels["validation"], (probs["validation"] >= t).astype(int), beta=2.0, zero_division=0) for t in grid]
    threshold = float(grid[int(np.argmax(f2))])

    result = {"threshold": threshold, "feature_names": list(feats["train"].columns), "metrics": {},
              "platt": {"a": float(platt.coef_[0, 0]), "b": float(platt.intercept_[0])}}
    for name in ("validation", "internal_test"):
        result[name] = pd.DataFrame({"object_id": feats[name].index.to_numpy(), "label": labels[name], "probability": probs[name]})
        result["metrics"][name] = _binary_metrics(labels[name], probs[name], threshold)
    result["wall_time_s"] = time.perf_counter() - t_start
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for name in ("validation", "internal_test"):
            result[name].to_csv(out / f"v8_G-GBM_seed{seed}_{name}_predictions.csv", index=False)
        pd.DataFrame([{"split": k, "seed": seed, **v} for k, v in result["metrics"].items()]).to_csv(
            out / f"v8_G-GBM_seed{seed}_metrics.csv", index=False)
    return result


# ----------------------------------------------------------------------------------------
# Data helpers (read-only) and fix9-mask comparison
# ----------------------------------------------------------------------------------------
def load_fix9_data(data_root=DEFAULT_DATA_ROOT, split_csv=DEFAULT_SPLIT_CSV, core=None, verbose=False):
    """train_log, band-scaled train frame, split_map (fix9 split), band_scaler."""
    import contextlib
    import io

    core = core or get_core()
    root = Path(data_root)
    train_log = pd.read_csv(root / "train_log.csv")
    train_log["object_id"] = train_log["object_id"].astype(str)
    sink = contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO())
    with sink:
        train_raw = core.load_all_splits(root, core.cfg.train_file)
    split = pd.read_csv(split_csv)
    split["object_id"] = split["object_id"].astype(str)
    split_map = {name: split.loc[split["split"] == name, "object_id"].tolist() for name in ("train", "validation", "internal_test")}
    band_scaler = core.fit_band_scaler(train_raw[train_raw["object_id"].isin(set(split_map["train"]))])
    frame = core.apply_band_scaler(train_raw, band_scaler)
    return train_log, frame, split_map, band_scaler


def compare_hidden_sets(ours, theirs, tol=1e-6):
    """Overlap of (object_id, passband, time_norm) between two holdout DataFrames."""
    a = ours[KEY_COLUMNS].copy()
    b = theirs[KEY_COLUMNS].copy()
    for df in (a, b):
        df["object_id"] = df["object_id"].astype(str)
        df["t_key"] = np.round(df["time_norm"].astype(float) / tol).astype(np.int64)
    ka = set(zip(a["object_id"], a["passband"], a["t_key"]))
    kb = set(zip(b["object_id"], b["passband"], b["t_key"]))
    return {"n_ours": len(ka), "n_reference": len(kb), "n_common": len(ka & kb),
            "only_ours": len(ka - kb), "only_reference": len(kb - ka), "identical": ka == kb}


def summarize_row(core, df, name, split, sigma_kind):
    s = core.summarize_imputation_quality(df, prefix="x")
    return {"method": name, "split": split, "sigma": sigma_kind, "n": s["x_n_holdout_points"],
            "mae": s["x_impute_mae"], "rmse": s["x_impute_rmse"], "nll": s["x_impute_nll"],
            "cov1": s["x_coverage_1sigma"], "cov2": s["x_coverage_2sigma"],
            "err_unc_corr": s["x_error_uncertainty_corr"], "gap_unc_corr": s["x_same_gap_uncertainty_corr"]}


def run_fix9mask(out_dir, seed_base=20260621, strategy="gap_stratified", n_jobs=None, data_root=DEFAULT_DATA_ROOT,
                 split_csv=DEFAULT_SPLIT_CSV, fix9_dir=FIX9_OUT_DIR, gbm_seeds=(0, 1)):
    core = get_core()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    train_log, frame, split_map, band_scaler = load_fix9_data(data_root, split_csv, core)
    fix9 = {
        "validation": pd.read_csv(Path(fix9_dir) / "ver7_fix9_best_val_imputation_holdout_predictions_raw.csv", float_precision="round_trip"),
        "internal_test": pd.read_csv(Path(fix9_dir) / "ver7_fix9_best_internal_imputation_holdout_predictions_raw.csv", float_precision="round_trip"),
    }
    preds, timing, overlap, rows, cal_tables = {}, [], [], [], []
    for split in ("validation", "internal_test"):
        res, det = imputation_baselines(frame, split_map[split], split, seed_base, strategy, frame, split_map["train"],
                                        n_jobs=n_jobs, core=core, out_dir=out, return_details=True)
        preds[split] = res
        for stage, sec in det["wall_time_s"].items():
            timing.append({"split": split, "stage": stage, "seconds": sec, "n_jobs": det["n_jobs"]})
        keys = hidden_point_table(frame, split_map[split], seed_base, strategy, core)
        keys.to_csv(out / f"v8_hidden_points_{split}_{strategy}.csv", index=False)
        cmp = compare_hidden_sets(res["B-lin"], fix9[split])
        # Also check truth agreement on the common keys.
        merged = res["B-lin"][KEY_COLUMNS + ["truth", "same_band_gap_total_norm"]].merge(
            fix9[split][KEY_COLUMNS + ["truth", "same_band_gap_total_norm"]], on=KEY_COLUMNS, suffixes=("", "_fix9"))
        cmp.update({"split": split, "n_exact_key_merge": len(merged),
                    "max_abs_truth_diff": float((merged["truth"] - merged["truth_fix9"]).abs().max()),
                    "max_abs_gap_total_diff": float((merged["same_band_gap_total_norm"] - merged["same_band_gap_total_norm_fix9"]).abs().max()),
                    "n_gp_band_fits": det.get("gp_band_fits"), "n_gp_band_fallbacks": det.get("gp_band_fallbacks")})
        overlap.append(cmp)
    # Metrics: raw sigma and fix9 calibrator (fit on validation, applied to both).
    methods = {name: {s: preds[s][name] for s in preds} for name in BASELINE_NAMES}
    methods["mTAN-fix9"] = {s: fix9[s][FIX9_RAW_COLUMNS] for s in fix9}
    for name, by_split in methods.items():
        calibrator = core.fit_imputation_uncertainty_calibrator(by_split["validation"])
        cal_tables.append(calibrator.assign(method=name))
        for split, df in by_split.items():
            rows.append(summarize_row(core, df, name, split, "raw"))
            cal = core.apply_imputation_uncertainty_calibration(df, calibrator)
            rows.append(summarize_row(core, cal, name, split, "fix9_calibrator_fit_on_val"))
            if name != "mTAN-fix9":
                cal.to_csv(out / f"v8_{name}_{split}_{strategy}_holdout_predictions_calibrated.csv", index=False)
            if name != "mTAN-fix9" and split == "internal_test":
                for sub, label in ((df, "raw"), (cal, "cal")):
                    by_band, by_gap, _ = _grouped(core, sub)
                    by_band.assign(method=name, sigma=label).to_csv(out / f"v8_{name}_internal_test_{label}_by_band.csv", index=False)
                    by_gap.assign(method=name, sigma=label).to_csv(out / f"v8_{name}_internal_test_{label}_by_same_band_gap.csv", index=False)
    table = pd.DataFrame(rows)
    table.to_csv(out / "v8_baselines_fix9mask_metrics.csv", index=False)
    pd.concat(cal_tables, ignore_index=True).to_csv(out / "v8_baselines_fix9_calibrators.csv", index=False)
    pd.DataFrame(overlap).to_csv(out / "v8_hidden_set_overlap_vs_fix9.csv", index=False)
    gbm_rows = []
    for seed in gbm_seeds:
        g = classification_gbm_baseline(train_log, frame, split_map, seed=seed, out_dir=out)
        timing.append({"split": "all", "stage": f"G-GBM_seed{seed}", "seconds": g["wall_time_s"], "n_jobs": os.cpu_count()})
        for split, m in g["metrics"].items():
            gbm_rows.append({"seed": seed, "split": split, **m})
    gbm = pd.DataFrame(gbm_rows)
    gbm.to_csv(out / "v8_G-GBM_metrics_all_seeds.csv", index=False)
    timing.append({"split": "all", "stage": "total", "seconds": time.perf_counter() - t_all, "n_jobs": os.cpu_count()})
    timing = pd.DataFrame(timing)
    timing.to_csv(out / "v8_baselines_timing.csv", index=False)
    meta = {"core": "reference" if getattr(core, "IS_FIX9_REFERENCE", False) else "rapo_core",
            "seed_base": seed_base, "strategy": strategy, "sigma_stat": "std", "gbm_seeds": list(gbm_seeds),
            "gp_noise_lower": GP_NOISE_LOWER, "gp_length_scale_init_days": GP_LENGTH_SCALE_INIT,
            "numpy": np.__version__}
    (out / "v8_baselines_run_meta.json").write_text(json.dumps(meta, indent=2))
    return table, pd.DataFrame(overlap), gbm, timing


def _grouped(core, df):
    """grouped_imputation_report without its file writes (it saves into cfg.work_dir)."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp, _temporary_cfg(core, work_dir=tmp):
        return core.grouped_imputation_report(df, "tmp")


def _main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fix9mask", help="full baselines on the fix9 reporting mask + comparison")
    p.add_argument("--out", default=str(NEW_DIR / "results" / "baselines_fix9mask"))
    p.add_argument("--seed-base", type=int, default=20260621)
    p.add_argument("--strategy", default="gap_stratified")
    p.add_argument("--n-jobs", type=int, default=None)
    args = parser.parse_args(argv)
    table, overlap, gbm, timing = run_fix9mask(args.out, args.seed_base, args.strategy, args.n_jobs)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(overlap.to_string(index=False))
        print(table.to_string(index=False))
        print(gbm.to_string(index=False))
        print(timing.to_string(index=False))


if __name__ == "__main__":
    _main()
