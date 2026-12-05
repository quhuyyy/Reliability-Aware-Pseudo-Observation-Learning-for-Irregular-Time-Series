"""Pseudo-observation generation, variance filtering and reliability weights."""

import math
import warnings

import numpy as np
import pandas as pd
from tqdm.auto import tqdm
import torch

from rapo_its import state
from rapo_its.config import BAND2IDX, BANDS, cfg, DIM, out_path
from rapo_its.state import get_current_calibrator
from rapo_its.utils import latent_mc_noise, rng_isolated
from rapo_its.data.export import prepare_pseudo_point_frame
from rapo_its.imputation.calibration import calibrated_variance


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
    rec.eval()
    dec.eval()
    use_calibration = bool(cfg.use_calibrated_pseudo_variance)
    if use_calibration:
        calibrator = get_current_calibrator() if calibrator is None else calibrator
        if calibrator is None or (hasattr(calibrator, "empty") and calibrator.empty):
            if not state._CALIBRATOR_WARNED:
                warnings.warn(
                    "generate_pseudo_points: use_calibrated_pseudo_variance=True but no "
                    "calibrator has been fit; falling back to raw MC variance."
                )
                state._CALIBRATOR_WARNED = True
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
