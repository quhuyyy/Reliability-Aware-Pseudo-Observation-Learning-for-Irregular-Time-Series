"""Masked-holdout imputation evaluation and grouped quality reports."""

import math
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm
import torch

from rapo_its.config import BANDS, cfg, DIM
from rapo_its.utils import latent_mc_noise, rng_isolated
from rapo_its.imputation.masks import (
    block8_validation_mask_seeds,
    make_fixed_interpolation_mask,
    pretrain_selection_mask_seeds,
)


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
