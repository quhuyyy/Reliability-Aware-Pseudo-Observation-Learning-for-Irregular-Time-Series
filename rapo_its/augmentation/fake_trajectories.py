"""Block 7: minority-class fake trajectory generation in the imputer's latent space,
quality / usefulness filters and the per-round fake bank."""

import math
import zlib

import numpy as np
import pandas as pd
from tqdm.auto import tqdm
import torch

from rapo_its.config import BAND2IDX, cfg, out_path
from rapo_its.utils import _deadline_passed, _safe_corr_np, stable_seed
from rapo_its.data.export import prepare_pseudo_point_frame
from rapo_its.imputation.pseudo_points import encode_object
from rapo_its.classification.dataset import make_classifier_loader, ReliabilitySequenceDataset
from rapo_its.classification.calibration import classifier_probabilities


# Block 7: Imbalance-aware fake trajectory generation
def infer_block7_minority_label(log_frame, object_ids=None):
    """Infer the minority target label from object-level counts."""
    frame = log_frame.copy()
    frame["object_id"] = frame["object_id"].astype(str)
    if object_ids is not None:
        wanted = set(str(x) for x in object_ids)
        frame = frame[frame["object_id"].isin(wanted)]
    counts = frame.groupby("target")["object_id"].nunique().sort_values()
    if counts.empty:
        return 1
    return int(counts.index[0])


def _empty_block7_fake_summary():
    return {
        "block7_hard_objects": 0,  # backward-compatible name; equals source count in fix4
        "block7_source_objects": 0,
        "block7_candidate_fake_objects": 0,
        "block7_candidate_fake_rows": 0,
        "block7_accepted_fake_objects": 0,
        "block7_accepted_fake_rows": 0,
        "block7_fake_bank_objects": 0,
        "block7_fake_bank_rows": 0,
        "block7_fake_reliability_mean": np.nan,
        "block7_fake_var_mean": np.nan,
        "block7_fake_shape_corr_mean": np.nan,
        "block7_usefulness_kept_objects": 0,
        "block7_usefulness_rejected_objects": 0,
        "block7_classifier_usefulness_mean": np.nan,
        "block7_classifier_label_consistency_mean": np.nan,
        "block7_minority_label": np.nan,
        "block7_generator_feedback_objects": 0,
        "block7_generator_feedback_score_mean": np.nan,
        "block7_inner_iters_completed": 0,
        "block7_inner_best_score": np.nan,
        "block7_inner_last_score": np.nan,
        "block7_inner_no_improve": 0,
        "block7_inner_stop_reason": "",
    }


@torch.no_grad()
def build_block7_class_latent_bank(
    rec, train_frame, train_log, train_object_ids, device, rng
):
    """Encode real training objects into per-class latent banks for Block 7."""
    log_index = train_log.copy()
    log_index["object_id"] = log_index["object_id"].astype(str)
    log_index = log_index.set_index("object_id")
    wanted = [str(oid) for oid in train_object_ids if str(oid) in log_index.index]
    frame = train_frame[train_frame["object_id"].astype(str).isin(wanted)].copy()
    groups = {
        oid: group.sort_values("mjd").reset_index(drop=True)
        for oid, group in frame.groupby("object_id", sort=False)
    }
    ids_by_label = {0: [], 1: []}
    for oid in wanted:
        if oid not in groups:
            continue
        label = int(log_index.loc[oid].get("target", 0))
        if label in ids_by_label:
            ids_by_label[label].append(oid)

    bank = {0: [], 1: []}
    stats = {}
    for label, ids in ids_by_label.items():
        if len(ids) > cfg.fake_class_bank_max_per_class:
            ids = list(
                rng.choice(
                    np.asarray(ids, dtype=object),
                    size=cfg.fake_class_bank_max_per_class,
                    replace=False,
                )
            )
        for oid in ids:
            try:
                rows, mean, logvar, _, _ = encode_object(
                    rec, groups[oid], device
                )
            except Exception:
                continue
            if len(rows) < 3:
                continue
            bank[label].append(
                {
                    "object_id": oid,
                    "mean": mean.detach().cpu(),
                    "logvar": logvar.detach().cpu(),
                }
            )
        if bank[label]:
            means = torch.cat([item["mean"] for item in bank[label]], dim=0)
            center = means.mean(dim=0, keepdim=True)
            scale = means.std(dim=0, keepdim=True).clamp_min(0.05)
            stats[label] = {
                "center": center,
                "scale": scale,
                "n": len(bank[label]),
            }
    return bank, stats


def select_block7_minority_sources(
    object_ids,
    labels,
    probabilities=None,
    entropy=None,
    threshold=None,
    minority_label=None,
):
    """Select all minority-class training objects as Block 7 fake sources.

    In fix4, class imbalance itself defines the hard class. Therefore every
    training object with target == minority_label is a source candidate for fake
    trajectory generation. Classifier probabilities/entropy are optional
    diagnostics only; they no longer decide which source objects are used.
    """
    if object_ids is None or len(object_ids) == 0:
        return pd.DataFrame()
    labels_arr = np.asarray(labels, dtype=np.int64)
    if minority_label is None or int(minority_label) < 0:
        values, counts = np.unique(labels_arr, return_counts=True)
        minority_label = int(values[np.argmin(counts)]) if len(values) else 1
    minority_label = int(minority_label)
    n_items = len(labels_arr)

    if probabilities is None:
        probabilities_arr = np.full(n_items, np.nan, dtype=np.float64)
    else:
        probabilities_arr = np.asarray(probabilities, dtype=np.float64)
        if len(probabilities_arr) != n_items:
            probabilities_arr = np.full(n_items, np.nan, dtype=np.float64)

    if entropy is None:
        entropy_arr = np.full(n_items, np.nan, dtype=np.float64)
    else:
        entropy_arr = np.asarray(entropy, dtype=np.float64)
        if len(entropy_arr) != n_items:
            entropy_arr = np.full(n_items, np.nan, dtype=np.float64)

    threshold_value = float(threshold) if threshold is not None and np.isfinite(threshold) else np.nan
    if np.isfinite(threshold_value):
        prediction = (probabilities_arr >= threshold_value).astype(int)
    else:
        prediction = np.full(n_items, -1, dtype=np.int64)

    frame = pd.DataFrame(
        {
            "object_id": [str(x) for x in object_ids],
            "target": labels_arr,
            "probability_tde": probabilities_arr,
            "predictive_entropy": entropy_arr,
            "prediction": prediction,
        }
    )
    frame["is_rare"] = frame["target"] == minority_label
    sources = frame[frame["is_rare"]].copy() if cfg.block7_minority_only else frame.copy()
    if sources.empty:
        return pd.DataFrame()

    # Backward-compatible diagnostics for existing reports. These columns no
    # longer control source selection in fix4.
    sources["rare_missed"] = (
        sources["prediction"].ge(0) & (sources["prediction"] != sources["target"])
    )
    sources["high_entropy"] = False
    sources["near_boundary"] = False
    sources["hard_object"] = sources["is_rare"]
    sources["minority_source"] = sources["is_rare"]
    sources["source_selection"] = "all_minority_by_target"
    sources["priority"] = 1.0
    sources["minority_label"] = minority_label
    sources = sources.sort_values("object_id").reset_index(drop=True)
    if cfg.fake_max_hard_objects_per_round and cfg.fake_max_hard_objects_per_round > 0:
        sources = sources.head(cfg.fake_max_hard_objects_per_round).reset_index(drop=True)
    return sources


def _add_same_band_fake_gaps(frame):
    if frame.empty:
        return frame
    out = frame.sort_values(["object_id", "mjd", "passband"]).copy()
    out["gap_l"] = 0.0
    out["gap_r"] = 0.0
    for _, group in out.groupby(["object_id", "passband"], sort=False):
        indices = group.sort_values("mjd").index.to_list()
        times = out.loc[indices, "mjd"].to_numpy(np.float64)
        for local_index, row_index in enumerate(indices):
            if local_index > 0:
                out.loc[row_index, "gap_l"] = float(times[local_index] - times[local_index - 1])
            if local_index + 1 < len(indices):
                out.loc[row_index, "gap_r"] = float(times[local_index + 1] - times[local_index])
    return out.reset_index(drop=True)


@torch.no_grad()
def generate_fake_trajectories(
    rec,
    dec,
    train_frame,
    train_log,
    hard_df,
    device,
    round_name,
    train_object_ids=None,
    minority_label=None,
    generator_feedback=None,
):
    """Generate complete fake light-curve variants from minority source objects.

    Block 7 is intentionally different from pseudo-point generation. It creates
    object-level synthetic trajectories from class-consistent mTAN latent
    perturbations, then later filters them before classifier retraining.
    """
    if hard_df is None or hard_df.empty:
        return pd.DataFrame()
    if minority_label is None or int(minority_label) < 0:
        minority_label = infer_block7_minority_label(train_log, train_object_ids)
    minority_label = int(minority_label)
    generator_feedback = generator_feedback or {}
    rec.eval()
    dec.eval()
    wanted = set(hard_df["object_id"].astype(str))
    source_groups = {
        oid: group.sort_values("mjd").reset_index(drop=True)
        for oid, group in train_frame[
            train_frame["object_id"].isin(wanted)
        ].groupby("object_id", sort=False)
    }
    log_index = train_log.copy()
    log_index["object_id"] = log_index["object_id"].astype(str)
    log_index = log_index.set_index("object_id")
    hard_index = hard_df.set_index("object_id")
    rng_seed = (cfg.seed + zlib.crc32(str(round_name).encode("utf-8"))) % (2**32)
    rng = np.random.default_rng(rng_seed)
    bank_ids = train_object_ids if train_object_ids is not None else wanted
    class_bank, class_stats = build_block7_class_latent_bank(
        rec, train_frame, train_log, bank_ids, device, rng
    )
    records = []

    for object_id, original_rows in tqdm(
        source_groups.items(), desc=f"Block7 fake trajectories | {round_name}"
    ):
        object_id = str(object_id)
        if len(original_rows) < 3 or object_id not in log_index.index:
            continue
        label = int(log_index.loc[object_id].get("target", 0))
        if cfg.block7_minority_only and label != minority_label:
            continue
        feedback = generator_feedback.get(object_id, {})
        feedback_score = float(feedback.get("score", 0.5))
        if not np.isfinite(feedback_score):
            feedback_score = 0.5
        feedback_score = float(np.clip(feedback_score, 0.0, 1.0))
        n_fake = int(cfg.fake_max_per_object)
        if label == minority_label:
            n_fake *= int(cfg.fake_minority_multiplier)
        if cfg.block7_minority_only:
            n_fake = max(1, int(cfg.fake_max_per_object) * int(cfg.fake_minority_multiplier))
        if feedback_score >= cfg.block7_feedback_extra_fake_min_score:
            n_fake += 1
        elif feedback_score < cfg.block7_feedback_low_score:
            n_fake = max(1, n_fake - 1)
        rows, mean, logvar, t0, span = encode_object(rec, original_rows, device)
        if len(rows) > cfg.classifier_max_seq_len:
            keep = np.linspace(
                0, len(rows) - 1, cfg.classifier_max_seq_len
            ).round().astype(int)
            rows = rows.iloc[keep].reset_index(drop=True)
        base_mjd_all = rows["mjd"].to_numpy(np.float32)
        base_flux_all = rows["flux_norm"].to_numpy(np.float32)
        band_idx_all = rows["passband"].map(BAND2IDX).fillna(0).to_numpy(np.int64)
        band_names_all = rows["passband"].astype(str).to_numpy()
        # v8-S7.2: source real flux_err_norm per band, resampled for the fakes.
        source_err_by_band = {}
        if "flux_err_norm" in rows.columns:
            for band_name, band_rows in rows.groupby("passband", sort=False):
                values = pd.to_numeric(band_rows["flux_err_norm"], errors="coerce").to_numpy(np.float64)
                values = values[np.isfinite(values)]
                if len(values):
                    source_err_by_band[str(band_name)] = values
        mjd_span = max(float(base_mjd_all.max() - base_mjd_all.min()), 1.0)
        hard_row = hard_index.loc[object_id] if object_id in hard_index.index else {}
        source_prob = float(getattr(hard_row, "get", lambda k, d=None: d)("probability_tde", np.nan))
        source_entropy = float(getattr(hard_row, "get", lambda k, d=None: d)("predictive_entropy", np.nan))

        for fake_index in range(n_fake):
            class_items = class_bank.get(label, [])
            class_stat = class_stats.get(label)
            has_class_bank = (
                class_stat is not None
                and len(class_items) >= cfg.fake_min_class_bank_size
            )
            if has_class_bank:
                guide = class_items[int(rng.integers(0, len(class_items)))]
                guide_mean = guide["mean"].to(device)
                guide_logvar = guide["logvar"].to(device)
                class_center = class_stat["center"].to(device)
                class_scale = class_stat["scale"].to(device)
                mix = float(cfg.fake_class_mix_weight)
                # If earlier fake variants from this source were weak, pull the
                # next latent sample closer to the class-consistent region.
                mix = float(
                    np.clip(
                        mix
                        + cfg.block7_feedback_mix_boost
                        * max(0.0, 0.5 - feedback_score),
                        0.0,
                        0.85,
                    )
                )
                latent_base = (1.0 - mix) * mean + mix * guide_mean
                latent_logvar = (1.0 - mix) * logvar + mix * guide_logvar
                class_neighbor_id = guide["object_id"]
                class_bank_size = int(class_stat["n"])
            else:
                latent_base = mean
                latent_logvar = logvar
                class_center = mean
                class_scale = torch.exp(0.5 * logvar).clamp_min(0.05)
                class_neighbor_id = object_id
                class_bank_size = len(class_items)
                mix = 0.0

            noise_multiplier = (
                cfg.block7_feedback_noise_floor
                + (cfg.block7_feedback_noise_ceiling - cfg.block7_feedback_noise_floor)
                * feedback_score
            )
            noise_scale = float(cfg.fake_latent_noise_scale * noise_multiplier)
            eps = torch.randn_like(latent_base) * noise_scale
            latent = latent_base + eps * torch.exp(0.5 * latent_logvar)
            source_scale = torch.exp(0.5 * logvar).clamp_min(0.05)
            latent_distance = float(
                torch.sqrt(
                    torch.mean(((latent - mean) / source_scale).detach() ** 2)
                ).cpu().item()
            )
            class_center_distance = float(
                torch.sqrt(
                    torch.mean(((latent - class_center) / class_scale).detach() ** 2)
                ).cpu().item()
            )
            shift = rng.uniform(
                -cfg.fake_time_shift_max,
                cfg.fake_time_shift_max,
            ) * mjd_span
            jitter = rng.normal(
                0.0,
                cfg.fake_time_jitter_std * mjd_span,
                size=len(base_mjd_all),
            ).astype(np.float32)
            fake_mjd = base_mjd_all + shift + jitter
            raw_query_norm = ((fake_mjd - t0) / span).astype(np.float32)
            keep_points = np.ones(len(fake_mjd), dtype=bool)
            if cfg.fake_time_drop_out_of_range:
                # v8-S7.3: drop points shifted outside the encoded window instead
                # of clipping them onto t=0/1 (fix9 clip created duplicate query
                # times with identical decoded flux).
                inside = (raw_query_norm >= 0.0) & (raw_query_norm <= 1.0)
                if inside.sum() >= 3:
                    keep_points = inside
            fake_mjd = fake_mjd[keep_points]
            base_mjd = base_mjd_all[keep_points]
            base_flux = base_flux_all[keep_points]
            band_idx = band_idx_all[keep_points]
            band_names = band_names_all[keep_points]
            if cfg.fake_time_drop_out_of_range:
                query_norm_np = raw_query_norm[keep_points].astype(np.float32)
            else:
                query_norm_np = np.clip(raw_query_norm, 0.0, 1.0).astype(np.float32)
            query_norm = torch.tensor(
                query_norm_np[None, :], dtype=torch.float32, device=device
            )
            samples = []
            n_samples = max(2, int(cfg.pseudo_mc_samples // 2))
            for sample_index in range(n_samples):
                if sample_index == 0:
                    latent_sample = latent
                else:
                    latent_sample = latent + (
                        torch.randn_like(latent)
                        * torch.exp(0.5 * logvar)
                        * 0.10
                    )
                samples.append(dec(latent_sample, query_norm)[0])
            stacked = torch.stack(samples, dim=0)
            pred_mean = stacked.mean(dim=0).cpu().numpy()
            pred_var = stacked.var(dim=0, unbiased=False).clamp_min(1e-6).cpu().numpy()
            n_points = len(fake_mjd)
            selected_flux = pred_mean[np.arange(n_points), band_idx]
            selected_var = pred_var[np.arange(n_points), band_idx]
            shape_corr = _safe_corr_np(base_flux, selected_flux)
            fake_var_mean = float(np.mean(selected_var))
            flux_range_ok = bool(
                np.isfinite(selected_flux).all()
                and np.nanmax(np.abs(selected_flux)) <= cfg.fake_flux_abs_max
            )
            fake_id = f"fake_{round_name}_src_{object_id}_n{fake_index}"
            log_row = log_index.loc[object_id]
            fake_flux_err = np.sqrt(selected_var.astype(np.float64))
            if cfg.fake_resample_flux_err and source_err_by_band:
                # v8-S7.2: resample the source's real same-band flux_err_norm
                # (with replacement); separate seeded RNG keeps the main stream intact.
                err_rng = np.random.default_rng(stable_seed(cfg.seed, f"fakeerr:{fake_id}"))
                for point_index in range(n_points):
                    pool = source_err_by_band.get(str(band_names[point_index]))
                    if pool is not None:
                        fake_flux_err[point_index] = float(pool[int(err_rng.integers(0, len(pool)))])
            for row_index in range(n_points):
                record = {
                    "object_id": fake_id,
                    "source_object_id": object_id,
                    "mjd": float(fake_mjd[row_index]),
                    "passband": str(band_names[row_index]),
                    "flux_norm": float(selected_flux[row_index]),
                    "flux_err_norm": float(fake_flux_err[row_index]),
                    "pred_var": float(selected_var[row_index]),
                    "mask": 0.0,
                    "fake_flag": 1.0,
                    "target": label,
                    "minority_label": minority_label,
                    "fake_round": round_name,
                    "fake_index": fake_index,
                    "generator_feedback_score": feedback_score,
                    "generator_noise_scale": noise_scale,
                    "generator_mix_weight": mix,
                    "source_probability": source_prob,
                    "source_entropy": source_entropy,
                    "latent_distance": latent_distance,
                    "class_center_distance": class_center_distance,
                    "class_neighbor_id": class_neighbor_id,
                    "class_bank_size": class_bank_size,
                    "shape_corr": shape_corr,
                    "fake_var_mean": fake_var_mean,
                    "flux_range_ok": flux_range_ok,
                }
                for column in cfg.fake_metadata_columns:
                    record[column] = log_row.get(column, np.nan)
                records.append(record)
    if not records:
        return pd.DataFrame()
    fake_points = _add_same_band_fake_gaps(pd.DataFrame(records))
    return prepare_pseudo_point_frame(fake_points, source_kind="fake_trajectory")


def filter_fake_trajectories(fake_frame):
    """Accept/reweight only plausible and useful Block 7 fake trajectories."""
    summary = _empty_block7_fake_summary()
    if fake_frame is None or fake_frame.empty:
        return pd.DataFrame(), summary
    group = (
        fake_frame.groupby("object_id", sort=False)
        .agg(
            source_object_id=("source_object_id", "first"),
            target=("target", "first"),
            fake_rows=("flux_norm", "size"),
            fake_var_mean=("fake_var_mean", "first"),
            shape_corr=("shape_corr", "first"),
            latent_distance=("latent_distance", "first"),
            class_center_distance=("class_center_distance", "first"),
            flux_range_ok=("flux_range_ok", "first"),
            source_entropy=("source_entropy", "first"),
        )
        .reset_index()
    )
    var_cut = float(group["fake_var_mean"].quantile(cfg.fake_var_quantile))
    if not np.isfinite(var_cut):
        var_cut = float(group["fake_var_mean"].mean())
    var_cut = max(var_cut, 1e-6)
    group["accepted"] = (
        (group["fake_var_mean"] <= var_cut)
        & (group["latent_distance"] <= cfg.fake_latent_distance_max)
        & (group["class_center_distance"] <= cfg.fake_class_center_distance_max)
        & (group["shape_corr"] >= cfg.fake_shape_corr_min)
        & (group["flux_range_ok"].astype(bool))
    )
    accepted_group = group[group["accepted"]].copy()
    if accepted_group.empty:
        summary.update(
            {
                "block7_candidate_fake_objects": int(len(group)),
                "block7_candidate_fake_rows": int(len(fake_frame)),
            }
        )
        return pd.DataFrame(), summary

    shape_quality = (
        (accepted_group["shape_corr"] - cfg.fake_shape_corr_min)
        / max(1.0 - cfg.fake_shape_corr_min, 1e-6)
    ).clip(0.0, 1.0)
    var_quality = np.exp(-accepted_group["fake_var_mean"] / var_cut)
    latent_quality = np.exp(
        -accepted_group["latent_distance"]
        / max(cfg.fake_latent_distance_max, 1e-6)
    )
    class_quality = np.exp(
        -accepted_group["class_center_distance"]
        / max(cfg.fake_class_center_distance_max, 1e-6)
    )
    entropy_quality = (
        accepted_group["source_entropy"].fillna(math.log(2.0) * 0.5)
        / math.log(2.0)
    ).clip(0.20, 1.0)
    reliability = (
        shape_quality
        * var_quality
        * latent_quality
        * class_quality
        * entropy_quality
    )
    accepted_group["fake_reliability"] = np.clip(
        reliability,
        cfg.fake_reliability_floor,
        cfg.fake_reliability_cap,
    )
    reliability_map = accepted_group.set_index("object_id")["fake_reliability"].to_dict()
    accepted = fake_frame[fake_frame["object_id"].isin(reliability_map)].copy()
    accepted["fake_reliability"] = accepted["object_id"].map(reliability_map).astype(float)
    summary.update(
        {
            "block7_candidate_fake_objects": int(len(group)),
            "block7_candidate_fake_rows": int(len(fake_frame)),
            "block7_accepted_fake_objects": int(len(accepted_group)),
            "block7_accepted_fake_rows": int(len(accepted)),
            "block7_fake_reliability_mean": float(accepted_group["fake_reliability"].mean()),
            "block7_fake_var_mean": float(accepted_group["fake_var_mean"].mean()),
            "block7_fake_shape_corr_mean": float(accepted_group["shape_corr"].mean()),
        }
    )
    return accepted.reset_index(drop=True), summary


@torch.no_grad()
def filter_fake_by_classifier_usefulness(
    fake_frame,
    classifier_model,
    train_frame,
    train_log,
    global_stats,
    device,
    threshold,
    temperature,
    round_name,
):
    """Keep useful minority fake trajectories, including hard/boundary cases.

    v8-S5: ``temperature`` may be a float or a Platt dict. v8-S1: MC dropout
    under deterministic_mc(f"fakeuse:{round_name}"). v8-S12: the per-object
    usefulness CSV is written only with cfg.save_debug_csv.
    """
    summary = {
        "block7_usefulness_kept_objects": 0,
        "block7_usefulness_rejected_objects": 0,
        "block7_classifier_usefulness_mean": np.nan,
        "block7_classifier_label_consistency_mean": np.nan,
    }
    if fake_frame is None or fake_frame.empty or classifier_model is None:
        return pd.DataFrame(), summary

    empty_real = train_frame.iloc[0:0].copy()
    fake_dataset = ReliabilitySequenceDataset(
        empty_real,
        train_log,
        [],
        global_stats,
        pseudo_frame=None,
        object_confidence=None,
        fake_frame=fake_frame,
    )
    if len(fake_dataset) == 0:
        return pd.DataFrame(), summary
    fake_loader = make_classifier_loader(fake_dataset, shuffle=False)
    ids, labels, probs, var, entropy = classifier_probabilities(
        classifier_model,
        fake_loader,
        device,
        mc_runs=cfg.fake_usefulness_mc_runs,
        temperature=temperature,
        mc_tag=f"fakeuse:{round_name}",  # v8-S1
    )
    labels = np.asarray(labels, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    entropy = np.asarray(entropy, dtype=np.float64)
    minority_label = int(cfg.block7_minority_label) if int(cfg.block7_minority_label) >= 0 else 1
    label_consistency = np.where(labels == minority_label, probs, 1.0 - probs)
    boundary_score = 1.0 - np.clip(
        np.abs(probs - threshold) / max(cfg.fake_boundary_margin, 1e-6),
        0.0,
        1.0,
    )
    entropy_score = np.clip(entropy / math.log(2.0), 0.0, 1.0)
    hard_minority = ((labels == minority_label) & (probs < threshold)).astype(float)
    usefulness = (
        0.30 * boundary_score
        + 0.25 * entropy_score
        + 0.30 * hard_minority
        + 0.15 * label_consistency
    )
    report = pd.DataFrame(
        {
            "object_id": [str(x) for x in ids],
            "target": labels,
            "classifier_fake_probability": probs,
            "classifier_fake_variance": var,
            "classifier_fake_entropy": entropy,
            "classifier_label_consistency": label_consistency,
            "classifier_boundary_score": boundary_score,
            "classifier_entropy_score": entropy_score,
            "classifier_hard_minority": hard_minority,
            "classifier_usefulness": usefulness,
        }
    )
    standard_keep = (
        (report["classifier_usefulness"] >= cfg.fake_usefulness_min_score)
        & (report["classifier_label_consistency"] >= cfg.fake_min_label_consistency)
    )
    boundary_keep = (
        (report["target"] == minority_label)
        & (report["classifier_boundary_score"] >= cfg.fake_boundary_keep_min_score)
    )
    entropy_keep = (
        (report["target"] == minority_label)
        & (report["classifier_entropy_score"] >= cfg.fake_entropy_keep_min_score)
        & (report["classifier_label_consistency"] >= cfg.fake_min_label_consistency)
    )
    hard_keep = (
        cfg.fake_hard_minority_keep
        & (report["target"] == minority_label)
        & (report["classifier_fake_probability"] < threshold)
    )
    report["keep_fake"] = standard_keep | boundary_keep | entropy_keep | hard_keep
    suffix = str(round_name).replace(" ", "_").replace("/", "_")
    if cfg.save_debug_csv:  # v8-S12
        report.to_csv(out_path(f"{suffix}_fake_usefulness_report.csv"), index=False)
    keep_ids = set(report.loc[report["keep_fake"], "object_id"])
    kept = fake_frame[fake_frame["object_id"].astype(str).isin(keep_ids)].copy()
    if not kept.empty:
        useful_map = report.set_index("object_id")["classifier_usefulness"].to_dict()
        consistency_map = report.set_index("object_id")[
            "classifier_label_consistency"
        ].to_dict()
        prob_map = report.set_index("object_id")[
            "classifier_fake_probability"
        ].to_dict()
        boundary_map = report.set_index("object_id")["classifier_boundary_score"].to_dict()
        hard_map = report.set_index("object_id")["classifier_hard_minority"].to_dict()
        kept["classifier_usefulness"] = kept["object_id"].map(useful_map).astype(float)
        kept["classifier_label_consistency"] = (
            kept["object_id"].map(consistency_map).astype(float)
        )
        kept["classifier_fake_probability"] = (
            kept["object_id"].map(prob_map).astype(float)
        )
        kept["classifier_boundary_score"] = kept["object_id"].map(boundary_map).astype(float)
        kept["classifier_hard_minority"] = kept["object_id"].map(hard_map).astype(float)
        usefulness_weight = (
            0.45
            + 0.35 * kept["classifier_usefulness"]
            + 0.20 * kept["classifier_boundary_score"]
        ).clip(0.45, 1.0)
        kept["fake_reliability"] = (
            kept["fake_reliability"] * usefulness_weight
        ).clip(cfg.fake_reliability_floor, cfg.fake_reliability_cap)

    summary.update(
        {
            "block7_usefulness_kept_objects": int(report["keep_fake"].sum()),
            "block7_usefulness_rejected_objects": int((~report["keep_fake"]).sum()),
            "block7_classifier_usefulness_mean": float(
                report["classifier_usefulness"].mean()
            ),
            "block7_classifier_label_consistency_mean": float(
                report["classifier_label_consistency"].mean()
            ),
        }
    )
    return kept.reset_index(drop=True), summary


def generate_filtered_fake_trajectory_map(
    rec,
    dec,
    train_frame,
    train_log,
    hard_df,
    device,
    round_name,
    train_object_ids=None,
    classifier_model=None,
    global_stats=None,
    threshold=0.5,
    temperature=1.0,
    minority_label=None,
    generator_feedback=None,
    deadline_epoch=None,
):
    """Generate -> quality filter -> classifier-usefulness filter (Block 7).

    v8-S7.5: summary adds per-stage counts (block7_quality_accepted_fake_objects,
    block7_usefulness_kept_objects, block7_final_accepted_fake_objects) and
    r_fake quantiles (block7_fake_reliability_q05..q95).
    v8-S12: candidate/accepted/summary CSVs only with cfg.save_debug_csv.
    v8-S13: if ``deadline_epoch`` has passed before starting, nothing is
    generated and summary["stopped_by_deadline"] = True.
    """
    summary = _empty_block7_fake_summary()
    summary["stopped_by_deadline"] = False
    if _deadline_passed(deadline_epoch):  # v8-S13
        summary["stopped_by_deadline"] = True
        return {"train": pd.DataFrame()}, summary
    if hard_df is None or hard_df.empty:
        return {"train": pd.DataFrame()}, summary
    if minority_label is None or int(minority_label) < 0:
        minority_label = infer_block7_minority_label(train_log, train_object_ids)
    minority_label = int(minority_label)
    summary["block7_hard_objects"] = int(len(hard_df))
    summary["block7_minority_label"] = minority_label
    suffix = str(round_name).replace(" ", "_").replace("/", "_")
    candidates = generate_fake_trajectories(
        rec,
        dec,
        train_frame,
        train_log,
        hard_df,
        device,
        round_name,
        train_object_ids=train_object_ids,
        minority_label=minority_label,
        generator_feedback=generator_feedback,
    )
    if not candidates.empty and cfg.save_debug_csv:  # v8-S12
        candidates.to_csv(out_path(f"{suffix}_candidate_fake_trajectories.csv"), index=False)
    accepted, quality_summary = filter_fake_trajectories(candidates)
    summary.update(quality_summary)
    summary["block7_quality_accepted_fake_objects"] = int(  # v8-S7.5
        accepted["object_id"].nunique() if not accepted.empty else 0
    )
    accepted, usefulness_summary = filter_fake_by_classifier_usefulness(
        accepted,
        classifier_model,
        train_frame,
        train_log,
        global_stats,
        device,
        threshold,
        temperature,
        round_name,
    )
    summary.update(usefulness_summary)
    summary["block7_hard_objects"] = int(len(hard_df))
    summary["block7_source_objects"] = int(len(hard_df))
    summary.update(summarize_fake_reliability(accepted, prefix="block7_fake_reliability"))  # v8-S7.5
    summary["block7_final_accepted_fake_objects"] = int(
        accepted["object_id"].nunique() if not accepted.empty else 0
    )
    if cfg.save_debug_csv:  # v8-S12
        if not accepted.empty:
            accepted.to_csv(out_path(f"{suffix}_accepted_fake_trajectories.csv"), index=False)
        pd.DataFrame([summary]).to_csv(out_path(f"{suffix}_fake_trajectory_summary.csv"), index=False)
    print(
        f"{round_name} Block7 fake trajectories | sources: {summary['block7_source_objects']}",
        f"candidates: {summary['block7_candidate_fake_objects']}",
        f"accepted: {summary['block7_accepted_fake_objects']}",
    )
    return {"train": accepted}, summary


def summarize_fake_reliability(fake_frame, prefix="block7_fake_reliability"):
    """v8-S7.5: object-level r_fake quantiles (q05/q25/q50/q75/q95) and count."""
    keys = ["q05", "q25", "q50", "q75", "q95"]
    out = {f"{prefix}_{k}": np.nan for k in keys}
    out[f"{prefix}_objects"] = 0
    if fake_frame is None or fake_frame.empty or "fake_reliability" not in fake_frame.columns:
        return out
    per_object = fake_frame.groupby("object_id", sort=False)["fake_reliability"].mean().to_numpy(np.float64)
    for key, q in zip(keys, [0.05, 0.25, 0.50, 0.75, 0.95]):
        out[f"{prefix}_{key}"] = float(np.quantile(per_object, q))
    out[f"{prefix}_objects"] = int(len(per_object))
    return out


def fake_bank_max_objects(n_train_positives):
    """v8-S7.4: bank cap = min(cfg.fake_bank_max_objects,
    ceil(cfg.fake_max_bank_ratio * n_train_positives)); ratio <= 0 -> fix9 cap."""
    cap = int(cfg.fake_bank_max_objects)
    if cfg.fake_max_bank_ratio and cfg.fake_max_bank_ratio > 0 and n_train_positives is not None:
        cap = min(cap, max(1, int(math.ceil(float(cfg.fake_max_bank_ratio) * int(n_train_positives)))))
    return cap


def cap_fake_bank(fake_bank, max_objects):
    """v8-S7.4: keep the max_objects fakes with highest mean fake_reliability
    (ties: lower fake_var_mean, then object_id) -- fix9's ranking rule."""
    if fake_bank is None or fake_bank.empty or fake_bank["object_id"].nunique() <= int(max_objects):
        return fake_bank
    agg = {"fake_reliability": ("fake_reliability", "mean")}
    if "fake_var_mean" in fake_bank.columns:
        agg["fake_var_mean"] = ("fake_var_mean", "first")
    rank = fake_bank.groupby("object_id", sort=False).agg(**agg).reset_index()
    sort_cols = ["fake_reliability"] + (["fake_var_mean"] if "fake_var_mean" in rank.columns else []) + ["object_id"]
    ascending = [False] + ([True] if "fake_var_mean" in rank.columns else []) + [True]
    keep = set(rank.sort_values(sort_cols, ascending=ascending).head(int(max_objects))["object_id"])
    return fake_bank[fake_bank["object_id"].isin(keep)].reset_index(drop=True)


def update_fake_bank(fake_bank, new_fakes, n_train_positives=None, new_round=False):
    """v8-S7.4: fake-bank update used by the driver after each Block 7 inner iteration.

    v8 (cfg.block7_persistent_fake_bank False): when ``new_round`` is True the
    previous bank is discarded first, so the bank of round t = union of the fakes
    accepted in round t's inner iterations. fix9: the bank persists across rounds.
    Cap: fake_bank_max_objects(n_train_positives), keeping the highest r_fake.
    Returns (bank, summary dict with bank size and r_fake quantiles).
    """
    if fake_bank is None or (new_round and not cfg.block7_persistent_fake_bank):
        fake_bank = pd.DataFrame()
    if new_fakes is not None and not new_fakes.empty:
        fake_bank = pd.concat([fake_bank, new_fakes], ignore_index=True)
        # The same fake id cannot be accepted twice within a round; keep the last rows.
        if "object_id" in fake_bank.columns and "mjd" in fake_bank.columns:
            fake_bank = fake_bank.drop_duplicates(["object_id", "mjd", "passband"], keep="last")
    cap = fake_bank_max_objects(n_train_positives)
    fake_bank = cap_fake_bank(fake_bank, cap)
    summary = {
        "block7_fake_bank_objects": int(fake_bank["object_id"].nunique()) if not fake_bank.empty else 0,
        "block7_fake_bank_rows": int(len(fake_bank)),
        "block7_fake_bank_cap": int(cap),
    }
    summary.update(summarize_fake_reliability(fake_bank, prefix="block7_fake_bank_reliability"))
    return fake_bank.reset_index(drop=True), summary


def update_block7_generator_feedback(
    feedback, hard_df, accepted_fake, round_token=None
):
    """Update Block 7 generator feedback and guarded Block 8 evidence.

    Fix9 separates two meanings that Fix9 mixed together:
    1) ``score`` still adapts the next fake-trajectory generation attempt;
    2) imputer feedback is current-round evidence only. A rejected/no-accepted
       fake trajectory is not evidence that the source light curve is bad for
       imputation, so its imputer signal is neutral with zero strength.
    """
    feedback = {str(key): dict(value) for key, value in dict(feedback or {}).items()}
    neutral = float(cfg.block8_feedback_neutral)

    round_token = str(round_token or "unknown_round")
    # Never reuse accepted-fake evidence from an earlier outer EM round. Inner
    # iterations from the same round may accumulate accepted evidence.
    for value in feedback.values():
        if str(value.get("imputer_evidence_round", "")) != round_token:
            value["imputer_score"] = neutral
            value["imputer_evidence_strength"] = 0.0
            value["imputer_feedback_reason"] = "stale_evidence_neutralized"
            value["accepted_fake_objects"] = 0
            value["imputer_evidence_round"] = round_token

    hard_ids = set()
    if hard_df is not None and not hard_df.empty and "object_id" in hard_df.columns:
        hard_ids = set(hard_df["object_id"].astype(str))

    accepted_sources = set()
    if accepted_fake is not None and not accepted_fake.empty:
        work = accepted_fake.copy()
        work["source_object_id"] = work["source_object_id"].astype(str)
        accepted_sources = set(work["source_object_id"])
        group = (
            work.groupby("source_object_id", sort=False)
            .agg(
                classifier_usefulness=("classifier_usefulness", "mean"),
                classifier_label_consistency=("classifier_label_consistency", "mean"),
                fake_reliability=("fake_reliability", "mean"),
                accepted_fake_objects=("object_id", "nunique"),
            )
            .reset_index()
        )
        for row in group.itertuples(index=False):
            reliability_score = float(row.fake_reliability) / max(
                cfg.fake_reliability_cap, 1e-6
            )
            current_score = float(
                np.clip(
                    0.50 * row.classifier_usefulness
                    + 0.30 * row.classifier_label_consistency
                    + 0.20 * reliability_score,
                    0.0,
                    1.0,
                )
            )
            old_generator_score = float(
                feedback.get(row.source_object_id, {}).get("score", neutral)
            )
            generator_score = float(
                np.clip(0.60 * old_generator_score + 0.40 * current_score, 0.0, 1.0)
            )
            # Strength expresses how much actual accepted evidence exists. The
            # score may be below neutral, but its effect is bounded later in Block 8.
            evidence_strength = float(
                np.clip(
                    0.50 * row.classifier_usefulness
                    + 0.35 * row.classifier_label_consistency
                    + 0.15 * reliability_score,
                    0.0,
                    1.0,
                )
            )
            previous = feedback.get(row.source_object_id, {})
            previous_strength = float(
                previous.get("imputer_evidence_strength", 0.0)
            ) if str(previous.get("imputer_evidence_round", "")) == round_token else 0.0
            if previous_strength > evidence_strength:
                selected_imputer_score = float(
                    previous.get("imputer_score", neutral)
                )
                selected_evidence_strength = previous_strength
                selected_reason = "accepted_fake_earlier_inner_iteration"
                accepted_fake_objects = int(
                    previous.get("accepted_fake_objects", 0)
                )
            else:
                selected_imputer_score = current_score
                selected_evidence_strength = evidence_strength
                selected_reason = "accepted_fake_current_inner_iteration"
                accepted_fake_objects = int(row.accepted_fake_objects)
            feedback[row.source_object_id] = {
                "score": generator_score,
                "imputer_score": selected_imputer_score,
                "imputer_evidence_strength": selected_evidence_strength,
                "imputer_feedback_reason": selected_reason,
                "accepted_fake_objects": accepted_fake_objects,
                "imputer_evidence_round": round_token,
                "last_usefulness": float(row.classifier_usefulness),
                "last_label_consistency": float(row.classifier_label_consistency),
                "last_reliability": float(row.fake_reliability),
            }

    for object_id in sorted(hard_ids - accepted_sources):
        previous = feedback.get(object_id, {})
        old_generator_score = float(previous.get("score", neutral))
        previous_is_current_evidence = bool(
            str(previous.get("imputer_evidence_round", "")) == round_token
            and float(previous.get("imputer_evidence_strength", 0.0)) > 0.0
        )
        feedback[object_id] = {
            # Keep negative feedback for improving the next generator attempt.
            "score": float(np.clip(0.70 * old_generator_score + 0.30 * 0.20, 0.0, 1.0)),
            # Preserve an accepted fake from an earlier inner iteration in this
            # outer round; otherwise rejection is neutral for the imputer.
            "imputer_score": float(previous.get("imputer_score", neutral))
            if previous_is_current_evidence else neutral,
            "imputer_evidence_strength": float(
                previous.get("imputer_evidence_strength", 0.0)
            ) if previous_is_current_evidence else 0.0,
            "imputer_feedback_reason": (
                "accepted_fake_earlier_inner_iteration"
                if previous_is_current_evidence
                else "no_accepted_fake_neutral_for_imputer"
            ),
            "accepted_fake_objects": int(
                previous.get("accepted_fake_objects", 0)
            ) if previous_is_current_evidence else 0,
            "imputer_evidence_round": round_token,
            "last_usefulness": float(previous.get("last_usefulness", 0.0))
            if previous_is_current_evidence else 0.0,
            "last_label_consistency": float(
                previous.get("last_label_consistency", 0.0)
            ) if previous_is_current_evidence else 0.0,
            "last_reliability": float(previous.get("last_reliability", 0.0))
            if previous_is_current_evidence else 0.0,
        }
    return feedback


def summarize_block7_generator_feedback(feedback):
    if not feedback:
        return {
            "block7_generator_feedback_objects": 0,
            "block7_generator_feedback_score_mean": np.nan,
        }
    scores = [float(value.get("score", np.nan)) for value in feedback.values()]
    scores = [score for score in scores if np.isfinite(score)]
    return {
        "block7_generator_feedback_objects": int(len(feedback)),
        "block7_generator_feedback_score_mean": float(np.mean(scores)) if scores else np.nan,
    }
