"""Block 8: guarded imputer update. Candidates C0 (no update), C1 (real masked fine-tune)
and C2 (C1 + reliability-weighted pseudo auxiliary loss), accepted only when the
validation selection masks improve."""

import math
import random
from copy import deepcopy

import numpy as np
import pandas as pd
from tqdm.auto import tqdm
import torch
import torch.nn as nn
import torch.optim as optim

from rapo_its.config import BAND2IDX, BANDS, cfg, DIM
from rapo_its.utils import _deadline_passed, stable_seed
from rapo_its.imputation.masks import block8_validation_mask_seeds, make_fixed_interpolation_mask
from rapo_its.imputation.evaluation import evaluate_masked_interpolation, evaluate_masked_interpolation_multi


# Fix9 Block 8: controlled generalized-EM imputer candidates.
def block8_relative_object_reliability(feedback, round_token):
    """Rank current-round accepted evidence instead of using an absolute 0.5.

    Classifier confidence is deliberately excluded: class certainty is not the
    same quantity as flux-imputation reliability. Only accepted Block 7 evidence
    can select an object for the C2 auxiliary pseudo-point loss.
    """
    rows = []
    round_token = str(round_token)
    for object_id, value in dict(feedback or {}).items():
        evidence_round = str(value.get("imputer_evidence_round", ""))
        evidence_strength = float(value.get("imputer_evidence_strength", 0.0))
        accepted_count = int(value.get("accepted_fake_objects", 0))
        if (
            evidence_round != round_token
            or evidence_strength < cfg.block8_min_imputer_evidence
            or accepted_count <= 0
        ):
            continue
        score = float(value.get("imputer_score", np.nan))
        usefulness = float(value.get("last_usefulness", np.nan))
        consistency = float(value.get("last_label_consistency", np.nan))
        reliability = float(value.get("last_reliability", np.nan))
        if not np.isfinite(score):
            continue
        quality = float(np.clip(0.65 * score + 0.35 * evidence_strength, 0.0, 1.0))
        rows.append(
            {
                "object_id": str(object_id),
                "block8_absolute_score": score,
                "block8_evidence_strength": evidence_strength,
                "block8_relative_quality": quality,
                "block7_usefulness": usefulness,
                "block7_label_consistency": consistency,
                "block7_fake_reliability": reliability,
                "block7_accepted_fake_objects": accepted_count,
                "block8_feedback_reason": value.get("imputer_feedback_reason", ""),
            }
        )
    columns = [
        "object_id", "block8_absolute_score", "block8_evidence_strength",
        "block8_relative_quality", "block8_relative_rank",
        "block8_selected_for_auxiliary", "block8_aux_object_reliability",
        "block7_usefulness", "block7_label_consistency",
        "block7_fake_reliability", "block7_accepted_fake_objects",
        "block8_feedback_reason",
    ]
    if not rows:
        return {}, pd.DataFrame(columns=columns)
    audit = pd.DataFrame(rows).sort_values(
        ["block8_relative_quality", "object_id"], ascending=[False, True]
    ).reset_index(drop=True)
    audit["block8_relative_rank"] = audit["block8_relative_quality"].rank(
        method="first", pct=True
    )
    n_keep = max(
        int(cfg.block8_fix9_aux_min_objects),
        int(math.ceil(len(audit) * cfg.block8_fix9_aux_top_object_fraction)),
    )
    n_keep = min(n_keep, len(audit))
    audit["block8_selected_for_auxiliary"] = False
    audit.loc[: n_keep - 1, "block8_selected_for_auxiliary"] = True
    selected = audit.loc[audit["block8_selected_for_auxiliary"]].copy()
    q_min = float(selected["block8_relative_quality"].min())
    q_max = float(selected["block8_relative_quality"].max())
    if q_max - q_min <= 1e-12:
        selected["block8_aux_object_reliability"] = 1.0
    else:
        selected["block8_aux_object_reliability"] = (
            0.5
            + 0.5
            * (selected["block8_relative_quality"] - q_min)
            / (q_max - q_min)
        )
    audit["block8_aux_object_reliability"] = 0.0
    audit.loc[
        selected.index, "block8_aux_object_reliability"
    ] = selected["block8_aux_object_reliability"]
    reliability_map = {
        str(row.object_id): float(row.block8_aux_object_reliability)
        for row in audit.loc[audit["block8_selected_for_auxiliary"]].itertuples(
            index=False
        )
    }
    return reliability_map, audit[columns]


def build_block8_pseudo_target_store(train_pseudo, train_frame, object_reliability):
    """Build point-level weak targets for selected objects only."""
    columns = [
        "object_id", "mjd", "passband", "time_norm", "flux_norm",
        "pred_var", "gap_total_days", "object_reliability",
        "point_reliability",
    ]
    if train_pseudo is None or train_pseudo.empty or not object_reliability:
        return {}, pd.DataFrame(columns=columns)
    work = train_pseudo.copy()
    work["object_id"] = work["object_id"].astype(str)
    work = work[work["object_id"].isin(set(object_reliability))].copy()
    if work.empty:
        return {}, pd.DataFrame(columns=columns)
    frame = train_frame.copy()
    frame["object_id"] = frame["object_id"].astype(str)
    norms = (
        frame[frame["object_id"].isin(set(object_reliability))]
        .groupby("object_id")["mjd"]
        .agg(["min", "max"])
    )
    work["t0"] = work["object_id"].map(norms["min"])
    work["span"] = (
        work["object_id"].map(norms["max"])
        - work["object_id"].map(norms["min"])
    ).clip(lower=1.0)
    work = work.dropna(subset=["t0", "span", "mjd", "flux_norm", "pred_var"])
    work = (
        work.sort_values(["object_id", "pred_var", "mjd"])
        .groupby("object_id", sort=False)
        .head(int(cfg.block8_fix9_aux_max_points_per_object))
        .copy()
    )
    if work.empty:
        return {}, pd.DataFrame(columns=columns)
    variance_scale = max(float(work["pred_var"].median()), 1e-6)
    work["time_norm"] = ((work["mjd"] - work["t0"]) / work["span"]).clip(0.0, 1.0)
    work["gap_total_days"] = (
        pd.to_numeric(work.get("gap_l", 0.0), errors="coerce").fillna(0.0)
        + pd.to_numeric(work.get("gap_r", 0.0), errors="coerce").fillna(0.0)
    )
    work["object_reliability"] = work["object_id"].map(object_reliability).astype(float)
    uncertainty_weight = np.exp(-work["pred_var"].astype(float) / variance_scale)
    gap_weight = np.exp(
        -work["gap_total_days"].astype(float) / max(2.0 * cfg.max_gap_days, 1e-6)
    )
    work["point_reliability"] = (
        work["object_reliability"] * uncertainty_weight * gap_weight
    ).clip(0.01, 1.0)
    work = work[columns].reset_index(drop=True)
    store = {}
    for object_id, group in work.groupby("object_id", sort=False):
        store[str(object_id)] = {
            "time_norm": group["time_norm"].to_numpy(np.float32),
            "band_index": group["passband"].map(BAND2IDX).to_numpy(np.int64),
            "target": group["flux_norm"].to_numpy(np.float32),
            "weight": group["point_reliability"].to_numpy(np.float32),
        }
    return store, work


def _set_fix9_candidate_seed(seed):
    random.seed(int(seed))
    np.random.seed(int(seed) % (2**32))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _block8_proximal_penalty(parameters, references):
    numerator = torch.zeros((), device=parameters[0].device)
    denominator = torch.zeros((), device=parameters[0].device)
    for parameter, reference in zip(parameters, references):
        numerator = numerator + (parameter - reference).square().sum()
        denominator = denominator + reference.square().sum()
    return numerator / denominator.clamp_min(1e-8)


def _block8_pseudo_auxiliary_loss(dec, latent_mean, object_ids, pseudo_store, device):
    weighted_errors = []
    weights = []
    n_points = 0
    for batch_index, object_id in enumerate(object_ids):
        target = pseudo_store.get(str(object_id)) if pseudo_store else None
        if target is None or len(target["target"]) == 0:
            continue
        query_times = torch.tensor(
            target["time_norm"], dtype=torch.float32, device=device
        )[None, :]
        prediction = dec(latent_mean[batch_index : batch_index + 1], query_times)[0]
        band_index = torch.tensor(
            target["band_index"], dtype=torch.long, device=device
        )
        point_index = torch.arange(len(band_index), device=device)
        point_prediction = prediction[point_index, band_index]
        point_target = torch.tensor(
            target["target"], dtype=torch.float32, device=device
        )
        point_weight = torch.tensor(
            target["weight"], dtype=torch.float32, device=device
        )
        weighted_errors.append((point_prediction - point_target).square() * point_weight)
        weights.append(point_weight)
        n_points += int(len(band_index))
    if not weighted_errors:
        return torch.zeros((), device=device), 0
    return torch.cat(weighted_errors).sum() / torch.cat(weights).sum().clamp_min(1e-6), n_points


def train_fix9_imputer_candidate(
    rec,
    dec,
    train_loader,
    val_loader,
    device,
    candidate_name,
    pseudo_store=None,
    training_seed=0,
    em_round=None,
    deadline_epoch=None,
):
    """Train C1/C2 from the same accepted model using aligned masked MSE.

    v8-S2: training masks. fix9 used base seed cfg.block8_fix9_train_mask_seed
    for EVERY round (iteration i -> base + 100003*(i-1)), so every round saw the
    same masks (only the data order changed via training_seed). v8
    (cfg.block8_train_mask_per_round and em_round given): base =
    stable_seed(cfg.block8_fix9_train_mask_seed, em_round).
    Inner best-iteration uses block8_validation_mask_seeds()[0]; the returned
    metrics are the multi-mask mean over block8_validation_mask_seeds()
    (selection masks in v8; fix9 included the reporting mask 20260621).
    v8-S13: ``deadline_epoch`` stops after the current iteration.
    """
    validation_seeds = block8_validation_mask_seeds()
    if cfg.block8_train_mask_per_round and em_round is not None:
        train_mask_base = stable_seed(cfg.block8_fix9_train_mask_seed, f"round:{int(em_round)}")
    else:
        train_mask_base = int(cfg.block8_fix9_train_mask_seed)
    stopped_by_deadline = False
    _set_fix9_candidate_seed(training_seed)
    candidate_rec = deepcopy(rec).to(device)
    candidate_dec = deepcopy(dec).to(device)
    parameters = list(candidate_rec.parameters()) + list(candidate_dec.parameters())
    references = [parameter.detach().clone() for parameter in parameters]
    optimizer = optim.Adam(parameters, lr=cfg.block8_fix9_candidate_lr)
    best_mse = float("inf")
    best_iteration = 0
    best_rec_state = deepcopy(candidate_rec.state_dict())
    best_dec_state = deepcopy(candidate_dec.state_dict())
    history = []
    use_auxiliary = bool(pseudo_store)

    for iteration in range(1, int(cfg.block8_fix9_candidate_iters) + 1):
        candidate_rec.train()
        candidate_dec.train()
        totals = {"loss": 0.0, "real": 0.0, "aux": 0.0, "prox": 0.0}
        n_batches = 0
        n_aux_points = 0
        train_seed = int(train_mask_base + 100003 * (iteration - 1))  # v8-S2
        for batch, object_ids in tqdm(
            train_loader,
            desc=f"Fix9 {candidate_name} {iteration}/{cfg.block8_fix9_candidate_iters}",
            leave=False,
        ):
            batch = batch.to(device)
            truth = batch[:, :, :DIM]
            observed_mask = batch[:, :, DIM:2 * DIM]
            times = batch[:, :, -1]
            holdout = make_fixed_interpolation_mask(
                batch, object_ids, seed_base=train_seed
            )
            if float(holdout.sum().detach().cpu()) <= 0:
                continue
            context_mask = observed_mask * (1.0 - holdout)
            context_data = truth * context_mask
            encoded = candidate_rec(
                torch.cat((context_data, context_mask), dim=2), times
            )
            latent_mean = encoded[:, :, :cfg.latent_dim]
            prediction = candidate_dec(latent_mean, times)
            real_loss = (
                (prediction - truth).square() * holdout
            ).sum() / holdout.sum().clamp_min(1.0)
            auxiliary_loss, aux_points = _block8_pseudo_auxiliary_loss(
                candidate_dec, latent_mean, object_ids, pseudo_store, device
            )
            proximal_loss = _block8_proximal_penalty(parameters, references)
            loss = (
                real_loss
                + float(cfg.block8_fix9_aux_weight) * auxiliary_loss
                + float(cfg.block8_fix9_proximal_weight) * proximal_loss
            )
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(parameters, cfg.grad_clip)
            optimizer.step()
            totals["loss"] += float(loss.detach().cpu())
            totals["real"] += float(real_loss.detach().cpu())
            totals["aux"] += float(auxiliary_loss.detach().cpu())
            totals["prox"] += float(proximal_loss.detach().cpu())
            n_batches += 1
            n_aux_points += int(aux_points)

        primary_seed = int(validation_seeds[0])  # v8-S2
        val_metrics = evaluate_masked_interpolation(
            candidate_rec, candidate_dec, val_loader, device, seed_base=primary_seed
        )
        row = {
            "candidate": candidate_name,
            "iteration": iteration,
            "train_total_loss": totals["loss"] / max(n_batches, 1),
            "train_real_masked_mse": totals["real"] / max(n_batches, 1),
            "train_auxiliary_mse": totals["aux"] / max(n_batches, 1),
            "train_proximal_penalty": totals["prox"] / max(n_batches, 1),
            "train_auxiliary_points": int(n_aux_points),
            "uses_auxiliary_feedback": bool(use_auxiliary),
            **{f"val_{key}": value for key, value in val_metrics.items()},
            "train_mask_seed": int(train_seed),
            "stopped_by_deadline": False,
        }
        history.append(row)
        print(row)
        if val_metrics["masked_mse"] < best_mse - cfg.min_delta:
            best_mse = float(val_metrics["masked_mse"])
            best_iteration = int(iteration)
            best_rec_state = deepcopy(candidate_rec.state_dict())
            best_dec_state = deepcopy(candidate_dec.state_dict())
        if _deadline_passed(deadline_epoch):  # v8-S13
            stopped_by_deadline = True
            row["stopped_by_deadline"] = True
            break

    candidate_rec.load_state_dict(best_rec_state)
    candidate_dec.load_state_dict(best_dec_state)
    multi_metrics = evaluate_masked_interpolation_multi(
        candidate_rec,
        candidate_dec,
        val_loader,
        device,
        seed_bases=validation_seeds,  # v8-S2
    )
    result = {
        "name": candidate_name,
        "available": True,
        "stopped_by_deadline": bool(stopped_by_deadline),
        "best_iteration": int(best_iteration),
        "metrics": multi_metrics,
        "rec_state_dict": deepcopy(best_rec_state),
        "dec_state_dict": deepcopy(best_dec_state),
        "history": pd.DataFrame(history),
    }
    del candidate_rec, candidate_dec
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def select_fix9_block8_candidate(baseline_metrics, candidates):
    """Pure deterministic C0/C1/C2 selection used by runtime and tests."""
    evaluated = []
    for candidate in candidates:
        if not candidate.get("available", False):
            continue
        metrics = candidate["metrics"]
        mse_improved = bool(
            metrics["masked_mse"]
            < baseline_metrics["masked_mse"]
            - cfg.block8_imputer_min_mse_improvement
        )
        mae_guard = bool(
            metrics["masked_mae"]
            <= baseline_metrics["masked_mae"]
            + cfg.block8_imputer_max_mae_degradation
        )
        band_degradations = []
        for band in BANDS:
            key = f"band_{band}_mse"
            baseline_band = float(baseline_metrics.get(key, np.nan))
            candidate_band = float(metrics.get(key, np.nan))
            if np.isfinite(baseline_band) and baseline_band > 0 and np.isfinite(candidate_band):
                band_degradations.append(candidate_band / baseline_band - 1.0)
        worst_band_degradation = max(band_degradations) if band_degradations else 0.0
        band_guard = bool(
            worst_band_degradation <= cfg.block8_fix9_max_band_mse_degradation
        )
        candidate["mse_improved"] = mse_improved
        candidate["mae_guard"] = mae_guard
        candidate["band_guard"] = band_guard
        candidate["worst_band_mse_degradation"] = float(worst_band_degradation)
        candidate["eligible"] = bool(mse_improved and mae_guard and band_guard)
        evaluated.append(candidate)
    eligible = [candidate for candidate in evaluated if candidate["eligible"]]
    if not eligible:
        return {
            "accepted": False,
            "selected_candidate": "C0_no_update",
            "selected_iteration": 0,
            "selected_metrics": dict(baseline_metrics),
            "selected": None,
            "evaluated": evaluated,
        }
    selected = min(eligible, key=lambda item: item["metrics"]["masked_mse"])
    return {
        "accepted": True,
        "selected_candidate": selected["name"],
        "selected_iteration": int(selected["best_iteration"]),
        "selected_metrics": dict(selected["metrics"]),
        "selected": selected,
        "evaluated": evaluated,
    }


def run_fix9_block8_candidates(
    rec,
    dec,
    train_loader,
    val_loader,
    device,
    pseudo_store,
    em_round,
    deadline_epoch=None,
):
    """Run fair C0/C1/C2 candidates and load only a validated improvement.

    C2 is trained only when ``pseudo_store`` is non-empty; with an empty/None
    store the decision is between C0 and C1 (C1-only arms of E1).
    v8-S2: baseline/acceptance on block8_validation_mask_seeds() (selection
    masks); per-round training masks (see train_fix9_imputer_candidate).
    v8-S13: ``deadline_epoch`` is forwarded; C2 is skipped when the deadline has
    passed after C1; decision["stopped_by_deadline"] records it.
    """
    baseline_metrics = evaluate_masked_interpolation_multi(
        rec,
        dec,
        val_loader,
        device,
        seed_bases=block8_validation_mask_seeds(),  # v8-S2
    )
    shared_seed = int(cfg.seed + 1009 * int(em_round))
    c1 = train_fix9_imputer_candidate(
        rec,
        dec,
        train_loader,
        val_loader,
        device,
        candidate_name="C1_real_masked",
        pseudo_store=None,
        training_seed=shared_seed,
        em_round=em_round,
        deadline_epoch=deadline_epoch,
    )
    candidates = [c1]
    stopped_by_deadline = bool(c1.get("stopped_by_deadline", False))
    c2_skipped_by_deadline = False
    if pseudo_store and _deadline_passed(deadline_epoch):
        c2_skipped_by_deadline = True
        stopped_by_deadline = True
    elif pseudo_store:
        c2 = train_fix9_imputer_candidate(
            rec,
            dec,
            train_loader,
            val_loader,
            device,
            candidate_name="C2_reliability_auxiliary",
            pseudo_store=pseudo_store,
            training_seed=shared_seed,
            em_round=em_round,
            deadline_epoch=deadline_epoch,
        )
        candidates.append(c2)
        stopped_by_deadline = stopped_by_deadline or bool(c2.get("stopped_by_deadline", False))
    decision = select_fix9_block8_candidate(baseline_metrics, candidates)
    decision["stopped_by_deadline"] = bool(stopped_by_deadline)  # v8-S13
    decision["c2_skipped_by_deadline"] = bool(c2_skipped_by_deadline)
    decision["c2_trained"] = any(c["name"].startswith("C2") for c in candidates)
    decision["validation_mask_seeds"] = tuple(block8_validation_mask_seeds())
    if decision["accepted"]:
        rec.load_state_dict(decision["selected"]["rec_state_dict"])
        dec.load_state_dict(decision["selected"]["dec_state_dict"])
    history_frames = []
    baseline_row = {
        "candidate": "C0_no_update",
        "iteration": 0,
        "uses_auxiliary_feedback": False,
        **{f"val_{key}": value for key, value in baseline_metrics.items()},
    }
    history_frames.append(pd.DataFrame([baseline_row]))
    history_frames.extend(candidate["history"] for candidate in candidates)
    history = pd.concat(history_frames, ignore_index=True, sort=False)
    return rec, dec, history, baseline_metrics, decision
