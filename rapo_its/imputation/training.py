"""Imputer training loop (pretraining / fine-tuning phases)."""

import math
import time
from copy import deepcopy

import numpy as np
import pandas as pd
from tqdm.auto import tqdm
import torch.nn as nn
import torch.optim as optim

from rapo_its.config import cfg, DIM
from rapo_its.utils import _deadline_passed
from rapo_its.imputation.losses import (
    compute_losses,
    iwae_object_loss,
    mean_squared_error,
    model_forward,
    object_confidence_weights,
)
from rapo_its.imputation.masks import pretrain_selection_mask_seeds
from rapo_its.imputation.evaluation import evaluate_selection_metrics


def train_imputer_phase(
    rec,
    dec,
    train_loader,
    val_loader,
    device,
    phase_name,
    max_iters,
    learning_rate,
    confidence_map=None,
    patience=None,
    snapshot_iters=(),
    selection_seed_bases=None,
    deadline_epoch=None,
):
    """Train/fine-tune mTAN imputer.

    Pretrain phase: confidence_map=None.
    EM M-step phase: confidence_map comes from classifier uncertainty, so the
    imputer is fine-tuned with object-level feedback from Model C.

    v8-S2: best iteration / early stopping / LR scheduler use the selection
    metric = mean latent-mean masked MSE over ``selection_seed_bases``
    (None -> pretrain_selection_mask_seeds(): cfg.selection_mask_seeds in v8,
    the reporting mask in legacy fix9) on the validation loader.
    v8-S10: ``snapshot_iters`` (e.g. (180,)) -> an extra 6th return item
    ``snapshots = {k: {"rec", "dec", "best_iteration", "best_val_mse", "reached"}}``
    with the BEST-SO-FAR state at the end of iteration k (= what this function
    would return with max_iters=k). If training ends before k (max_iters,
    early stop, deadline) the snapshot is the final best state, reached=False.
    Default (no snapshot_iters): return arity unchanged (5 items).
    v8-S13: ``deadline_epoch`` stops after the current iteration; history
    column ``stopped_by_deadline``.
    """
    selection_seed_bases = tuple(selection_seed_bases or pretrain_selection_mask_seeds())
    snapshot_iters = tuple(sorted({int(k) for k in (snapshot_iters or ())}))
    snapshots = {}
    stopped_by_deadline = False
    optimizer = optim.Adam(
        list(rec.parameters()) + list(dec.parameters()),
        lr=learning_rate,
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=cfg.scheduler_factor,
        patience=max(2, min(cfg.scheduler_patience, max_iters // 3)),
        min_lr=cfg.min_lr,
    )
    patience = patience or cfg.patience
    feedback_phase = bool(
        confidence_map is not None
        and getattr(cfg, "block8_imputer_acceptance_gate", False)
    )
    best_iteration = 0
    best_rec = deepcopy(rec.state_dict())
    best_dec = deepcopy(dec.state_dict())
    no_improve = 0
    history = []

    # Fix9: compare every Block 8 candidate against the pre-update imputer on
    # deterministic fixed masks and latent means. If no candidate improves MSE
    # while respecting the MAE guard, the original states are restored.
    if feedback_phase:
        baseline_val_metrics = evaluate_selection_metrics(  # v8-S2
            rec, dec, val_loader, device, seed_bases=selection_seed_bases
        )
        best_val_mse = float(baseline_val_metrics["masked_mse"])
        baseline_val_mae = float(baseline_val_metrics["masked_mae"])
        history.append(
            {
                "phase": phase_name,
                "iteration": 0,
                "train_loss": np.nan,
                "train_mse": np.nan,
                **{f"val_{key}": value for key, value in baseline_val_metrics.items()},
                "lr": learning_rate,
                "seconds": 0.0,
                "has_classifier_feedback": True,
                "block8_candidate_mse_improved": False,
                "block8_candidate_mae_guard_passed": True,
                "block8_candidate_accepted": False,
                "block8_update_status": "baseline_before_feedback",
            }
        )
    else:
        baseline_val_metrics = None
        baseline_val_mae = float("inf")
        best_val_mse = float("inf")

    for iteration in range(1, max_iters + 1):
        rec.train()
        dec.train()
        started = time.time()
        total_loss = 0.0
        total_mse = 0.0
        count = 0
        kl_coefficient = (
            0.0
            if iteration < 10 and phase_name.lower().startswith("pretrain")
            else 1.0 - 0.99 ** max(iteration - 10, 1)
        )
        progress = tqdm(
            train_loader,
            desc=f"{phase_name} {iteration}/{max_iters}",
            leave=False,
        )
        for batch, object_ids in progress:
            batch = batch.to(device)
            prediction, mean, logvar = model_forward(
                rec, dec, batch, cfg.k_iwae, device
            )
            logpx, analytic_kl = compute_losses(
                batch, mean, logvar, prediction, device
            )
            weights = object_confidence_weights(
                object_ids, confidence_map, device
            )
            loss = iwae_object_loss(
                logpx, analytic_kl, kl_coefficient, weights
            )
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(
                list(rec.parameters()) + list(dec.parameters()),
                cfg.grad_clip,
            )
            optimizer.step()

            batch_size = batch.shape[0]
            mse = mean_squared_error(
                batch[:, :, :DIM],
                prediction.mean(0),
                batch[:, :, DIM:2 * DIM],
            )
            total_loss += float(loss.detach().cpu()) * batch_size
            total_mse += float(mse.detach().cpu()) * batch_size
            count += batch_size
            progress.set_postfix(
                loss=total_loss / max(count, 1),
                mse=total_mse / max(count, 1),
            )

        val_metrics = evaluate_selection_metrics(  # v8-S2
            rec, dec, val_loader, device, seed_bases=selection_seed_bases
        )
        scheduler.step(val_metrics["masked_mse"])
        mse_min_delta = (
            cfg.block8_imputer_min_mse_improvement
            if feedback_phase
            else cfg.min_delta
        )
        candidate_mse_improved = bool(
            val_metrics["masked_mse"] < best_val_mse - mse_min_delta
        )
        candidate_mae_guard_passed = bool(
            not feedback_phase
            or val_metrics["masked_mae"]
            <= baseline_val_mae + cfg.block8_imputer_max_mae_degradation
        )
        candidate_accepted = bool(
            candidate_mse_improved and candidate_mae_guard_passed
        )
        row = {
            "phase": phase_name,
            "iteration": iteration,
            "train_loss": total_loss / max(count, 1),
            "train_mse": total_mse / max(count, 1),
            **{f"val_{key}": value for key, value in val_metrics.items()},
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": time.time() - started,
            "has_classifier_feedback": confidence_map is not None,
            "block8_candidate_mse_improved": candidate_mse_improved,
            "block8_candidate_mae_guard_passed": candidate_mae_guard_passed,
            "block8_candidate_accepted": candidate_accepted,
            "block8_update_status": (
                "accepted_candidate"
                if candidate_accepted
                else "rejected_candidate"
                if feedback_phase
                else "standard_training_iteration"
            ),
        }
        history.append(row)
        print(row)

        row["stopped_by_deadline"] = False  # v8-S13
        if candidate_accepted:
            best_val_mse = float(val_metrics["masked_mse"])
            best_iteration = iteration
            best_rec = deepcopy(rec.state_dict())
            best_dec = deepcopy(dec.state_dict())
            no_improve = 0
        else:
            no_improve += 1
        if iteration in snapshot_iters:  # v8-S10: best-so-far at end of iteration k
            snapshots[iteration] = {
                "rec": deepcopy(best_rec),
                "dec": deepcopy(best_dec),
                "best_iteration": int(best_iteration),
                "best_val_mse": float(best_val_mse),
                "reached": True,
            }
        if not candidate_accepted and no_improve >= patience:
            print(f"{phase_name}: early stopping")
            break
        if _deadline_passed(deadline_epoch):  # v8-S13
            stopped_by_deadline = True
            row["stopped_by_deadline"] = True
            print(f"{phase_name}: stopped by deadline")
            break

    rec.load_state_dict(best_rec)
    dec.load_state_dict(best_dec)
    for k in snapshot_iters:  # v8-S10: not reached -> final best state
        if k not in snapshots:
            snapshots[k] = {
                "rec": deepcopy(best_rec),
                "dec": deepcopy(best_dec),
                "best_iteration": int(best_iteration),
                "best_val_mse": float(best_val_mse),
                "reached": False,
            }
    if feedback_phase:
        accepted_update = bool(best_iteration > 0)
        history.append(
            {
                "phase": phase_name,
                "iteration": -1,
                "train_loss": np.nan,
                "train_mse": np.nan,
                "val_masked_mse": float(best_val_mse),
                "val_masked_rmse": math.sqrt(float(best_val_mse)),
                "val_masked_mae": (
                    float(baseline_val_mae)
                    if not accepted_update
                    else np.nan
                ),
                "val_n_masked": int(baseline_val_metrics["n_masked"]),
                "lr": optimizer.param_groups[0]["lr"],
                "seconds": 0.0,
                "has_classifier_feedback": True,
                "block8_candidate_mse_improved": accepted_update,
                "block8_candidate_mae_guard_passed": accepted_update,
                "block8_candidate_accepted": accepted_update,
                "block8_update_status": (
                    "accepted_best_candidate"
                    if accepted_update
                    else "rollback_to_pre_feedback_imputer"
                ),
                "stopped_by_deadline": bool(stopped_by_deadline),
            }
        )
        print(
            phase_name,
            "| Block8 imputer update accepted:", accepted_update,
            "| selected iteration:", best_iteration,
            "| selected masked MSE:", best_val_mse,
        )
    history_frame = pd.DataFrame(history)
    if "stopped_by_deadline" in history_frame.columns:
        history_frame["stopped_by_deadline"] = history_frame["stopped_by_deadline"].fillna(False).astype(bool)
    else:
        history_frame["stopped_by_deadline"] = False
    if snapshot_iters:
        return rec, dec, history_frame, best_val_mse, best_iteration, snapshots
    return rec, dec, history_frame, best_val_mse, best_iteration
