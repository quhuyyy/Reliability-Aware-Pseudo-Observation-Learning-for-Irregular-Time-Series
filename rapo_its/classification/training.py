"""Classifier training (focal loss with reliability weights, early stopping)."""

from copy import deepcopy

import numpy as np
import pandas as pd
from tqdm.auto import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import average_precision_score, roc_auc_score

from rapo_its.config import cfg
from rapo_its.utils import _deadline_passed, load_unwrapped_state, maybe_data_parallel, unwrap_model
from rapo_its.models.classifier import ReliabilityModelC
from rapo_its.classification.dataset import move_classifier_batch
from rapo_its.classification.calibration import classifier_probabilities
from rapo_its.classification.metrics import binary_metrics, choose_validation_threshold
from rapo_its.pipeline.selection import block7_classifier_loop_score


def train_classifier(
    train_loader,
    val_loader,
    device,
    name,
    model=None,
    epochs=None,
    learning_rate=None,
    deadline_epoch=None,
):
    if model is None:
        model = maybe_data_parallel(ReliabilityModelC().to(device))
    epochs = epochs or cfg.classifier_epochs
    learning_rate = learning_rate or cfg.classifier_lr
    optimizer = optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=cfg.classifier_weight_decay,
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-5
    )
    best_auc = -float("inf")
    best_state = None
    no_improve = 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        count = 0
        for batch in tqdm(
            train_loader, desc=f"{name} epoch {epoch}/{epochs}", leave=False
        ):
            batch = move_classifier_batch(batch, device)
            output = model(batch)
            # The training loader already uses a balanced sampler. Applying
            # inverse-frequency class weights here would double-correct TDEs.
            loss = F.cross_entropy(output["logits"], batch["labels"])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            running_loss += float(loss.detach().cpu()) * len(
                batch["labels"]
            )
            count += len(batch["labels"])
        _, val_labels, val_probs, _, _ = classifier_probabilities(
            model, val_loader, device
        )
        val_auc = roc_auc_score(val_labels, val_probs)
        val_pr_auc = average_precision_score(val_labels, val_probs)
        scheduler.step(val_auc)
        row = {
            "model": name,
            "epoch": epoch,
            "train_loss": running_loss / max(count, 1),
            "val_auc": val_auc,
            "val_pr_auc": val_pr_auc,
            "lr": optimizer.param_groups[0]["lr"],
            "stopped_by_deadline": False,  # v8-S13
        }
        history.append(row)
        print(row)
        if val_auc > best_auc + 1e-4:
            best_auc = val_auc
            best_state = deepcopy(unwrap_model(model).state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= cfg.classifier_patience:
                print(f"{name}: early stopping")
                break
        if _deadline_passed(deadline_epoch):  # v8-S13
            history[-1]["stopped_by_deadline"] = True
            print(f"{name}: stopped by deadline")
            break
    if best_state is not None:
        load_unwrapped_state(model, best_state)
    return model, pd.DataFrame(history)


def classifier_mask_reliability_loss(output, batch):
    """Reliability-aware focal classification loss.

    Fixes two earlier problems:
    1) pseudo-points are represented but cannot dominate real observations;
    2) the rare positive class receives more attention via focal loss.
    """
    logits = output["logits"]
    labels = batch["labels"]
    per_object_ce = F.cross_entropy(logits, labels, reduction="none")

    if cfg.use_focal_loss:
        pt = torch.exp(-per_object_ce).clamp(1e-6, 1.0)
        alpha = torch.where(
            labels == 1,
            torch.tensor(cfg.focal_alpha_pos, device=logits.device),
            torch.tensor(cfg.focal_alpha_neg, device=logits.device),
        )
        per_object_ce = alpha * (1.0 - pt).pow(cfg.focal_gamma) * per_object_ce

    class_multiplier = torch.where(
        labels == 1,
        torch.tensor(cfg.positive_class_loss_multiplier, device=logits.device),
        torch.tensor(1.0, device=logits.device),
    )
    per_object_ce = per_object_ce * class_multiplier

    valid = (~batch["padding_mask"]).float()
    mean_reliability = (
        batch["reliability"] * valid
    ).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
    object_weight = cfg.em_object_loss_floor + (
        1.0 - cfg.em_object_loss_floor
    ) * mean_reliability
    # v8-S7.1: per-object sample_weight (1 for real objects, r_fake for fakes,
    # whose input reliability is 1 so their fix9 factor is exactly 1).
    # Legacy datasets give sample_weight = 1 everywhere -> fix9 loss.
    sample_weight = batch.get("sample_weight")
    if sample_weight is not None:
        object_weight = object_weight * sample_weight.to(object_weight.dtype)
    return (per_object_ce * object_weight).sum() / object_weight.sum().clamp_min(1e-6)


def train_classifier_em(
    train_loader,
    val_loader,
    device,
    name,
    model=None,
    epochs=None,
    learning_rate=None,
    deadline_epoch=None,
):
    """Train Model C with reliability-aware focal loss and PR/F2 monitoring.

    Early stopping: cfg.classifier_patience epochs without monitor-score
    improvement (> 1e-4); the best-monitor epoch state is restored at the end.
    v8-S13: ``deadline_epoch`` stops after the current epoch (best state still
    restored); history column ``stopped_by_deadline``.
    """
    if model is None:
        model = maybe_data_parallel(ReliabilityModelC().to(device))
    epochs = epochs or cfg.classifier_epochs
    learning_rate = learning_rate or cfg.classifier_lr
    optimizer = optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=cfg.classifier_weight_decay,
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-5
    )
    best_score = -float("inf")
    best_state = deepcopy(unwrap_model(model).state_dict())
    no_improve = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        count = 0
        for batch in tqdm(
            train_loader,
            desc=f"{name} epoch {epoch}/{epochs}",
            leave=False,
        ):
            batch = move_classifier_batch(batch, device)
            output = model(batch)
            loss = classifier_mask_reliability_loss(output, batch)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            running_loss += float(loss.detach().cpu()) * len(batch["labels"])
            count += len(batch["labels"])

        _, val_labels, val_probs, val_var, val_ent = classifier_probabilities(
            model, val_loader, device, mc_runs=1, temperature=1.0
        )
        val_threshold, _ = choose_validation_threshold(val_labels, val_probs)
        val_metrics = binary_metrics(val_labels, val_probs, val_threshold)
        monitor_score = block7_classifier_loop_score(
            {
                "val_pr_auc": val_metrics["pr_auc"],
                "val_f2": val_metrics["f2"],
                "val_recall": val_metrics["recall"],
                "val_f1": val_metrics["f1"],
                "val_precision": val_metrics["precision"],
                "val_brier": val_metrics["brier"],
                "val_positive_rate": val_metrics["positive_rate"],
            }
        )
        scheduler.step(monitor_score)
        row = {
            "model": name,
            "epoch": epoch,
            "train_loss": running_loss / max(count, 1),
            "val_auc": val_metrics["roc_auc"],
            "val_pr_auc": val_metrics["pr_auc"],
            "val_f1": val_metrics["f1"],
            "val_f2": val_metrics["f2"],
            "val_recall": val_metrics["recall"],
            "val_precision": val_metrics["precision"],
            "val_threshold": val_threshold,
            "val_entropy_mean": float(np.mean(val_ent)),
            "monitor_score": monitor_score,
            "lr": optimizer.param_groups[0]["lr"],
            "stopped_by_deadline": False,  # v8-S13
        }
        history.append(row)
        print(row)

        if monitor_score > best_score + 1e-4:
            best_score = monitor_score
            best_state = deepcopy(unwrap_model(model).state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= cfg.classifier_patience:
                print(f"{name}: early stopping")
                break
        if _deadline_passed(deadline_epoch):  # v8-S13
            history[-1]["stopped_by_deadline"] = True
            print(f"{name}: stopped by deadline")
            break

    load_unwrapped_state(model, best_state)
    return model, pd.DataFrame(history)
