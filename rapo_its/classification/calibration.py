"""Classifier logits, probability calibration (temperature / Platt) and MC dropout."""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from rapo_its.config import cfg
from rapo_its.utils import deterministic_mc, rng_isolated
from rapo_its.classification.dataset import move_classifier_batch


@rng_isolated  # v8-S1
@torch.no_grad()
def collect_classifier_logits(model, loader, device):
    """Collect deterministic logits for calibration."""
    model.eval()
    object_ids = []
    labels = []
    logits_list = []
    for batch in loader:
        batch = move_classifier_batch(batch, device)
        output = model(batch)
        logits_list.append(output["logits"].detach().cpu())
        object_ids.extend(batch["object_ids"])
        labels.extend(batch["labels"].detach().cpu().numpy())
    logits = torch.cat(logits_list, dim=0)
    labels = np.asarray(labels, dtype=np.int64)
    return object_ids, labels, logits


def fit_temperature_scaling(model, val_loader, device):
    """Fit a scalar temperature on validation logits to reduce over-confidence.

    Temperature > 1 softens probabilities. This is useful when the classifier
    produces false positives with very high confidence.
    """
    if not cfg.use_temperature_scaling:
        return 1.0
    _, labels_np, logits_cpu = collect_classifier_logits(model, val_loader, device)
    logits = logits_cpu.to(device)
    labels = torch.tensor(labels_np, dtype=torch.long, device=device)
    log_temperature = nn.Parameter(torch.zeros(1, device=device))
    optimizer = optim.LBFGS(
        [log_temperature],
        lr=0.05,
        max_iter=cfg.calibration_max_iter,
        line_search_fn="strong_wolfe",
    )
    criterion = nn.CrossEntropyLoss()

    def closure():
        optimizer.zero_grad()
        temperature = torch.exp(log_temperature).clamp(
            cfg.temperature_min, cfg.temperature_max
        )
        loss = criterion(logits / temperature, labels)
        loss.backward()
        return loss

    try:
        optimizer.step(closure)
        temperature = float(
            torch.exp(log_temperature)
            .clamp(cfg.temperature_min, cfg.temperature_max)
            .detach()
            .cpu()
            .item()
        )
    except Exception as exc:
        print("Temperature scaling failed, using T=1.0 |", repr(exc))
        temperature = 1.0
    model.eval()
    return temperature


def _inverse_softplus(value):
    return float(value + math.log(-math.expm1(-value)))


def fit_platt_scaling(model, val_loader, device):
    """v8-S5: Platt scaling on validation logits.

    z = logit_1 - logit_0 (so softmax p_1 = sigmoid(z)); p = sigmoid(a * z + b)
    with a = softplus(alpha) > 0, fit by LBFGS on BCE. Unlike temperature
    scaling, the intercept b can remove the prior shift of the balanced sampler.
    Returns a plain dict {"method": "platt", "a": float, "b": float, ...}
    (picklable with weights_only, JSON-safe). Identity (a=1, b=0) on failure or
    single-class validation labels.
    """
    _, labels_np, logits_cpu = collect_classifier_logits(model, val_loader, device)
    labels_np = np.asarray(labels_np, dtype=np.int64)
    identity = {"method": "platt", "a": 1.0, "b": 0.0, "n": int(len(labels_np)), "fit_ok": False}
    valid = labels_np >= 0
    if valid.sum() < 2 or len(np.unique(labels_np[valid])) < 2:
        return identity
    margin = (logits_cpu[:, 1] - logits_cpu[:, 0]).double()[torch.from_numpy(valid)]
    target = torch.tensor(labels_np[valid], dtype=torch.float64)
    alpha = torch.tensor([_inverse_softplus(1.0)], dtype=torch.float64, requires_grad=True)
    beta = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    optimizer = optim.LBFGS(
        [alpha, beta], lr=0.5, max_iter=int(cfg.platt_max_iter),
        line_search_fn="strong_wolfe",
    )

    def closure():
        optimizer.zero_grad()
        scaled = F.softplus(alpha) * margin + beta
        loss = F.binary_cross_entropy_with_logits(scaled, target)
        loss.backward()
        return loss

    try:
        optimizer.step(closure)
        a = float(F.softplus(alpha).detach().item())
        b = float(beta.detach().item())
        if not (np.isfinite(a) and np.isfinite(b)):
            return identity
    except Exception as exc:
        print("Platt scaling failed, using identity |", repr(exc))
        return identity
    model.eval()
    return {"method": "platt", "a": a, "b": b, "n": int(valid.sum()), "fit_ok": True}


def fit_classifier_calibration(model, val_loader, device):
    """v8-S5: dispatch on cfg.classifier_calibration ("platt" -> dict,
    "temperature" -> float as in fix9, "none" -> 1.0)."""
    method = str(cfg.classifier_calibration).lower()
    if method == "platt":
        return fit_platt_scaling(model, val_loader, device)
    if method == "temperature":
        return fit_temperature_scaling(model, val_loader, device)
    if method == "none":
        return 1.0
    raise ValueError(f"unknown classifier_calibration {cfg.classifier_calibration!r}")


def calibrated_positive_probability(logits, calibration=1.0):
    """v8-S5: P(class 1) from logits under a float temperature (fix9) or a
    calibration dict ({"method": "platt", "a", "b"} or {"method": "temperature", "T"})."""
    if isinstance(calibration, dict):
        method = calibration.get("method", "platt")
        if method == "platt":
            margin = logits[:, 1] - logits[:, 0]
            return torch.sigmoid(float(calibration["a"]) * margin + float(calibration["b"]))
        if method == "temperature":
            calibration = float(calibration.get("T", calibration.get("temperature", 1.0)))
        else:
            raise ValueError(f"unknown calibration method {method!r}")
    temperature = max(float(1.0 if calibration is None else calibration), 1e-6)
    return F.softmax(logits / temperature, dim=-1)[:, 1]


def calibration_summary(calibration):
    """v8-S5: flat, JSON/CSV-friendly description of a calibration object."""
    if isinstance(calibration, dict):
        return {
            "calibration_method": calibration.get("method", "platt"),
            "calibration_temperature": float(calibration.get("T", np.nan)),
            "platt_a": float(calibration.get("a", np.nan)),
            "platt_b": float(calibration.get("b", np.nan)),
        }
    return {
        "calibration_method": "temperature",
        "calibration_temperature": float(1.0 if calibration is None else calibration),
        "platt_a": np.nan,
        "platt_b": np.nan,
    }


@torch.no_grad()
def classifier_probabilities(model, loader, device, mc_runs=1, temperature=1.0, mc_tag="mcdrop"):
    """v8-S5: ``temperature`` is a float (fix9) or a calibration dict (Platt).
    v8-S1: MC-dropout runs (mc_runs > 1) execute inside deterministic_mc(mc_tag)."""
    object_ids = []
    labels = []
    probability_runs = []
    calibration = 1.0 if temperature is None else temperature
    if not isinstance(calibration, dict):
        calibration = max(float(calibration), 1e-6)
    # v8-S1: always isolated (loader iteration also consumes the global RNG);
    # the seed only matters for MC dropout (mc_runs > 1).
    with deterministic_mc(mc_tag):
        _classifier_probability_runs(
            model, loader, device, mc_runs, calibration, probability_runs,
            object_ids, labels,
        )
    object_ids = object_ids[0] if object_ids else []
    labels = np.asarray(labels[0]) if labels else np.asarray([])
    stacked = np.stack(probability_runs, axis=0)
    mean_probability = stacked.mean(axis=0)
    variance = stacked.var(axis=0)
    entropy = -(
        mean_probability * np.log(mean_probability + 1e-8)
        + (1.0 - mean_probability)
        * np.log(1.0 - mean_probability + 1e-8)
    )
    model.eval()
    return object_ids, labels, mean_probability, variance, entropy


def _classifier_probability_runs(model, loader, device, mc_runs, calibration, probability_runs, object_ids, labels):
    for run_index in range(mc_runs):
        if mc_runs > 1:
            model.train()  # keep dropout active for MC uncertainty
        else:
            model.eval()
        run_probabilities = []
        run_ids = []
        run_labels = []
        for batch in loader:
            batch = move_classifier_batch(batch, device)
            logits = model(batch)["logits"]
            probabilities = calibrated_positive_probability(logits, calibration)  # v8-S5
            run_probabilities.append(probabilities.detach().cpu().numpy())
            run_ids.extend(batch["object_ids"])
            run_labels.extend(batch["labels"].detach().cpu().numpy())
        probability_runs.append(np.concatenate(run_probabilities))
        if run_index == 0:
            object_ids.append(run_ids)
            labels.append(np.asarray(run_labels))
