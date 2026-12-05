"""Imputer objectives: Gaussian likelihood, KL, forward pass and IWAE object loss."""

import math

import numpy as np
import torch

from rapo_its.config import cfg, DIM


# Original mTAN utility functions from mTAN/src/utils.py.
def log_normal_pdf(x, mean, logvar, mask):
    constant = torch.log(
        torch.tensor([2.0 * np.pi], dtype=torch.float32, device=x.device)
    )
    return (
        -0.5
        * (constant + logvar + (x - mean) ** 2.0 / torch.exp(logvar))
        * mask
    )


def normal_kl(mu1, lv1, mu2, lv2):
    v1 = torch.exp(lv1)
    v2 = torch.exp(lv2)
    lstd1 = lv1 / 2.0
    lstd2 = lv2 / 2.0
    return lstd2 - lstd1 + (
        (v1 + (mu1 - mu2) ** 2.0) / (2.0 * v2)
    ) - 0.5


def mean_squared_error(original, prediction, mask):
    error = (original - prediction) ** 2
    return (error * mask).sum() / mask.sum().clamp_min(1.0)


def subsample_timepoints(data, time_steps, mask, percentage_tp_to_sample=None):
    for index in range(data.size(0)):
        current_mask = mask[index].sum(-1).cpu()
        non_missing = np.where(current_mask > 0)[0]
        n_to_sample = max(
            1, int(len(non_missing) * percentage_tp_to_sample)
        )
        sampled = sorted(
            np.random.choice(non_missing, n_to_sample, replace=False)
        )
        set_to_zero = np.setdiff1d(non_missing, sampled)
        data[index, set_to_zero] = 0.0
        mask[index, set_to_zero] = 0.0
    return data, time_steps, mask


def compute_losses(
    dec_train_batch, qz0_mean, qz0_logvar, pred_x, device
):
    observed_data = dec_train_batch[:, :, :DIM]
    observed_mask = dec_train_batch[:, :, DIM:2 * DIM]
    noise_std = torch.zeros_like(pred_x, device=device) + cfg.std
    noise_logvar = 2.0 * torch.log(noise_std)
    logpx = log_normal_pdf(
        observed_data, pred_x, noise_logvar, observed_mask
    ).sum(-1).sum(-1)
    prior_mean = torch.zeros_like(qz0_mean, device=device)
    prior_logvar = torch.zeros_like(qz0_logvar, device=device)
    analytic_kl = normal_kl(
        qz0_mean, qz0_logvar, prior_mean, prior_logvar
    ).sum(-1).sum(-1)
    if cfg.norm:
        counts = observed_mask.sum(-1).sum(-1).clamp_min(1.0)
        logpx = logpx / counts
        analytic_kl = analytic_kl / counts
    return logpx, analytic_kl


def model_forward(rec, dec, batch, num_samples, device):
    batch_size = batch.shape[0]
    observed_data = batch[:, :, :DIM]
    observed_mask = batch[:, :, DIM:2 * DIM]
    observed_times = batch[:, :, -1]
    subsampled_data, subsampled_times, subsampled_mask = subsample_timepoints(
        observed_data.clone(),
        observed_times.clone(),
        observed_mask.clone(),
        cfg.sample_tp,
    )
    encoded = rec(
        torch.cat((subsampled_data, subsampled_mask), dim=2),
        subsampled_times,
    )
    mean = encoded[:, :, :cfg.latent_dim]
    logvar = encoded[:, :, cfg.latent_dim:]
    epsilon = torch.randn(
        num_samples, mean.shape[0], mean.shape[1], mean.shape[2],
        device=device,
    )
    latent = epsilon * torch.exp(0.5 * logvar) + mean
    latent = latent.view(-1, mean.shape[1], mean.shape[2])
    repeated_times = (
        observed_times[None, :, :]
        .repeat(num_samples, 1, 1)
        .view(-1, observed_times.shape[1])
    )
    prediction = dec(latent, repeated_times)
    prediction = prediction.view(
        num_samples, batch_size, prediction.shape[1], prediction.shape[2]
    )
    return prediction, mean, logvar


def object_confidence_weights(object_ids, confidence_map, device):
    """Object-level weights coming from the classifier E-step.

    confidence_map is produced from MC-dropout entropy. High confidence means
    the current pseudo-augmented sequence is more reliable for that object.
    The floor prevents uncertain objects from being completely ignored.
    """
    if not confidence_map:
        return None
    weights = [
        float(np.clip(confidence_map.get(str(object_id), 1.0),
                      cfg.em_confidence_floor, 1.0))
        for object_id in object_ids
    ]
    return torch.tensor(weights, dtype=torch.float32, device=device)


def iwae_object_loss(logpx, analytic_kl, kl_coefficient, weights=None):
    """IWAE/ELBO loss with optional object-level EM confidence weights."""
    per_object_elbo = (
        torch.logsumexp(
            logpx - kl_coefficient * analytic_kl.unsqueeze(0),
            dim=0,
        )
        - math.log(cfg.k_iwae)
    )
    if weights is None:
        return -per_object_elbo.mean()
    weights = weights / weights.mean().clamp_min(1e-6)
    return -(per_object_elbo * weights).mean()
