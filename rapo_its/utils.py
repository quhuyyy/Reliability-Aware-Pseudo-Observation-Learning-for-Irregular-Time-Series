"""Seeding, deterministic Monte-Carlo helpers, code hashing, deadlines and model wrappers."""

import random
import time
import zlib
import contextlib
import functools
import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from rapo_its.config import cfg


def stable_seed(base, tag=""):
    """v8-S1/S11: process-independent 31-bit seed from (base, tag) via zlib.crc32."""
    payload = f"{int(base)}|{tag}".encode("utf-8")
    return int(zlib.crc32(payload) & 0x7FFFFFFF)


def code_hash(paths=None):
    """v8-S11: git-free sha1 over the given source files (default: every .py file of the
    ``rapo_its`` package plus scripts/run_experiments.py). Missing files are skipped."""
    if paths is None:
        here = globals().get("__file__")
        package = Path(here).resolve().parent if here else Path.cwd() / "rapo_its"
        paths = sorted(package.rglob("*.py")) + [package.parent / "scripts" / "run_experiments.py"]
    digest = hashlib.sha1()
    for path in paths:
        path = Path(path)
        if path.is_file():
            name = path.name if path.parent.name in ("rapo_its", "scripts") else f"{path.parent.name}/{path.name}"
            digest.update(name.encode("utf-8"))
            digest.update(path.read_bytes())
    return digest.hexdigest()


def _deadline_passed(deadline_epoch):
    """v8-S13: True when a wall-clock deadline (time.time() units) has passed."""
    return deadline_epoch is not None and time.time() > float(deadline_epoch)


@contextlib.contextmanager
def deterministic_mc(tag, enabled=None):
    """v8-S1: run a stochastic evaluation inside torch.random.fork_rng.

    The global CPU/CUDA RNG state is saved, seeded with
    stable_seed(cfg.mc_eval_seed, tag), and restored on exit, so training
    randomness is untouched and repeated evaluations are identical.
    """
    enabled = cfg.deterministic_mc_eval if enabled is None else bool(enabled)
    if not enabled:
        yield None
        return
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices, enabled=True):
        seed = stable_seed(cfg.mc_eval_seed, tag)
        torch.manual_seed(seed)  # seeds CPU and all CUDA devices
        yield seed


def rng_isolated(func):
    """v8-S1: decorator running an evaluation inside deterministic_mc(<func name>).

    Besides MC sampling, evaluation paths consume the global torch RNG
    indirectly (every DataLoader iterator draws a base seed from it), which in
    fix9 made training randomness depend on how many evaluations ran. Under
    cfg.deterministic_mc_eval the global state is saved/restored around the call.
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        with deterministic_mc(f"isolated:{func.__name__}"):
            return func(*args, **kwargs)
    return wrapper


def latent_mc_noise(object_ids, num_samples, latent_shape, tag, device, dtype=torch.float32):
    """v8-S1: per-object standard-normal latent noise, shape (S, B, *latent_shape).

    Generated on CPU with a torch.Generator seeded by
    stable_seed(cfg.mc_eval_seed, f"{tag}:{object_id}"), so the noise of an
    object does not depend on batch composition, loader order, or device
    (common random numbers across models/arms; identical on CPU and CUDA).
    """
    chunks = []
    for object_id in object_ids:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(stable_seed(cfg.mc_eval_seed, f"{tag}:{object_id}"))
        chunks.append(
            torch.randn((int(num_samples),) + tuple(latent_shape), generator=generator)
        )
    return torch.stack(chunks, dim=1).to(device=device, dtype=dtype)


def unwrap_model(model):
    """Return the actual module when DataParallel is used."""
    return model.module if isinstance(model, nn.DataParallel) else model


def maybe_data_parallel(model):
    """Use both Kaggle T4 GPUs for Model C. mTAN remains on one GPU for safety."""
    if (
        cfg.use_data_parallel_classifier
        and torch.cuda.is_available()
        and torch.cuda.device_count() >= 2
    ):
        print("Using DataParallel for Model C on", torch.cuda.device_count(), "GPUs")
        return nn.DataParallel(model)
    return model


def load_unwrapped_state(model, state_dict):
    unwrap_model(model).load_state_dict(state_dict)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# EM-like full-loop utilities
def safe_display(obj):
    try:
        display(obj)
    except NameError:
        print(obj)


def _safe_corr_np(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return 0.0
    a = a[ok]
    b = b[ok]
    if np.std(a) <= 1e-8 or np.std(b) <= 1e-8:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _nan_get(row, key):
    if row is None:
        return np.nan
    value = row.get(key, np.nan)
    try:
        return float(value)
    except Exception:
        return value
