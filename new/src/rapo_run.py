"""RAPO-ITS v8 experiment driver.

Implements the experiments of docs/00_DESIGN_SPEC_v8.md (E1-E4) on top of
rapo_core (fix9 definitions + v8 patches) and rapo_baselines.

CLI
---
  python rapo_run.py launch   --out OUT --gpu0-seeds 0 --gpu1-seeds 1 --hours 11
  python rapo_run.py worker   --out OUT --seeds 0,2 [--deadline-epoch T]
  python rapo_run.py baselines --out OUT [--deadline-epoch T]
  python rapo_run.py export   --out OUT --seed 0            (E4 only)
  add --profile smoke for a tiny end-to-end CPU test.

Every stage writes a marker ``_done_<stage>.json`` into the seed folder and is
skipped when the marker exists, so a run can be resumed (S13).
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import rapo_core as rc  # noqa: E402

cfg = rc.cfg

DRIVER_VERSION = "2026-11-27-rapo-its-v8-driver"

# ----------------------------------------------------------------------------
# Profiles
# ----------------------------------------------------------------------------
FULL_OVERRIDES = {
    # S10 pretraining budget
    "niters": 500,
    "patience": 40,
    "pretrain_snapshot_iter": 180,
    # E2 loop
    "em_safety_max_rounds": 12,
    "em_joint_patience": 3,
    "em_min_rounds_before_stop": 3,
    # S13 one GPU per worker
    "use_data_parallel_classifier": False,
    # S12
    "save_debug_csv": False,
    "file_prefix": "v8_",
}

DRIVER_DEFAULTS = {
    "c1_only_max_rounds": 20,
    "c1_only_patience": 2,
    "e3_epochs": 60,
    "e3_patience": 10,
    "e3_classifier_seeds": (0, 1),
    "e3_variants": ("K0", "K3", "K2", "K1", "K4"),
    "e4_seed": 0,
    "split_seed": 0,
}

SMOKE_OVERRIDES = {
    "niters": 3,
    "patience": 3,
    "pretrain_snapshot_iter": 2,
    "classifier_epochs": 2,
    "classifier_patience": 2,
    "em_classifier_epochs_first": 1,
    "em_classifier_epochs_next": 1,
    "block7_inner_max_iters": 1,
    "block7_inner_epochs_first": 1,
    "block7_inner_epochs_next": 1,
    "em_safety_max_rounds": 2,
    "em_min_rounds_before_stop": 1,
    "em_joint_patience": 1,
    "imputation_eval_samples": 2,
    "pseudo_mc_samples": 2,
    "mc_dropout_runs": 2,
    "fake_usefulness_mc_runs": 1,
    "block8_fix9_candidate_iters": 1,
}
SMOKE_DRIVER = {
    "c1_only_max_rounds": 2,
    "c1_only_patience": 1,
    "e3_epochs": 2,
    "e3_patience": 2,
    "e3_classifier_seeds": (0,),
    "smoke_n_train": 40,
    "smoke_n_val": 20,
    "smoke_n_internal": 20,
    "smoke_n_test": 15,
}

DRV: dict = {}


def setup_profile(profile: str) -> None:
    DRV.clear()
    DRV.update(DRIVER_DEFAULTS)
    overrides = dict(FULL_OVERRIDES)
    if profile == "smoke":
        overrides.update(SMOKE_OVERRIDES)
        DRV.update(SMOKE_DRIVER)
    DRV["profile"] = profile
    rc.apply_overrides(cfg, overrides)


# ----------------------------------------------------------------------------
# Small utilities
# ----------------------------------------------------------------------------
def log(*args):
    stamp = time.strftime("%H:%M:%S")
    print(f"[{stamp}][pid {os.getpid()}]", *args, flush=True)


def jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return repr(obj)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(jsonable(payload), indent=2))
    tmp.replace(path)


def code_hash() -> str:
    h = hashlib.sha1()
    for name in ("rapo_core.py", "rapo_run.py", "rapo_baselines.py"):
        p = HERE / name
        if p.exists():
            h.update(p.read_bytes())
    return h.hexdigest()[:12]


def cfg_dict() -> dict:
    out = {}
    for key in dir(cfg):
        if key.startswith("_"):
            continue
        value = getattr(cfg, key)
        if callable(value):
            continue
        out[key] = value
    return jsonable(out)


class Deadline:
    def __init__(self, epoch: float | None):
        self.epoch = float(epoch) if epoch else float("inf")

    def left(self) -> float:
        return self.epoch - time.time()

    def sub(self, fraction: float, reserve: float = 0.0) -> float:
        """Deadline for a sub-stage = now + fraction * (time left - reserve)."""
        if not math.isfinite(self.epoch):
            return None
        return time.time() + max(0.0, fraction * (self.left() - reserve))


class SeedRun:
    """Folder + markers + timing for one model seed."""

    def __init__(self, out_root: Path, seed: int):
        self.seed = int(seed)
        self.dir = Path(out_root) / f"seed_{self.seed}"
        self.dir.mkdir(parents=True, exist_ok=True)

    def marker(self, stage: str) -> Path:
        return self.dir / f"_done_{stage}.json"

    def done(self, stage: str) -> bool:
        return self.marker(stage).exists()

    def mark(self, stage: str, info: dict | None = None) -> None:
        write_json(self.marker(stage), {"stage": stage, "time": time.time(), **(info or {})})

    def timing(self, stage: str, seconds: float, status: str) -> None:
        row = pd.DataFrame([{
            "seed": self.seed, "stage": stage, "seconds": float(seconds),
            "status": status, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        }])
        path = self.dir / "timing.csv"
        row.to_csv(path, mode="a", header=not path.exists(), index=False)

    def status(self, **kwargs) -> None:
        path = self.dir / "status.json"
        current = json.loads(path.read_text()) if path.exists() else {}
        current.update(kwargs)
        current["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        write_json(path, current)


def run_stage(run: SeedRun, stage: str, fn, *args, **kwargs):
    if run.done(stage):
        log(f"seed {run.seed}: stage {stage} already done -> skip")
        return "done"
    run.status(stage=stage, state="running")
    started = time.time()
    try:
        info = fn(*args, **kwargs) or {}
    except Exception:  # noqa: BLE001 - keep the other stages alive
        err = traceback.format_exc()
        log(f"seed {run.seed}: stage {stage} FAILED\n{err}")
        (run.dir / f"_error_{stage}.txt").write_text(err)
        run.timing(stage, time.time() - started, "failed")
        run.status(stage=stage, state="failed")
        return "failed"
    status = info.pop("_status", "ok") if isinstance(info, dict) else "ok"
    run.timing(stage, time.time() - started, status)
    if status == "ok":
        run.mark(stage, {"seconds": time.time() - started, **(info if isinstance(info, dict) else {})})
    run.status(stage=stage, state=status)
    return status


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
class Data:
    """Everything that depends only on the data and the fixed split."""

    def __init__(self, device, need_test: bool = False):
        rc.seed_everything(int(DRV["split_seed"]))
        self.device = device
        self.root = rc.resolve_root()
        log("data root:", self.root)
        train_log = pd.read_csv(self.root / "train_log.csv")
        test_log = pd.read_csv(self.root / "test_log.csv")
        sample_submission = pd.read_csv(self.root / "sample_submission.csv")
        for frame in (train_log, test_log, sample_submission):
            frame["object_id"] = frame["object_id"].astype(str)
        self.train_log, self.test_log, self.sample_submission = train_log, test_log, sample_submission

        train_raw = rc.load_all_splits(self.root, cfg.train_file)
        train_raw["object_id"] = train_raw["object_id"].astype(str)
        label_map = train_log.set_index("object_id")["target"].to_dict()
        self.label_map = label_map
        split_map = make_fixed_split(train_raw, label_map)
        if DRV.get("profile") == "smoke":
            split_map = smoke_subset(split_map, label_map)
        self.split_map = split_map
        keep = set().union(*[set(v) for v in split_map.values()])
        train_raw = train_raw[train_raw["object_id"].isin(keep)].reset_index(drop=True)

        if int(cfg.block7_minority_label) < 0:
            cfg.block7_minority_label = rc.infer_block7_minority_label(train_log, split_map["train"])

        self.band_scaler = rc.fit_band_scaler(
            train_raw[train_raw["object_id"].isin(set(split_map["train"]))]
        )
        rc.set_band_scaler(self.band_scaler)
        self.train_frame = rc.apply_band_scaler(train_raw, self.band_scaler)
        self.global_stats = rc.fit_global_stats(train_log, split_map["train"])

        self.mtan_datasets = {
            name: rc.MallornMTANDataset(self.train_frame, ids) for name, ids in split_map.items()
        }
        self.mtan_loaders = {
            "train": rc.make_loader(self.mtan_datasets["train"], shuffle=True),
            "validation": rc.make_loader(self.mtan_datasets["validation"], shuffle=False),
            "internal_test": rc.make_loader(self.mtan_datasets["internal_test"], shuffle=False),
        }
        self.n_train_pos = int(sum(int(label_map[o]) for o in split_map["train"]))
        log("objects:", {k: len(v) for k, v in split_map.items()}, "| train positives:", self.n_train_pos)

        self.test_frame = None
        self.test_objects = None
        if need_test:
            test_raw = rc.load_all_splits(self.root, cfg.test_file)
            test_raw["object_id"] = test_raw["object_id"].astype(str)
            test_objects = test_log["object_id"].to_numpy()
            if DRV.get("profile") == "smoke":
                test_objects = test_objects[: int(DRV["smoke_n_test"])]
                test_raw = test_raw[test_raw["object_id"].isin(set(test_objects))]
            self.test_frame = rc.apply_band_scaler(test_raw.reset_index(drop=True), self.band_scaler)
            self.test_objects = test_objects


def make_fixed_split(train_raw, label_map):
    """fix9 split with random_state = split_seed (decoupled from the model seed)."""
    from sklearn.model_selection import train_test_split

    all_objects = train_raw["object_id"].drop_duplicates().to_numpy()
    all_labels = np.array([int(label_map[o]) for o in all_objects])
    s = int(DRV["split_seed"])
    train_val, internal = train_test_split(
        all_objects, test_size=cfg.internal_test_fraction, random_state=s, stratify=all_labels
    )
    tv_labels = np.array([int(label_map[o]) for o in train_val])
    rel = cfg.val_fraction / (1.0 - cfg.internal_test_fraction)
    train, val = train_test_split(train_val, test_size=rel, random_state=s, stratify=tv_labels)
    split_map = {"train": train, "validation": val, "internal_test": internal}
    check_split_against_fix9(split_map)
    return split_map


def check_split_against_fix9(split_map):
    candidates = [
        HERE / "fix9_official_train_object_split.csv",
        HERE.parent.parent / "main/code/output_ver7_fix9/ver7_fix9_official_train_object_split.csv",
    ]
    for path in candidates:
        if path.exists():
            ref = pd.read_csv(path, dtype={"object_id": str})
            for name, ids in split_map.items():
                want = set(ref.loc[ref["split"] == name, "object_id"].astype(str))
                got = set(map(str, ids))
                if want != got:
                    raise RuntimeError(f"split '{name}' differs from fix9 split file {path}")
            log("split identical to fix9 split:", path.name)
            return True
    log("WARNING: fix9 split file not found; split recomputed deterministically (seed 0)")
    return False


def smoke_subset(split_map, label_map):
    rng = np.random.default_rng(0)
    sizes = {"train": DRV["smoke_n_train"], "validation": DRV["smoke_n_val"],
             "internal_test": DRV["smoke_n_internal"]}
    out = {}
    for name, ids in split_map.items():
        ids = np.asarray(ids)
        labels = np.array([int(label_map[o]) for o in ids])
        pos, neg = ids[labels == 1], ids[labels == 0]
        n_pos = min(len(pos), max(3, sizes[name] // 5))
        chosen = np.concatenate([
            rng.choice(pos, n_pos, replace=False),
            rng.choice(neg, sizes[name] - n_pos, replace=False),
        ])
        out[name] = chosen
    return out


# ----------------------------------------------------------------------------
# Imputer helpers
# ----------------------------------------------------------------------------
def new_imputer(device):
    reference_times = torch.linspace(0, 1, cfg.num_ref_points)
    rec = rc.enc_mtan_rnn(rc.DIM, reference_times, cfg.latent_dim, cfg.rec_hidden,
                          cfg.embed_time, cfg.enc_num_heads, cfg.learn_emb).to(device)
    dec = rc.dec_mtan_rnn(rc.DIM, reference_times, cfg.latent_dim, cfg.gen_hidden,
                          cfg.embed_time, cfg.dec_num_heads, cfg.learn_emb).to(device)
    return rec, dec


def save_imputer(path: Path, rec, dec, **meta):
    torch.save({"rec_state_dict": rec.state_dict(), "dec_state_dict": dec.state_dict(),
                "config": cfg_dict(), **meta}, path)


def load_imputer(path: Path, device):
    rec, dec = new_imputer(device)
    ckpt = torch.load(path, map_location=device, weights_only=False)
    rec.load_state_dict(ckpt["rec_state_dict"])
    dec.load_state_dict(ckpt["dec_state_dict"])
    return rec, dec, ckpt


def selection_mse(rec, dec, data: Data, split="validation"):
    metrics = rc.evaluate_selection_metrics(
        rec, dec, data.mtan_loaders[split], data.device, seed_bases=tuple(cfg.selection_mask_seeds)
    )
    return metrics


def holdout(rec, dec, data: Data, split: str, seed_base: int, strategy: str, desc: str):
    return rc.evaluate_imputation_holdout_detailed(
        rec, dec, data.mtan_loaders[split], data.device,
        num_samples=cfg.imputation_eval_samples, save_path=None, desc=desc,
        seed_base=seed_base, strategy=strategy,
    )


def fit_calibrator_for(rec, dec, data: Data, tag: str):
    """S2: fit the calibrator on validation predictions of the SELECTION mask."""
    calibrator, _ = rc.fit_calibrator_on_selection_mask(
        rec, dec, data.mtan_loaders["validation"], data.device, strategy="gap_stratified", set_current=True
    )
    return calibrator


STRATEGIES = ("gap_stratified", "pseudo_regime")


def evaluate_imputer_arm(run: SeedRun, arm: str, rec, dec, data: Data, save_points=True):
    """Report metrics for one imputer arm (E1)."""
    calibrator = fit_calibrator_for(rec, dec, data, arm)
    calibrator.to_csv(run.dir / f"v8_{arm}_calibrator.csv", index=False)
    rows = []
    for split in ("validation", "internal_test"):
        for strategy in STRATEGIES:
            raw = holdout(rec, dec, data, split, cfg.eval_mask_seed, strategy, f"{arm} {split} {strategy}")
            cal = rc.apply_imputation_uncertainty_calibration(raw, calibrator)
            q_cal = rc.summarize_imputation_quality(cal, prefix="m")
            q_raw = rc.summarize_imputation_quality(raw, prefix="m")
            row = {"seed": run.seed, "arm": arm, "split": split, "strategy": strategy}
            row.update({f"cal_{k[2:]}": v for k, v in q_cal.items()})
            row.update({f"raw_{k[2:]}": v for k, v in q_raw.items()})
            rows.append(row)
            if save_points:
                keep_cols = [c for c in cal.columns]
                cal[keep_cols].to_csv(
                    run.dir / f"v8_{arm}_{split}_{strategy}_holdout_points.csv.gz",
                    index=False, compression="gzip",
                )
    sel_val = selection_mse(rec, dec, data, "validation")
    sel_int = selection_mse(rec, dec, data, "internal_test")
    for row in rows:
        row["selection_val_mse"] = float(sel_val["masked_mse"])
        row["selection_internal_mse"] = float(sel_int["masked_mse"])
    df = pd.DataFrame(rows)
    df.to_csv(run.dir / f"v8_{arm}_imputation_summary.csv", index=False)
    return df


# ----------------------------------------------------------------------------
# E1 stages
# ----------------------------------------------------------------------------
def stage_pretrain(run: SeedRun, data: Data, deadline_epoch):
    rc.seed_everything(run.seed)
    rec, dec = new_imputer(data.device)
    out = rc.train_imputer_phase(
        rec, dec, data.mtan_loaders["train"], data.mtan_loaders["validation"], data.device,
        phase_name="Pretrain_mTAN_imputer", max_iters=cfg.niters, learning_rate=cfg.lr,
        confidence_map=None, patience=cfg.patience,
        snapshot_iters=(int(cfg.pretrain_snapshot_iter),), deadline_epoch=deadline_epoch,
    )
    rec, dec, history, best_val_mse, best_iteration, snapshots = out
    history.to_csv(run.dir / "v8_pretrain_history.csv", index=False)
    save_imputer(run.dir / "imputer_I1.pt", rec, dec, best_iteration=best_iteration,
                 best_selection_mse=best_val_mse, arm="I1")
    snap = snapshots[int(cfg.pretrain_snapshot_iter)]
    rec0, dec0 = new_imputer(data.device)
    rec0.load_state_dict(snap["rec"])
    dec0.load_state_dict(snap["dec"])
    save_imputer(run.dir / "imputer_I0.pt", rec0, dec0, best_iteration=snap["best_iteration"],
                 best_selection_mse=snap["best_val_mse"], arm="I0", reached=snap.get("reached", True))
    stopped = bool(history.get("stopped_by_deadline", pd.Series([False])).any())
    return {"best_iteration": int(best_iteration), "best_selection_mse": float(best_val_mse),
            "i0_best_iteration": int(snap["best_iteration"]), "stopped_by_deadline": stopped}


def c1_only_loop(run: SeedRun, data: Data, base_arm: str, deadline_epoch):
    """E1: repeated Block-8 C1 updates without any classifier or pseudo signal."""
    rec, dec, _ = load_imputer(run.dir / f"imputer_{base_arm}.pt", data.device)
    empty_store, _ = rc.build_block8_pseudo_target_store(pd.DataFrame(), data.train_frame, {})
    rows, histories = [], []
    rejections = 0
    for r in range(1, int(DRV["c1_only_max_rounds"]) + 1):
        if deadline_epoch and time.time() > deadline_epoch:
            log(f"seed {run.seed} {base_arm}+C1: deadline reached at round {r}")
            break
        rec, dec, hist, base_metrics, decision = rc.run_fix9_block8_candidates(
            rec, dec, data.mtan_loaders["train"], data.mtan_loaders["validation"], data.device,
            empty_store, r, deadline_epoch=deadline_epoch,
        )
        histories.append(hist.assign(c1_round=r))
        accepted = bool(decision["accepted"])
        rows.append({
            "seed": run.seed, "base_arm": base_arm, "round": r, "accepted": accepted,
            "selected_candidate": decision["selected_candidate"],
            "baseline_mse": float(base_metrics["masked_mse"]),
            "selected_mse": float(decision["selected_metrics"]["masked_mse"]),
        })
        rejections = 0 if accepted else rejections + 1
        if rejections >= int(DRV["c1_only_patience"]):
            break
    pd.DataFrame(rows).to_csv(run.dir / f"v8_{base_arm}C1_rounds.csv", index=False)
    if histories:
        pd.concat(histories, ignore_index=True).to_csv(run.dir / f"v8_{base_arm}C1_history.csv", index=False)
    save_imputer(run.dir / f"imputer_{base_arm}C1.pt", rec, dec, arm=f"{base_arm}+C1",
                 rounds=len(rows), accepted=int(sum(r["accepted"] for r in rows)))
    return {"rounds": len(rows), "accepted": int(sum(r["accepted"] for r in rows))}


def stage_eval_arm(run: SeedRun, data: Data, arm_file: str, arm_name: str):
    rec, dec, _ = load_imputer(run.dir / f"imputer_{arm_file}.pt", data.device)
    df = evaluate_imputer_arm(run, arm_name, rec, dec, data)
    main = df[(df.split == "internal_test") & (df.strategy == "gap_stratified")].iloc[0]
    return {"internal_rmse": float(main.get("cal_rmse", np.nan))}


# ----------------------------------------------------------------------------
# Classifier helpers
# ----------------------------------------------------------------------------
def fit_cls_calibration(model, loader, device):
    return rc.fit_classifier_calibration(model, loader, device)


def make_pseudo_map(rec, dec, data: Data, tag: str):
    """Calibrated pseudo points for all splits + train-fitted reliability tau (S3/S4)."""
    pseudo_map, var_threshold = rc.generate_filtered_pseudo_map(
        rec, dec, data.train_frame, data.split_map, data.device, tag
    )
    tau = rc.fit_reliability_var_tau(pseudo_map["train"])
    return pseudo_map, float(var_threshold), float(tau)


def loaders_for(data: Data, pseudo_map=None, fake_map=None, tau=None, pseudo_override=None):
    return rc.build_loaders_for_model_c(
        data.train_frame, data.train_log, data.split_map, data.global_stats,
        pseudo_map=pseudo_map, confidence_map=None, fake_map=fake_map,
        reliability_var_tau=tau, pseudo_reliability_override=pseudo_override,
    )


def reliability_summary(pseudo_map, tau, tag: str = "train") -> dict:
    """Quantiles of the pseudo-point input reliability actually fed to Model C (S4)."""
    return rc.summarize_pseudo_reliability(pseudo_map[tag], tau, tag)


def predictions_frame(model, loader, device, calibration, split, mc_runs=None):
    ids, labels, probs, var, ent = rc.classifier_probabilities(
        model, loader, device, mc_runs=mc_runs or cfg.mc_dropout_runs, temperature=calibration,
        mc_tag=f"mcdrop:{split}",
    )
    return pd.DataFrame({"object_id": ids, "target": labels, "probability_tde": probs,
                         "mc_variance": var, "predictive_entropy": ent, "split": split})


# ----------------------------------------------------------------------------
# E2 full loop
# ----------------------------------------------------------------------------
def stage_full_loop(run: SeedRun, data: Data, deadline_epoch):
    device = data.device
    rc.seed_everything(run.seed)
    cfg.work_dir = str(run.dir / "e2_work")
    Path(cfg.work_dir).mkdir(parents=True, exist_ok=True)
    rec, dec, _ = load_imputer(run.dir / "imputer_I1.pt", device)

    # Real-only warm start (fix9 protocol).
    real_datasets, real_loaders = loaders_for(data)
    real_model, real_history = rc.train_classifier_em(
        real_loaders["train"], real_loaders["validation"], device, "E2_real_only_warmstart",
        model=None, epochs=cfg.classifier_epochs, learning_rate=cfg.classifier_lr,
        deadline_epoch=deadline_epoch,
    )
    real_history.to_csv(run.dir / "v8_e2_real_only_history.csv", index=False)
    em_model = rc.maybe_data_parallel(rc.ReliabilityModelC().to(device))
    rc.load_unwrapped_state(em_model, deepcopy(rc.unwrap_model(real_model).state_dict()))

    calibrator = fit_calibrator_for(rec, dec, data, "E2_round_0")
    imputer_changed = False
    best_cls_score = -float("inf")
    joint_no_improve = 0
    rows, cls_histories, imp_histories = [], [], []
    block7_feedback = {}
    fake_bank = pd.DataFrame()
    stop_reason = "safety_max_rounds_reached"
    round_seconds = []
    calib, threshold = None, None
    em_round = 0
    while True:
        em_round += 1
        t_round = time.time()
        if deadline_epoch and round_seconds and time.time() + np.mean(round_seconds) > deadline_epoch:
            stop_reason = "deadline"
            em_round -= 1
            break
        round_name = f"E2_round_{em_round}"
        log(f"seed {run.seed}: {round_name}")
        if imputer_changed:
            calibrator = fit_calibrator_for(rec, dec, data, round_name)
            imputer_changed = False

        pseudo_map, var_threshold, tau = make_pseudo_map(rec, dec, data, round_name)
        datasets, loaders = loaders_for(data, pseudo_map=pseudo_map, tau=tau)
        rel_stats = reliability_summary(pseudo_map, tau, "train")

        epochs = cfg.em_classifier_epochs_first if em_round == 1 else cfg.em_classifier_epochs_next
        lr = (cfg.classifier_lr * cfg.em_classifier_lr_factor_warm_start if em_round == 1
              else cfg.classifier_lr * cfg.em_classifier_lr_factor_next)
        em_model, hist = rc.train_classifier_em(
            loaders["train"], loaders["validation"], device, f"E2_{round_name}_pseudo",
            model=em_model, epochs=epochs, learning_rate=lr, deadline_epoch=deadline_epoch,
        )
        cls_histories.append(hist.assign(em_round=em_round, stage="pre_block7"))

        # Block 7 inner loop (S7: regenerated bank, capped, loss-weighted fakes).
        train_ids = [str(o) for o in data.split_map["train"]]
        train_labels = [int(data.label_map[o]) for o in train_ids]
        hard_df = rc.select_block7_minority_sources(
            train_ids, train_labels, probabilities=None, entropy=None, threshold=0.5,
            minority_label=cfg.block7_minority_label,
        )
        round_bank = pd.DataFrame()
        best_inner, inner_no_improve, inner_rows = -float("inf"), 0, []
        for inner in range(1, int(cfg.block7_inner_max_iters) + 1):
            inner_name = f"{round_name}_B7_{inner}"
            calib = fit_cls_calibration(em_model, loaders["validation"], device)
            _, v_lab, v_prob, _, _ = rc.classifier_probabilities(
                em_model, loaders["validation"], device, mc_runs=cfg.mc_dropout_runs, temperature=calib,
                mc_tag=f"mcdrop:mining:{inner_name}",
            )
            mining_threshold, _ = rc.choose_validation_threshold(v_lab, v_prob)
            new_fake_map, inner_summary = rc.generate_filtered_fake_trajectory_map(
                rec, dec, data.train_frame, data.train_log, hard_df, device, inner_name,
                train_object_ids=data.split_map["train"], classifier_model=em_model,
                global_stats=data.global_stats, threshold=mining_threshold, temperature=calib,
                minority_label=cfg.block7_minority_label, generator_feedback=block7_feedback,
                deadline_epoch=deadline_epoch,
            )
            accepted = new_fake_map.get("train", pd.DataFrame())
            block7_feedback = rc.update_block7_generator_feedback(
                block7_feedback, hard_df, accepted, round_token=round_name
            )
            round_bank, bank_summary = rc.update_fake_bank(
                round_bank, accepted, n_train_positives=data.n_train_pos, new_round=(inner == 1)
            )
            inner_score = -float("inf")
            if not round_bank.empty:
                datasets, loaders = loaders_for(data, pseudo_map=pseudo_map, tau=tau,
                                                fake_map={"train": round_bank})
                inner_epochs = cfg.block7_inner_epochs_first if inner == 1 else cfg.block7_inner_epochs_next
                em_model, hist = rc.train_classifier_em(
                    loaders["train"], loaders["validation"], device, f"E2_{inner_name}",
                    model=em_model, epochs=max(1, int(inner_epochs)),
                    learning_rate=max(lr * cfg.em_classifier_lr_factor_next, cfg.min_lr),
                    deadline_epoch=deadline_epoch,
                )
                cls_histories.append(hist.assign(em_round=em_round, stage=f"block7_{inner}"))
                inner_row, _, _, _ = rc.evaluate_model_c_on_splits(em_model, loaders, device, f"{inner_name}_eval")
                inner_score = rc.block7_classifier_loop_score(inner_row)
            improved = inner_score > best_inner + cfg.block7_inner_min_improvement
            best_inner = inner_score if improved else best_inner
            inner_no_improve = 0 if improved else inner_no_improve + 1
            inner_rows.append({"em_round": em_round, "inner": inner, "accepted_new": int(accepted["object_id"].nunique()) if not accepted.empty else 0,
                               "bank_objects": int(round_bank["object_id"].nunique()) if not round_bank.empty else 0,
                               "inner_score": inner_score, **{f"summary_{k}": v for k, v in inner_summary.items()}})
            if inner >= cfg.block7_inner_min_iters and inner_no_improve >= cfg.block7_inner_patience:
                break
        fake_bank = round_bank
        pd.DataFrame(inner_rows).to_csv(run.dir / f"v8_e2_round{em_round}_block7_inner.csv", index=False)

        # Evaluation of this round's classifier (logging only, S9).
        eval_row, threshold, calib, internal_pred = rc.evaluate_model_c_on_splits(em_model, loaders, device, round_name)
        cls_score = rc.block7_classifier_loop_score(eval_row)

        # Block 8 (S2 selection masks) using current-round Block 7 evidence.
        obj_rel, obj_audit = rc.block8_relative_object_reliability(block7_feedback, round_name)
        store, point_audit = rc.build_block8_pseudo_target_store(pseudo_map.get("train", pd.DataFrame()),
                                                                 data.train_frame, obj_rel)
        rec, dec, imp_hist, base_metrics, decision = rc.run_fix9_block8_candidates(
            rec, dec, data.mtan_loaders["train"], data.mtan_loaders["validation"], device,
            store, em_round, deadline_epoch=deadline_epoch,
        )
        imp_histories.append(imp_hist.assign(em_round=em_round))
        accepted_update = bool(decision["accepted"])
        imputer_changed = accepted_update

        classifier_improved = cls_score > best_cls_score + cfg.em_joint_min_classifier_improvement
        best_cls_score = max(best_cls_score, cls_score)
        joint_no_improve = 0 if (accepted_update or classifier_improved) else joint_no_improve + 1

        row = {
            "seed": run.seed, "em_round": em_round, "variance_threshold": var_threshold, "reliability_tau": tau,
            "train_pseudo": len(pseudo_map["train"]), "validation_pseudo": len(pseudo_map["validation"]),
            "internal_pseudo": len(pseudo_map["internal_test"]),
            "fake_bank_objects": int(fake_bank["object_id"].nunique()) if not fake_bank.empty else 0,
            "fake_reliability_mean": float(fake_bank.groupby("object_id")["fake_reliability"].mean().mean()) if not fake_bank.empty else np.nan,
            "block8_selected": decision["selected_candidate"], "block8_accepted": accepted_update,
            "block8_baseline_sel_mse": float(base_metrics["masked_mse"]),
            "block8_selected_sel_mse": float(decision["selected_metrics"]["masked_mse"]),
            "block8_aux_objects": int(len(obj_rel)), "block8_aux_points": int(len(point_audit)),
            "classifier_loop_score": cls_score, "classifier_improved": bool(classifier_improved),
            "joint_no_improve": joint_no_improve, "round_seconds": time.time() - t_round,
            **rel_stats,
            **{k: v for k, v in eval_row.items() if k.startswith(("val_", "internal_"))},
        }
        for cand in decision.get("evaluated", []):
            row[f"{cand['name']}_sel_mse"] = float(cand["metrics"]["masked_mse"])
            row[f"{cand['name']}_eligible"] = bool(cand["eligible"])
        rows.append(row)
        pd.DataFrame(rows).to_csv(run.dir / "v8_e2_rounds.csv", index=False)
        round_seconds.append(time.time() - t_round)
        save_imputer(run.dir / "imputer_I3_partial.pt", rec, dec, em_round=em_round)
        if not fake_bank.empty:
            fake_bank.to_csv(run.dir / "v8_e2_last_fake_bank.csv.gz", index=False, compression="gzip")

        if em_round >= cfg.em_min_rounds_before_stop and joint_no_improve >= cfg.em_joint_patience:
            stop_reason = f"joint_plateau_{cfg.em_joint_patience}"
            break
        if cfg.em_safety_max_rounds and em_round >= cfg.em_safety_max_rounds:
            stop_reason = "safety_max_rounds_reached"
            break

    if cls_histories:
        pd.concat(cls_histories, ignore_index=True).to_csv(run.dir / "v8_e2_classifier_history.csv", index=False)
    if imp_histories:
        pd.concat(imp_histories, ignore_index=True).to_csv(run.dir / "v8_e2_imputer_history.csv", index=False)
    # I3 = final imputer: Block 8 only accepts strict selection-MSE improvements,
    # so the last accepted state is the best by the selection metric (S2/E2).
    save_imputer(run.dir / "imputer_I3.pt", rec, dec, arm="I3", rounds=em_round, stop_reason=stop_reason)
    torch.save({"model_state_dict": rc.unwrap_model(em_model).state_dict(), "calibration": calib,
                "threshold": threshold}, run.dir / "v8_e2_loop_classifier.pt")
    if fake_bank.empty and not (run.dir / "v8_e2_last_fake_bank.csv.gz").exists():
        pd.DataFrame(columns=["object_id"]).to_csv(run.dir / "v8_e2_last_fake_bank.csv.gz", index=False, compression="gzip")
    return {"rounds": em_round, "stop_reason": stop_reason,
            "accepted_updates": int(sum(r["block8_accepted"] for r in rows))}


# ----------------------------------------------------------------------------
# E3 classification ablation
# ----------------------------------------------------------------------------
def load_fake_bank(run: SeedRun) -> pd.DataFrame:
    path = run.dir / "v8_e2_last_fake_bank.csv.gz"
    if not path.exists():
        return pd.DataFrame()
    bank = pd.read_csv(path, dtype={"object_id": str})
    return bank if len(bank) else pd.DataFrame()


def stage_e3_prepare(run: SeedRun, data: Data):
    rec, dec, _ = load_imputer(run.dir / "imputer_I3.pt", data.device)
    calibrator = fit_calibrator_for(rec, dec, data, "E3_prep")
    calibrator.to_csv(run.dir / "v8_I3_calibrator_for_pseudo.csv", index=False)
    cfg.work_dir = str(run.dir / "e3_work")
    Path(cfg.work_dir).mkdir(parents=True, exist_ok=True)
    pseudo_map, var_threshold, tau = make_pseudo_map(rec, dec, data, "E3_I3")
    for split, frame in pseudo_map.items():
        frame.to_csv(run.dir / f"v8_I3_pseudo_{split}.csv.gz", index=False, compression="gzip")
    write_json(run.dir / "v8_I3_pseudo_meta.json", {"variance_threshold": var_threshold, "reliability_tau": tau})
    return {"variance_threshold": var_threshold, "reliability_tau": tau,
            "train_pseudo": int(len(pseudo_map["train"]))}


def load_pseudo_map(run: SeedRun):
    pm = {}
    for split in ("train", "validation", "internal_test"):
        pm[split] = pd.read_csv(run.dir / f"v8_I3_pseudo_{split}.csv.gz", dtype={"object_id": str})
    meta = json.loads((run.dir / "v8_I3_pseudo_meta.json").read_text())
    return pm, meta


def variant_inputs(variant: str, pseudo_map, fake_bank):
    fake_map = {"train": fake_bank} if (fake_bank is not None and not fake_bank.empty) else None
    if variant == "K0":
        return None, None, None
    if variant == "K1":
        return pseudo_map, None, 1.0
    if variant == "K2":
        return pseudo_map, None, None
    if variant == "K3":
        return pseudo_map, fake_map, None
    if variant == "K4":
        return None, fake_map, None
    raise ValueError(variant)


def stage_e3_variant(run: SeedRun, data: Data, variant: str, cls_seed: int, deadline_epoch):
    pseudo_map, meta = load_pseudo_map(run)
    fake_bank = load_fake_bank(run)
    pm, fm, override = variant_inputs(variant, pseudo_map, fake_bank)
    if variant in ("K3", "K4") and fm is None:
        return {"_status": "ok", "note": "no accepted Block-7 fakes in E2 -> variant identical to "
                + ("K2" if variant == "K3" else "K0") + "; not trained"}
    cfg.work_dir = str(run.dir / "e3_work")
    datasets, loaders = loaders_for(data, pseudo_map=pm, fake_map=fm, tau=meta["reliability_tau"],
                                    pseudo_override=override)
    rc.seed_everything(1000 * run.seed + int(cls_seed))
    old_patience = cfg.classifier_patience
    cfg.classifier_patience = int(DRV["e3_patience"])
    try:
        model, hist = rc.train_classifier_em(
            loaders["train"], loaders["validation"], data.device, f"E3_{variant}_cs{cls_seed}",
            model=None, epochs=int(DRV["e3_epochs"]), learning_rate=cfg.classifier_lr,
            deadline_epoch=deadline_epoch,
        )
    finally:
        cfg.classifier_patience = old_patience
    tag = f"{variant}_cs{cls_seed}"
    hist.to_csv(run.dir / f"v8_e3_{tag}_history.csv", index=False)
    row, threshold, calib, int_pred, val_pred = rc.evaluate_model_c_on_splits(
        model, loaders, data.device, f"E3_{tag}", return_val_predictions=True
    )
    preds = pd.concat([val_pred.assign(split="validation"), int_pred.assign(split="internal_test")],
                      ignore_index=True)
    preds["threshold"] = threshold
    preds["variant"], preds["imputer_seed"], preds["classifier_seed"] = variant, run.seed, cls_seed
    preds.to_csv(run.dir / f"v8_e3_{tag}_predictions.csv", index=False)
    summary = {"variant": variant, "imputer_seed": run.seed, "classifier_seed": cls_seed,
               "threshold": threshold, "epochs_trained": int(len(hist)),
               "n_fake_objects": int(fake_bank["object_id"].nunique()) if (fm is not None) else 0,
               **{k: v for k, v in row.items() if k.startswith(("val_", "internal_"))}}
    pd.DataFrame([summary]).to_csv(run.dir / f"v8_e3_{tag}_summary.csv", index=False)
    torch.save({"model_state_dict": rc.unwrap_model(model).state_dict(), "calibration": calib,
                "threshold": threshold, "variant": variant}, run.dir / f"v8_e3_{tag}_model.pt")
    stopped = bool(hist.get("stopped_by_deadline", pd.Series([False])).any())
    return {"internal_pr_auc": float(row.get("internal_pr_auc", np.nan)), "stopped_by_deadline": stopped}


# ----------------------------------------------------------------------------
# E4 official test export
# ----------------------------------------------------------------------------
def stage_e4_export(run: SeedRun, data: Data):
    device = data.device
    rec, dec, _ = load_imputer(run.dir / "imputer_I3.pt", device)
    calibrator = pd.read_csv(run.dir / "v8_I3_calibrator_for_pseudo.csv")
    rc.set_current_calibrator(calibrator)
    pseudo_map, meta = load_pseudo_map(run)
    test_pseudo = rc.generate_pseudo_points(rec, dec, data.test_frame, data.test_objects, device,
                                            "pseudo official test", mc_tag="pseudo:test")
    if not test_pseudo.empty and np.isfinite(meta["variance_threshold"]):
        test_pseudo = test_pseudo[test_pseudo["pred_var"] <= meta["variance_threshold"]].copy()
    test_pseudo.to_csv(run.dir / "v8_test_pseudo_points.csv.gz", index=False, compression="gzip")
    test_dataset = rc.ReliabilitySequenceDataset(
        data.test_frame, data.test_log, data.test_objects, data.global_stats,
        pseudo_frame=test_pseudo, reliability_var_tau=meta["reliability_tau"],
    )
    test_loader = rc.make_classifier_loader(test_dataset, shuffle=False)
    fake_bank = load_fake_bank(run)
    variant = "K3" if not fake_bank.empty else "K2"
    fm = {"train": fake_bank} if variant == "K3" else None
    _, loaders = loaders_for(data, pseudo_map=pseudo_map, fake_map=fm, tau=meta["reliability_tau"])
    val_probs, test_probs, used = [], [], []
    for cs in DRV["e3_classifier_seeds"]:
        path = run.dir / f"v8_e3_{variant}_cs{cs}_model.pt"
        if not path.exists():
            continue
        ckpt = torch.load(path, map_location=device, weights_only=False)
        model = rc.ReliabilityModelC().to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        v = predictions_frame(model, loaders["validation"], device, ckpt["calibration"], "validation")
        t = predictions_frame(model, test_loader, device, ckpt["calibration"], "official_test")
        val_probs.append(v.set_index("object_id")["probability_tde"])
        test_probs.append(t.set_index("object_id")["probability_tde"])
        used.append(cs)
        val_labels = v.set_index("object_id")["target"]
    if not used:
        return {"_status": "skipped_no_models"}
    val_mean = pd.concat(val_probs, axis=1).mean(axis=1)
    test_mean = pd.concat(test_probs, axis=1).mean(axis=1)
    threshold, _ = rc.choose_validation_threshold(val_labels.loc[val_mean.index].to_numpy(), val_mean.to_numpy())
    pred = pd.DataFrame({"object_id": test_mean.index, "probability_tde": test_mean.to_numpy()})
    pred["prediction"] = (pred["probability_tde"] >= threshold).astype(int)
    pred["threshold"] = threshold
    pred.to_csv(run.dir / "v8_test_predictions.csv", index=False)
    sub = data.sample_submission[["object_id"]].merge(pred[["object_id", "prediction"]], on="object_id", how="left")
    sub["prediction"] = sub["prediction"].fillna(0).astype(int)
    sub.to_csv(run.dir / "submission_v8.csv", index=False)
    return {"variant": variant, "classifier_seeds": used, "threshold": float(threshold),
            "positive_rate": float(pred["prediction"].mean()), "test_pseudo": int(len(test_pseudo))}


# ----------------------------------------------------------------------------
# Baselines (CPU)
# ----------------------------------------------------------------------------
def stage_baselines(out_root: Path, deadline_epoch):
    import rapo_baselines as rb

    bdir = Path(out_root) / "baselines"
    bdir.mkdir(parents=True, exist_ok=True)
    marker = bdir / "_done_baselines.json"
    if marker.exists():
        log("baselines already done")
        return
    data = Data(torch.device("cpu"))
    rows = []
    # S2: baseline calibrators are fit on the validation SELECTION mask, like the mTAN arms.
    sel = rb.imputation_baselines(data.train_frame, data.split_map["validation"], "validation",
                                  cfg.selection_mask_seeds[0], "gap_stratified",
                                  data.train_frame, data.split_map["train"])
    calibrators = {name: rc.fit_imputation_uncertainty_calibrator(df) for name, df in sel.items()}
    for name, cal_df in calibrators.items():
        cal_df.to_csv(bdir / f"v8_{name}_calibrator.csv", index=False)
    for strategy in STRATEGIES:
        for split in ("validation", "internal_test"):
            res = rb.imputation_baselines(data.train_frame, data.split_map[split], split,
                                          cfg.eval_mask_seed, strategy,
                                          data.train_frame, data.split_map["train"])
            for name, raw in res.items():
                cal = rc.apply_imputation_uncertainty_calibration(raw, calibrators[name])
                q_cal = rc.summarize_imputation_quality(cal, prefix="m")
                q_raw = rc.summarize_imputation_quality(raw, prefix="m")
                row = {"arm": name, "split": split, "strategy": strategy}
                row.update({f"cal_{k[2:]}": v for k, v in q_cal.items()})
                row.update({f"raw_{k[2:]}": v for k, v in q_raw.items()})
                rows.append(row)
                cal.to_csv(bdir / f"v8_{name}_{split}_{strategy}_holdout_points.csv.gz", index=False, compression="gzip")
            pd.DataFrame(rows).to_csv(bdir / "v8_baselines_imputation_summary.csv", index=False)
    res = rb.classification_gbm_baseline(data.train_log, data.train_frame, data.split_map,
                                         global_cols=tuple(cfg.global_feature_columns), seed=0)
    preds = pd.concat([
        res[split].rename(columns={"label": "target", "probability": "probability_tde"}).assign(split=split)
        for split in ("validation", "internal_test")
    ], ignore_index=True)
    preds["threshold"] = float(res["threshold"])
    preds.to_csv(bdir / "v8_gbm_predictions.csv", index=False)
    pd.DataFrame([{"split": k, **v} for k, v in res["metrics"].items()]).assign(
        threshold=res["threshold"], wall_time_s=res["wall_time_s"]).to_csv(bdir / "v8_gbm_summary.csv", index=False)
    write_json(marker, {"time": time.time()})


# ----------------------------------------------------------------------------
# Worker / launcher
# ----------------------------------------------------------------------------
def worker(out_root: Path, seeds, deadline_epoch):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log("worker seeds", seeds, "device", device, "| code", code_hash())
    deadline = Deadline(deadline_epoch)
    data = Data(device, need_test=int(DRV["e4_seed"]) in seeds)
    for i, seed in enumerate(seeds):
        run = SeedRun(out_root, seed)
        cfg.seed = int(seed)
        cfg.work_dir = str(run.dir / "work")
        Path(cfg.work_dir).mkdir(parents=True, exist_ok=True)
        write_json(run.dir / "run_config.json", {"cfg": cfg_dict(), "driver": DRV, "code_hash": code_hash(),
                                                 "driver_version": DRIVER_VERSION, "core_version": rc.NOTEBOOK_VERSION})
        # Seeds listed later on the same GPU (e.g. resuming an unfinished seed of a
        # previous session) get whatever time is left; stage caps are fractions of it.
        seed_deadline = deadline
        run.status(seed=seed, state="started", deadline=seed_deadline.epoch)

        run_stage(run, "E1_pretrain", stage_pretrain, run, data, seed_deadline.sub(0.30))
        if not run.done("E1_pretrain"):
            continue
        run_stage(run, "E1_eval_I0", stage_eval_arm, run, data, "I0", "I0")
        run_stage(run, "E1_eval_I1", stage_eval_arm, run, data, "I1", "I1")
        run_stage(run, "E1_c1_I0", c1_only_loop, run, data, "I0", seed_deadline.sub(0.07))
        run_stage(run, "E1_c1_I1", c1_only_loop, run, data, "I1", seed_deadline.sub(0.08))
        if run.done("E1_c1_I0"):
            run_stage(run, "E1_eval_I0C1", stage_eval_arm, run, data, "I0C1", "I0+C1")
        if run.done("E1_c1_I1"):
            run_stage(run, "E1_eval_I1C1", stage_eval_arm, run, data, "I1C1", "I1+C1")
        run_stage(run, "E2_full_loop", stage_full_loop, run, data, seed_deadline.sub(0.60))
        if not run.done("E2_full_loop"):
            continue
        run_stage(run, "E1_eval_I3", stage_eval_arm, run, data, "I3", "I3")
        run_stage(run, "E3_prepare", stage_e3_prepare, run, data)
        if not run.done("E3_prepare"):
            continue
        jobs = [(v, cs) for cs in DRV["e3_classifier_seeds"] for v in DRV["e3_variants"]]
        e3_seconds = []
        for variant, cs in jobs:
            stage = f"E3_{variant}_cs{cs}"
            if run.done(stage):
                continue
            est = np.mean(e3_seconds) if e3_seconds else 0.0
            if math.isfinite(seed_deadline.epoch) and time.time() + est > seed_deadline.epoch:
                run.timing(stage, 0.0, "skipped_time_budget")
                continue
            t0 = time.time()
            run_stage(run, stage, stage_e3_variant, run, data, variant, cs, seed_deadline.epoch)
            e3_seconds.append(time.time() - t0)
        if int(seed) == int(DRV["e4_seed"]):
            run_stage(run, "E4_export", stage_e4_export, run, data)
        run.status(state="finished")


def copy_previous_outputs(out_root: Path):
    """S13 resume: copy seed folders found under /kaggle/input/** that are not yet in out_root."""
    out_root.mkdir(parents=True, exist_ok=True)
    found = []
    for marker in glob.glob("/kaggle/input/**/seed_*/run_config.json", recursive=True):
        src = Path(marker).parent
        dst = out_root / src.name
        if dst.exists():
            continue
        shutil.copytree(src, dst)
        found.append(str(src))
    for marker in glob.glob("/kaggle/input/**/baselines/_done_baselines.json", recursive=True):
        src = Path(marker).parent
        dst = out_root / "baselines"
        if not dst.exists():
            shutil.copytree(src, dst)
            found.append(str(src))
    if found:
        log("resumed from previous outputs:", found)
    return found


def launch(args):
    out_root = Path(args.out)
    copy_previous_outputs(out_root)
    deadline_epoch = time.time() + float(args.hours) * 3600.0
    n_gpu = torch.cuda.device_count()
    log("GPUs visible:", n_gpu)
    plans = []
    if args.gpu0_seeds:
        plans.append(("0", args.gpu0_seeds))
    if args.gpu1_seeds:
        if n_gpu >= 2:
            plans.append(("1", args.gpu1_seeds))
        elif plans:
            plans[0] = (plans[0][0], plans[0][1] + "," + args.gpu1_seeds)
        else:
            plans.append(("0", args.gpu1_seeds))
    procs = []
    base = [sys.executable, str(Path(__file__).resolve()), "--profile", args.profile, "--out", str(out_root),
            "--deadline-epoch", str(deadline_epoch)]
    for gpu, seeds in plans:
        env = dict(os.environ)
        if n_gpu:
            env["CUDA_VISIBLE_DEVICES"] = gpu
        logf = open(out_root / f"worker_gpu{gpu}.log", "a")
        procs.append(subprocess.Popen(base + ["worker", "--seeds", seeds], env=env, stdout=logf, stderr=subprocess.STDOUT))
        log(f"started worker on GPU {gpu} for seeds {seeds}")
    if not args.no_baselines:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        logf = open(out_root / "worker_baselines.log", "a")
        procs.append(subprocess.Popen(base + ["baselines"], env=env, stdout=logf, stderr=subprocess.STDOUT))
        log("started CPU baselines worker")
    last = 0.0
    while any(p.poll() is None for p in procs):
        time.sleep(30)
        if time.time() - last > 600:
            last = time.time()
            for status in sorted(out_root.glob("seed_*/status.json")):
                log(status.parent.name, status.read_text().replace("\n", " ")[:300])
    codes = [p.returncode for p in procs]
    log("workers finished with exit codes", codes)
    return codes


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="full", choices=["full", "smoke"])
    parser.add_argument("--out", default="/kaggle/working/rapo_v8_outputs")
    parser.add_argument("--deadline-epoch", type=float, default=None)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("launch")
    p.add_argument("--gpu0-seeds", default="0")
    p.add_argument("--gpu1-seeds", default="1")
    p.add_argument("--hours", type=float, default=11.0)
    p.add_argument("--no-baselines", action="store_true")
    p = sub.add_parser("worker")
    p.add_argument("--seeds", required=True)
    sub.add_parser("baselines")
    p = sub.add_parser("export")
    p.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    setup_profile(args.profile)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    if args.cmd == "launch":
        return launch(args)
    if args.cmd == "worker":
        seeds = [int(s) for s in args.seeds.split(",") if s.strip() != ""]
        return worker(out_root, seeds, args.deadline_epoch)
    if args.cmd == "baselines":
        return stage_baselines(out_root, args.deadline_epoch)
    if args.cmd == "export":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        data = Data(device, need_test=True)
        run = SeedRun(out_root, args.seed)
        return run_stage(run, "E4_export", stage_e4_export, run, data)


if __name__ == "__main__":
    main()
