"""Hybrid (real + pseudo + fake) sequence dataset and loaders for the classifier."""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from rapo_its.config import BAND2IDX, cfg, DIM, FEAT_DIM, get_global_dim
from rapo_its.imputation.pseudo_points import compute_pseudo_reliability, resolve_reliability_var_tau


class ReliabilitySequenceDataset(Dataset):
    def __init__(
        self,
        real_frame,
        log_frame,
        object_ids,
        global_stats,
        pseudo_frame=None,
        object_confidence=None,
        fake_frame=None,
        reliability_var_tau=None,
        pseudo_reliability_override=None,
        include_pseudo=True,
    ):
        """v8-S4: ``reliability_var_tau`` (None -> cfg.reliability_var_tau; the
        driver/build_classifier_datasets pass the train-median tau),
        ``pseudo_reliability_override`` (float, K1 arm: 1.0), ``include_pseudo``.
        v8-S7: fakes are presented like real objects; their reliability is
        returned as ``sample_weight`` (cfg.block7_fake_reliability_as_loss_weight).
        """
        self.reliability_var_tau = float(
            cfg.reliability_var_tau if reliability_var_tau is None else reliability_var_tau
        )
        self.pseudo_reliability_override = (
            None if pseudo_reliability_override is None else float(pseudo_reliability_override)
        )
        self.include_pseudo = bool(include_pseudo)
        if not self.include_pseudo:
            pseudo_frame = None
        wanted = set(map(str, object_ids))
        self.real_groups = {
            oid: group.sort_values("mjd").reset_index(drop=True)
            for oid, group in real_frame[
                real_frame["object_id"].isin(wanted)
            ].groupby("object_id", sort=False)
        }
        self.pseudo_groups = {}
        if pseudo_frame is not None and not pseudo_frame.empty:
            self.pseudo_groups = {
                oid: group.sort_values("mjd").reset_index(drop=True)
                for oid, group in pseudo_frame[
                    pseudo_frame["object_id"].isin(wanted)
                ].groupby("object_id", sort=False)
            }

        self.fake_groups = {}
        self.fake_meta = {}
        if fake_frame is not None and not fake_frame.empty:
            fake_work = fake_frame.copy()
            fake_work["object_id"] = fake_work["object_id"].astype(str)
            self.fake_groups = {
                oid: group.sort_values("mjd").reset_index(drop=True)
                for oid, group in fake_work.groupby("object_id", sort=False)
            }
            for oid, group in fake_work.groupby("object_id", sort=False):
                first = group.iloc[0]
                meta = {
                    "target": int(first.get("target", -1)),
                    "fake_reliability": float(
                        group.get("fake_reliability", pd.Series([cfg.fake_reliability_floor])).mean()
                    ),
                }
                for column in cfg.fake_metadata_columns:
                    meta[column] = first.get(column, np.nan)
                self.fake_meta[str(oid)] = meta

        self.log = log_frame.set_index("object_id")
        self.real_objects = [
            str(oid) for oid in object_ids if str(oid) in self.real_groups
        ]
        # Fake trajectories are additional object-level training examples.
        # They are never added to validation/internal-test loaders.
        self.fake_objects = list(self.fake_groups.keys())
        self.objects = self.real_objects + self.fake_objects
        self.global_stats = global_stats
        self.object_confidence = object_confidence or {}
        self.labels = np.array(
            [self._label_for_object(oid) for oid in self.objects],
            dtype=np.int64,
        )

    def _label_for_object(self, object_id):
        if object_id in self.fake_meta:
            return int(self.fake_meta[object_id].get("target", -1))
        if object_id in self.log.index and "target" in self.log.columns:
            value = self.log.loc[object_id, "target"]
            return int(value) if pd.notna(value) else -1
        return -1

    def _metadata_for_object(self, object_id):
        if object_id in self.fake_meta:
            return self.fake_meta[object_id]
        return self.log.loc[object_id]

    def __len__(self):
        return len(self.objects)

    def __getitem__(self, index):
        object_id = self.objects[index]
        is_fake_object = object_id in self.fake_groups
        fake_as_real = bool(is_fake_object and cfg.block7_fake_reliability_as_loss_weight)
        if fake_as_real:
            # v8-S7.1: present fakes exactly like real objects.
            rows = self.fake_groups[object_id].copy()
            rows["mask"] = 1.0
            rows["fake_flag"] = 0.0
            rows["pred_var"] = 0.0
            rows["gap_l"] = 0.0
            rows["gap_r"] = 0.0
        elif is_fake_object:
            rows = self.fake_groups[object_id].copy()
            rows["mask"] = 0.0
            rows["fake_flag"] = 1.0
            rows["pred_var"] = rows.get("pred_var", 0.0)
            rows["gap_l"] = rows.get("gap_l", 0.0)
            rows["gap_r"] = rows.get("gap_r", 0.0)
        else:
            real = self.real_groups[object_id].copy()
            real["mask"] = 1.0
            real["fake_flag"] = 0.0
            real["pred_var"] = 0.0
            real["gap_l"] = 0.0
            real["gap_r"] = 0.0
            pseudo = self.pseudo_groups.get(object_id)
            if pseudo is not None:
                pseudo = pseudo.copy()
                pseudo["fake_flag"] = 0.0
                rows = pd.concat([real, pseudo], ignore_index=True, sort=False)
            else:
                rows = real
        rows = rows.sort_values(["mjd", "passband"]).reset_index(drop=True)

        if len(rows) > cfg.classifier_max_seq_len:
            keep = np.linspace(
                0, len(rows) - 1, cfg.classifier_max_seq_len
            ).round().astype(int)
            rows = rows.iloc[keep].reset_index(drop=True)

        mjd = rows["mjd"].to_numpy(np.float32)
        t0 = float(mjd.min())
        span = max(float(mjd.max() - t0), 1.0)
        time_norm = ((mjd - t0) / span).astype(np.float32)
        dt_norm = np.diff(time_norm, prepend=time_norm[0]).astype(np.float32)
        band_idx = rows["passband"].map(BAND2IDX).fillna(0).to_numpy(np.int64)
        band_onehot = np.eye(DIM, dtype=np.float32)[band_idx]
        real_mask = rows["mask"].fillna(1.0).to_numpy(np.float32)
        fake_flag = rows["fake_flag"].fillna(0.0).to_numpy(np.float32)
        pred_var = rows["pred_var"].fillna(0.0).to_numpy(np.float32)
        gap_l = rows["gap_l"].fillna(0.0).to_numpy(np.float32)
        gap_r = rows["gap_r"].fillna(0.0).to_numpy(np.float32)
        min_gap = np.minimum(gap_l, gap_r)
        reliability = np.ones(len(rows), dtype=np.float32)
        sample_weight = 1.0  # v8-S7.1: object loss weight (1 for real objects)
        if is_fake_object:
            fake_reliability = float(
                rows.get("fake_reliability", pd.Series([cfg.fake_reliability_floor])).mean()
            )
            fake_reliability = float(np.clip(
                fake_reliability,
                cfg.fake_reliability_floor,
                cfg.fake_reliability_cap,
            ))
            if fake_as_real:
                sample_weight = fake_reliability  # v8-S7.1: inputs keep reliability 1
            else:
                reliability[:] = fake_reliability
        else:
            pseudo_index = real_mask < 0.5
            confidence = float(self.object_confidence.get(object_id, 1.0))
            if np.any(pseudo_index):
                # Critical guardrail: pseudo-points are never allowed to behave like
                # ground-truth observations. Even a low-variance generated point is
                # capped below real data reliability.
                # v8-S4: formula in compute_pseudo_reliability (fix9_min_cap = fix9).
                reliability[pseudo_index] = compute_pseudo_reliability(
                    pred_var[pseudo_index],
                    min_gap[pseudo_index],
                    var_tau=self.reliability_var_tau,
                    confidence=confidence,
                    override=self.pseudo_reliability_override,
                )
        reliability = np.clip(
            reliability, cfg.reliability_floor, 1.0
        ).astype(np.float32)
        flux_error = rows["flux_err_norm"].fillna(0.0).to_numpy(np.float32)
        features = np.concatenate(
            [
                rows["flux_norm"].to_numpy(np.float32)[:, None],
                flux_error[:, None],
                band_onehot,
                real_mask[:, None],
                fake_flag[:, None],
                pred_var[:, None],
                time_norm[:, None],
                dt_norm[:, None],
                (gap_l / cfg.max_gap_days)[:, None],
                (gap_r / cfg.max_gap_days)[:, None],
                reliability[:, None],
            ],
            axis=1,
        )
        log_row = self._metadata_for_object(object_id)
        global_features = []
        for column in tuple(cfg.global_feature_columns):  # v8-S8
            mean, std = self.global_stats.get(column, (0.0, 1.0))
            if isinstance(log_row, dict):
                raw_value = log_row.get(column, np.nan)
            else:
                raw_value = log_row.get(column, np.nan)
            value = pd.to_numeric(raw_value, errors="coerce")
            value = mean if pd.isna(value) else float(value)
            global_features.append((value - mean) / std)
        label = self._label_for_object(object_id)
        return {
            "features": torch.from_numpy(features),
            "reliability": torch.from_numpy(reliability),
            "global_features": torch.tensor(
                global_features, dtype=torch.float32
            ),
            "label": torch.tensor(label, dtype=torch.long),
            "object_id": object_id,
            "sample_weight": torch.tensor(sample_weight, dtype=torch.float32),  # v8-S7.1
            "is_fake": torch.tensor(bool(is_fake_object)),  # v8-S7.1
        }


def collate_classifier(batch):
    batch_size = len(batch)
    max_length = max(item["features"].shape[0] for item in batch)
    features = torch.zeros(batch_size, max_length, FEAT_DIM)
    reliability = torch.zeros(batch_size, max_length)
    padding_mask = torch.ones(batch_size, max_length, dtype=torch.bool)
    # v8-S8: global dim from the items (len(cfg.global_feature_columns)).
    global_dim = int(batch[0]["global_features"].shape[0]) if batch else get_global_dim()
    global_features = torch.zeros(batch_size, global_dim)
    labels = torch.full((batch_size,), -1, dtype=torch.long)
    sample_weight = torch.ones(batch_size, dtype=torch.float32)  # v8-S7.1
    is_fake = torch.zeros(batch_size, dtype=torch.bool)  # v8-S7.1
    object_ids = []
    for index, item in enumerate(batch):
        length = item["features"].shape[0]
        features[index, :length] = item["features"]
        reliability[index, :length] = item["reliability"]
        padding_mask[index, :length] = False
        global_features[index] = item["global_features"]
        labels[index] = item["label"]
        if "sample_weight" in item:
            sample_weight[index] = item["sample_weight"]
        if "is_fake" in item:
            is_fake[index] = item["is_fake"]
        object_ids.append(item["object_id"])
    return {
        "features": features,
        "reliability": reliability,
        "padding_mask": padding_mask,
        "global_features": global_features,
        "labels": labels,
        "object_ids": object_ids,
        "sample_weight": sample_weight,
        "is_fake": is_fake,
    }


def make_classifier_loader(dataset, shuffle, balanced=False):
    sampler = None
    if balanced:
        counts = np.bincount(dataset.labels, minlength=2)
        weights = 1.0 / np.maximum(counts, 1)
        sample_weights = weights[dataset.labels]
        sampler = WeightedRandomSampler(
            sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
        )
        shuffle = False
    return DataLoader(
        dataset,
        batch_size=cfg.classifier_batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=cfg.num_workers,
        collate_fn=collate_classifier,
        pin_memory=torch.cuda.is_available(),
    )


def move_classifier_batch(batch, device):
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def build_classifier_datasets(
    train_frame,
    log_frame,
    split_map,
    global_stats,
    pseudo_map=None,
    confidence_map=None,
    fake_map=None,
    reliability_var_tau=None,
    pseudo_reliability_override=None,
    include_pseudo=True,
):
    """v8-S4: tau_v = ``reliability_var_tau`` if given, else (train_median mode)
    the median pred_var of pseudo_map["train"], else cfg.reliability_var_tau.
    The SAME tau is used for every split; it is exposed as
    ``datasets[split].reliability_var_tau`` so the driver can reuse it for the
    official test set. ``pseudo_reliability_override`` (K1: 1.0) and
    ``include_pseudo`` are forwarded to every split.
    """
    pseudo_map = pseudo_map or {}
    fake_map = fake_map or {}
    if include_pseudo:
        reliability_var_tau = resolve_reliability_var_tau(
            reliability_var_tau, pseudo_map.get("train")
        )
    elif reliability_var_tau is None:
        reliability_var_tau = float(cfg.reliability_var_tau)
    datasets = {}
    for split_name, object_ids in split_map.items():
        # Fake trajectories are synthetic object-level examples for classifier
        # training only. Validation/internal-test remain real+pseudo so metrics
        # are measured on genuine objects.
        fake_frame = fake_map.get(split_name) if split_name == "train" else None
        datasets[split_name] = ReliabilitySequenceDataset(
            train_frame,
            log_frame,
            object_ids,
            global_stats,
            pseudo_frame=pseudo_map.get(split_name),
            object_confidence=(
                confidence_map if split_name == "train" else None
            ),
            fake_frame=fake_frame,
            reliability_var_tau=reliability_var_tau,
            pseudo_reliability_override=pseudo_reliability_override,
            include_pseudo=include_pseudo,
        )
    return datasets


def build_loaders_for_model_c(
    train_frame,
    train_log,
    split_map,
    global_stats,
    pseudo_map=None,
    confidence_map=None,
    fake_map=None,
    reliability_var_tau=None,
    pseudo_reliability_override=None,
    include_pseudo=True,
):
    """v8-S4: extra kwargs are forwarded to build_classifier_datasets."""
    datasets = build_classifier_datasets(
        train_frame,
        train_log,
        split_map,
        global_stats,
        pseudo_map=pseudo_map,
        confidence_map=confidence_map,
        fake_map=fake_map,
        reliability_var_tau=reliability_var_tau,
        pseudo_reliability_override=pseudo_reliability_override,
        include_pseudo=include_pseudo,
    )
    loaders = {
        "train": make_classifier_loader(
            datasets["train"], shuffle=True, balanced=True
        ),
        "validation": make_classifier_loader(
            datasets["validation"], shuffle=False
        ),
        "internal_test": make_classifier_loader(
            datasets["internal_test"], shuffle=False
        ),
    }
    return datasets, loaders
