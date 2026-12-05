"""Per-object dataset and loader for the mTAN imputer."""

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from rapo_its.config import BAND2IDX, cfg, DIM
from rapo_its.state import OBJECT_SPAN_DAYS


class MallornMTANDataset(Dataset):
    """Adapter only: Mallorn rows -> original mTAN [values, masks, time]."""

    def __init__(self, frame, object_ids):
        wanted = set(map(str, object_ids))
        frame = frame[frame["object_id"].isin(wanted)].copy()
        self.groups = {
            object_id: group.sort_values("mjd").reset_index(drop=True)
            for object_id, group in frame.groupby("object_id", sort=False)
        }
        self.objects = [
            str(object_id) for object_id in object_ids
            if str(object_id) in self.groups
        ]
        self.retained_observations = sum(
            min(len(self.groups[object_id]), cfg.max_seq_len)
            for object_id in self.objects
        )
        # v8-S6: span in days per object (linspace subsampling keeps both endpoints,
        # so the span of the encoded sequence equals the span of the full group).
        for object_id in self.objects:
            mjd = self.groups[object_id]["mjd"].to_numpy(np.float64)
            OBJECT_SPAN_DAYS[object_id] = max(float(mjd.max() - mjd.min()), 1.0)

    def __len__(self):
        return len(self.objects)

    def __getitem__(self, index):
        object_id = self.objects[index]
        rows = self.groups[object_id]
        if len(rows) > cfg.max_seq_len:
            indices = np.linspace(
                0, len(rows) - 1, cfg.max_seq_len
            ).round().astype(int)
            rows = rows.iloc[indices].reset_index(drop=True)

        mjd = rows["mjd"].to_numpy(np.float32)
        t0 = float(mjd.min())
        span = max(float(mjd.max() - t0), 1.0)
        times = ((mjd - t0) / span).astype(np.float32)
        band_indices = rows["passband"].map(BAND2IDX).to_numpy(np.int64)
        flux = rows["flux_norm"].to_numpy(np.float32)

        values = np.zeros((len(rows), DIM), dtype=np.float32)
        masks = np.zeros((len(rows), DIM), dtype=np.float32)
        values[np.arange(len(rows)), band_indices] = flux
        masks[np.arange(len(rows)), band_indices] = 1.0
        return {
            "object_id": object_id,
            "values": torch.from_numpy(values),
            "masks": torch.from_numpy(masks),
            "times": torch.from_numpy(times),
        }


def collate_mtan(batch):
    batch_size = len(batch)
    max_time = max(item["times"].shape[0] for item in batch)
    tensor = torch.zeros(batch_size, max_time, 2 * DIM + 1)
    object_ids = []
    for index, item in enumerate(batch):
        length = item["times"].shape[0]
        tensor[index, :length, :DIM] = item["values"]
        tensor[index, :length, DIM:2 * DIM] = item["masks"]
        tensor[index, :length, -1] = item["times"]
        object_ids.append(item["object_id"])
    return tensor, object_ids


def make_loader(dataset, shuffle):
    return DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        num_workers=cfg.num_workers,
        collate_fn=collate_mtan,
        pin_memory=torch.cuda.is_available(),
    )
