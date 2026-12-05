"""Fixed holdout masks (gap-stratified, random, pseudo-regime) and the mask seeds used
for model selection."""

import zlib

import numpy as np
import torch

from rapo_its.config import cfg, DIM, HOLDOUT_STRATEGIES
from rapo_its.state import OBJECT_SPAN_DAYS


def _object_span_days(object_id, index, span_days):
    """v8-S6: span lookup from an explicit argument or the OBJECT_SPAN_DAYS registry."""
    if span_days is not None:
        if isinstance(span_days, dict):
            value = span_days.get(str(object_id))
        else:
            value = span_days[index]
        if value is not None:
            return max(float(value), 1.0)
    value = OBJECT_SPAN_DAYS.get(str(object_id))
    if value is None:
        raise KeyError(
            f"pseudo_regime holdout needs the span (days) of object {object_id!r}: "
            "build the loader from MallornMTANDataset, call register_object_spans(frame), "
            "or pass span_days=..."
        )
    return float(value)


def _pseudo_regime_choice(positions, sample_times, span, rng):
    """v8-S6: hide ~eval_mask_fraction of the eligible points of one band.

    Eligible = interior real points whose previous and next same-band real
    observations span G = t_next - t_prev in [min_gap_days, max_gap_days]
    (inclusive, as in generate_pseudo_points). Never two consecutive points of
    the band are hidden, so G is always measured between real context points.
    """
    eligible_local = []
    for local_idx in range(1, len(positions) - 1):
        gap_days = float(
            sample_times[positions[local_idx + 1]] - sample_times[positions[local_idx - 1]]
        ) * span
        if cfg.min_gap_days <= gap_days <= cfg.max_gap_days:
            eligible_local.append(local_idx)
    if not eligible_local:
        return np.zeros(0, dtype=np.int64)
    n_target = max(1, int(round(len(eligible_local) * cfg.eval_mask_fraction)))
    chosen_local = set()
    for local_idx in rng.permutation(np.asarray(eligible_local, dtype=np.int64)):
        local_idx = int(local_idx)
        if (local_idx - 1) in chosen_local or (local_idx + 1) in chosen_local:
            continue
        chosen_local.add(local_idx)
        if len(chosen_local) >= n_target:
            break
    return np.asarray([positions[i] for i in sorted(chosen_local)], dtype=np.int64)


def make_fixed_interpolation_mask(batch, object_ids, seed_base=None, strategy=None, span_days=None):
    """Create a deterministic, gap-stratified real-observation holdout mask.

    ``seed_base`` lets Fix9 use independent fixed masks for Block 8 training and
    multi-mask validation without changing the scientific evaluation mask.

    v8-S6: ``strategy`` None -> cfg.eval_holdout_strategy; one of
    "gap_stratified" (fix9), "random" (fix9), "pseudo_regime" (v8). The
    per-object RNG seeding is the fix9 one for all strategies. pseudo_regime
    needs the object span in days (``span_days`` list aligned with object_ids /
    dict, else the OBJECT_SPAN_DAYS registry filled by MallornMTANDataset).
    """
    strategy = str(cfg.eval_holdout_strategy if strategy is None else strategy)
    if strategy not in HOLDOUT_STRATEGIES:
        raise ValueError(f"unknown holdout strategy {strategy!r}; expected {HOLDOUT_STRATEGIES}")
    observed_mask = batch[:, :, DIM:2 * DIM]
    times_np = batch[:, :, -1].detach().cpu().numpy()
    holdout_mask = torch.zeros_like(observed_mask)
    gap_bins = np.asarray(cfg.eval_gap_bins_norm[1:-1], dtype=np.float32)
    seed_base = int(cfg.eval_mask_seed if seed_base is None else seed_base)

    for sample_index, object_id in enumerate(object_ids):
        rng_seed = (
            seed_base + zlib.crc32(str(object_id).encode("utf-8"))
        ) % (2**32)
        rng = np.random.default_rng(rng_seed)
        sample_times = times_np[sample_index]
        span = (
            _object_span_days(object_id, sample_index, span_days)
            if strategy == "pseudo_regime" else None
        )

        for band_index in range(DIM):
            positions = torch.where(
                observed_mask[sample_index, :, band_index] > 0
            )[0].cpu().numpy()
            eligible = positions[1:-1]
            if len(eligible) == 0:
                continue

            if strategy == "pseudo_regime":  # v8-S6
                chosen = _pseudo_regime_choice(positions, sample_times, span, rng)
                if len(chosen):
                    holdout_mask[sample_index, chosen, band_index] = 1.0
                continue

            n_holdout = min(
                max(1, int(round(len(positions) * cfg.eval_mask_fraction))),
                len(eligible),
            )

            if strategy != "gap_stratified" or len(eligible) <= 2:
                chosen = rng.choice(eligible, size=n_holdout, replace=False)
            else:
                candidates = []
                for pos in eligible:
                    local_idx = int(np.where(positions == pos)[0][0])
                    left_pos = positions[local_idx - 1]
                    right_pos = positions[local_idx + 1]
                    gap_l = float(sample_times[pos] - sample_times[left_pos])
                    gap_r = float(sample_times[right_pos] - sample_times[pos])
                    gap_total = gap_l + gap_r
                    bin_id = int(np.digitize(gap_total, gap_bins, right=False))
                    candidates.append((int(pos), bin_id, gap_total))

                groups = {}
                for pos, bin_id, gap_total in candidates:
                    groups.setdefault(bin_id, []).append((pos, gap_total))

                ordered_bins = sorted(groups.keys())
                chosen_list = []
                if n_holdout < len(ordered_bins):
                    selected_bin_indices = np.linspace(
                        0, len(ordered_bins) - 1, n_holdout
                    ).round().astype(int)
                    selected_bins = [ordered_bins[i] for i in selected_bin_indices]
                    for bin_id in selected_bins:
                        pos = int(rng.choice([p for p, _ in groups[bin_id]]))
                        chosen_list.append(pos)
                else:
                    for bin_id in ordered_bins:
                        pos = int(rng.choice([p for p, _ in groups[bin_id]]))
                        chosen_list.append(pos)
                    remaining = [p for p, _, _ in candidates if p not in set(chosen_list)]
                    if len(chosen_list) < n_holdout and remaining:
                        extra = rng.choice(
                            remaining,
                            size=min(n_holdout - len(chosen_list), len(remaining)),
                            replace=False,
                        )
                        chosen_list.extend([int(x) for x in extra])
                chosen = np.asarray(chosen_list[:n_holdout], dtype=np.int64)

            holdout_mask[sample_index, chosen, band_index] = 1.0
    return holdout_mask


def block8_validation_mask_seeds():
    """v8-S2: validation masks for Block 8 acceptance (selection masks in v8)."""
    if cfg.block8_use_selection_masks:
        return tuple(int(x) for x in cfg.selection_mask_seeds)
    return tuple(int(x) for x in cfg.block8_fix9_validation_mask_seeds)


def pretrain_selection_mask_seeds():
    """v8-S2: masks used by train_imputer_phase for best-iteration selection.

    v8: cfg.selection_mask_seeds (mean MSE over masks); fix9: the single
    reporting mask cfg.eval_mask_seed.
    """
    if cfg.use_selection_masks_for_pretrain:
        return tuple(int(x) for x in cfg.selection_mask_seeds)
    return (int(cfg.eval_mask_seed),)
