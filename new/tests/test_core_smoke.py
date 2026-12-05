"""CPU smoke test for new/src/rapo_core.py (RAPO-ITS v8 core).

Plain python script (no pytest):  cd new/tests && python3 test_core_smoke.py
Uses ~40 train / 20 val / 20 internal objects drawn (stratified) from the fix9
split. Outputs (only small CSVs) go to new/tests/_smoke_out/.
"""
import os
import sys
import time
from copy import deepcopy
from pathlib import Path

os.environ.setdefault("TQDM_DISABLE", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import dataclasses  # noqa: E402

import rapo_core as rc  # noqa: E402

T_START = time.time()
cfg = rc.cfg
CHECKS = []


def check(name, condition, detail=""):
    CHECKS.append((name, bool(condition)))
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}" + (f" | {detail}" if detail else ""))
    if not condition:
        raise AssertionError(f"{name} failed: {detail}")


# ------------------------------------------------------------------
# Config for a fast CPU run
# ------------------------------------------------------------------
OUT = HERE / "_smoke_out"
OUT.mkdir(parents=True, exist_ok=True)
V8_STATE = dataclasses.asdict(cfg)
rc.apply_overrides(cfg, {
    "work_dir": str(OUT),
    "max_seq_len": 400,
    "classifier_max_seq_len": 200,
    "imputation_eval_samples": 4,
    "pseudo_mc_samples": 4,
    "mc_dropout_runs": 3,
    "fake_usefulness_mc_runs": 2,
    "classifier_epochs": 1,
    "block8_fix9_candidate_iters": 1,
    "classifier_hidden": 32,
    "classifier_layers": 1,
})
V8_STATE_FAST = dataclasses.asdict(cfg)
check("import has no side effects: CURRENT_CALIBRATOR None at start", rc.get_current_calibrator() is None)
try:
    rc.apply_overrides(cfg, {"not_a_field": 1})
    check("apply_overrides rejects unknown keys", False)
except KeyError:
    check("apply_overrides rejects unknown keys", True)

rc.seed_everything(cfg.seed)
device = torch.device("cpu")

# ------------------------------------------------------------------
# Data: stratified subset of the fix9 split
# ------------------------------------------------------------------
root = rc.resolve_root()
check("resolve_root finds local data", (root / "train_log.csv").is_file(), str(root))
train_log = pd.read_csv(root / "train_log.csv")
train_log["object_id"] = train_log["object_id"].astype(str)
split_csv = HERE.parents[1] / "main" / "code" / "output_ver7_fix9" / "ver7_fix9_official_train_object_split.csv"
split_df = pd.read_csv(split_csv)
split_df["object_id"] = split_df["object_id"].astype(str)
label_map = train_log.set_index("object_id")["target"].to_dict()
split_df["target"] = split_df["object_id"].map(label_map)
rng = np.random.default_rng(0)


def pick(split, n_total, n_pos):
    part = split_df[split_df["split"] == split]
    pos = part[part["target"] == 1]["object_id"].to_numpy()
    neg = part[part["target"] == 0]["object_id"].to_numpy()
    chosen = list(rng.choice(pos, n_pos, replace=False)) + list(rng.choice(neg, n_total - n_pos, replace=False))
    return [str(x) for x in chosen]


split_map = {
    "train": pick("train", 40, 8),
    "validation": pick("validation", 20, 4),
    "internal_test": pick("internal_test", 20, 4),
}
wanted = set().union(*map(set, split_map.values()))
t0 = time.time()
train_raw = rc.load_all_splits(root, cfg.train_file)
train_raw = train_raw[train_raw["object_id"].isin(wanted)].copy()
print(f"loaded {len(train_raw)} rows for {train_raw['object_id'].nunique()} objects in {time.time() - t0:.1f}s")
cfg.block7_minority_label = rc.infer_block7_minority_label(train_log, split_map["train"])

band_scaler = rc.fit_band_scaler(train_raw[train_raw["object_id"].isin(set(split_map["train"]))])
rc.set_band_scaler(band_scaler)
train_frame = rc.apply_band_scaler(train_raw, band_scaler)
global_stats = rc.fit_global_stats(train_log, split_map["train"])
check("S8 global stats = (Z, EBV)", list(global_stats) == ["Z", "EBV"], str(global_stats))
gs_nan = rc.fit_global_stats(train_log.assign(Z_err=np.nan), split_map["train"])
check("S8 fit_global_stats robust (missing/all-NaN columns)", all(np.isfinite(v).all() for v in map(np.array, gs_nan.values())))

train_ds = rc.MallornMTANDataset(train_frame, split_map["train"])
val_ds = rc.MallornMTANDataset(train_frame, split_map["validation"])
int_ds = rc.MallornMTANDataset(train_frame, split_map["internal_test"])
train_loader = rc.make_loader(train_ds, shuffle=True)
val_loader = rc.make_loader(val_ds, shuffle=False)
int_loader = rc.make_loader(int_ds, shuffle=False)
check("S6 span registry filled by MallornMTANDataset", all(o in rc.OBJECT_SPAN_DAYS for o in split_map["validation"]))


def build_imputer():
    reference_times = torch.linspace(0, 1, cfg.num_ref_points)
    rec = rc.enc_mtan_rnn(rc.DIM, reference_times, cfg.latent_dim, cfg.rec_hidden,
                          cfg.embed_time, cfg.enc_num_heads, cfg.learn_emb).to(device)
    dec = rc.dec_mtan_rnn(rc.DIM, reference_times, cfg.latent_dim, cfg.gen_hidden,
                          cfg.embed_time, cfg.dec_num_heads, cfg.learn_emb).to(device)
    return rec, dec


rec, dec = build_imputer()

# ------------------------------------------------------------------
# S2 / S10 / S13: pretraining with selection masks and snapshots
# ------------------------------------------------------------------
t0 = time.time()
out = rc.train_imputer_phase(
    rec, dec, train_loader, val_loader, device, "Pretrain_mTAN_imputer",
    max_iters=2, learning_rate=cfg.lr, patience=cfg.patience, snapshot_iters=(1, 5),
)
check("S10 snapshot_iters -> 6 return items", len(out) == 6)
rec, dec, pre_hist, best_val_mse, best_iter, snapshots = out
check("S10 snapshot keys", set(snapshots) == {1, 5}, str(sorted(snapshots)))
check("S10 snapshot@1 reached, best_iteration<=1", snapshots[1]["reached"] and snapshots[1]["best_iteration"] <= 1)
check("S10 snapshot@5 not reached -> final best", (not snapshots[5]["reached"]) and snapshots[5]["best_iteration"] == best_iter)
check("S2 pretrain history uses 3 selection masks", int(pre_hist["val_mask_seed_count"].iloc[-1]) == 3)
sel = rc.evaluate_selection_metrics(rec, dec, val_loader, device)
check("S2 returned best_val_mse == selection MSE of restored model",
      np.isclose(sel["masked_mse"], best_val_mse, rtol=1e-6), f"{sel['masked_mse']} vs {best_val_mse}")
check("S13 history has stopped_by_deadline", "stopped_by_deadline" in pre_hist.columns)
rec_tmp, dec_tmp = deepcopy(rec), deepcopy(dec)
out5 = rc.train_imputer_phase(rec_tmp, dec_tmp, train_loader, val_loader, device, "finetune_deadline",
                              max_iters=3, learning_rate=1e-4, deadline_epoch=0.0)
check("S10 default return arity 5", len(out5) == 5)
check("S13 train_imputer_phase deadline stops after 1 iteration",
      bool(out5[2]["stopped_by_deadline"].any()) and int(out5[2]["iteration"].max()) == 1)
print(f"pretrain section {time.time() - t0:.1f}s")

# ------------------------------------------------------------------
# S1 / S6: holdout regimes, determinism
# ------------------------------------------------------------------
t0 = time.time()
holdouts = {}
for strategy in rc.HOLDOUT_STRATEGIES:
    rng_before = torch.get_rng_state().clone()
    a = rc.evaluate_imputation_holdout_detailed(rec, dec, val_loader, device, strategy=strategy)
    b = rc.evaluate_imputation_holdout_detailed(rec, dec, val_loader, device, strategy=strategy)
    check(f"S1 holdout deterministic [{strategy}]", (not a.empty) and a.equals(b), f"n={len(a)}")
    check(f"S1 global RNG untouched [{strategy}]", torch.equal(rng_before, torch.get_rng_state()))
    check(f"S6 holdout_strategy column [{strategy}]", (a["holdout_strategy"] == strategy).all())
    holdouts[strategy] = a
fix9_cols = ["object_id", "time_norm", "passband", "truth", "pred_mean", "pred_std", "pred_var",
             "abs_error", "squared_error", "nll", "z_score", "covered_1sigma", "covered_2sigma",
             "gap_l_norm", "gap_r_norm", "gap_min_norm", "gap_total_norm",
             "same_band_gap_l_norm", "same_band_gap_r_norm", "same_band_gap_min_norm", "same_band_gap_total_norm",
             "all_band_gap_l_norm", "all_band_gap_r_norm", "all_band_gap_min_norm", "all_band_gap_total_norm"]
check("S6 schema = fix9 columns + holdout_strategy", list(holdouts["gap_stratified"].columns) == fix9_cols + ["holdout_strategy"])
pr = holdouts["pseudo_regime"].copy()
pr["span"] = pr["object_id"].map(rc.OBJECT_SPAN_DAYS)
gap_days = pr["same_band_gap_total_norm"] * pr["span"]
check("S6 pseudo_regime: every hidden point has G in [1,15] days (measured on real neighbours)",
      bool(((gap_days >= cfg.min_gap_days - 1e-2) & (gap_days <= cfg.max_gap_days + 1e-2)).all()),
      f"G range {gap_days.min():.2f}..{gap_days.max():.2f}, n={len(pr)}")
other_seed = rc.evaluate_imputation_holdout_detailed(rec, dec, val_loader, device, seed_base=cfg.selection_mask_seeds[0])
check("S2 seed_base changes the mask", not other_seed[["object_id", "time_norm", "passband"]].equals(
    holdouts["gap_stratified"][["object_id", "time_norm", "passband"]]))
print(f"holdout section {time.time() - t0:.1f}s")

# ------------------------------------------------------------------
# S2 / S3: calibrator on the selection mask, applied to the reporting mask
# ------------------------------------------------------------------
calibrator, cal_raw = rc.fit_calibrator_on_selection_mask(rec, dec, val_loader, device)
check("S3 calibrator registered as current", rc.get_current_calibrator() is not None and not calibrator.empty)
report_cal, _ = rc.calibrate_and_save_imputation_holdout(holdouts["gap_stratified"], "smoke_val_imputation", calibrator=calibrator)
expected_var = rc.calibrated_variance(
    holdouts["gap_stratified"]["pred_std"].to_numpy() ** 2,
    holdouts["gap_stratified"]["passband"].to_numpy(),
    holdouts["gap_stratified"]["same_band_gap_total_norm"].to_numpy(),
    calibrator,
)
check("S3 calibrated_variance == apply_imputation_uncertainty_calibration",
      np.allclose(expected_var, report_cal["pred_var"].to_numpy(), rtol=1e-6, atol=1e-10))
check("S12 no per-point holdout CSV without save_debug_csv",
      not (OUT / "v8_smoke_val_imputation_holdout_predictions.csv").exists())

t0 = time.time()
pseudo_map, var_threshold = rc.generate_filtered_pseudo_map(rec, dec, train_frame, split_map, device, "EM_round_1")
tp = pseudo_map["train"]
check("S3 pseudo points generated", len(tp) > 10, f"train pseudo={len(tp)}")
span_map = train_frame.groupby("object_id")["mjd"].agg(lambda x: max(float(x.max() - x.min()), 1.0))
gap_feat = (tp["gap_l"] + tp["gap_r"]) / tp["object_id"].map(span_map)
check("S3 pseudo gap feature == (right-left)/span", np.allclose(gap_feat, tp["same_band_gap_total_norm"], rtol=1e-4))
recomputed = rc.calibrated_variance(tp["pred_var_raw"].to_numpy(), tp["passband"].to_numpy(),
                                    tp["same_band_gap_total_norm"].to_numpy(), calibrator)
check("S3 pred_var = calibrated(pred_var_raw)", np.allclose(recomputed, tp["pred_var"], rtol=1e-6))
check("S3 calibrated != raw variance", not np.allclose(tp["pred_var"], tp["pred_var_raw"]),
      f"median raw={tp['pred_var_raw'].median():.4g} cal={tp['pred_var'].median():.4g}")
check("S3 flux_err_norm = sqrt(pred_var)", np.allclose(tp["flux_err_norm"] ** 2, tp["pred_var"], rtol=1e-6))
check("S3 export columns pred_std_raw / pred_std_calibrated",
      {"pred_std_raw", "pred_std_calibrated", "pred_std_raw_flux_units_uncalibrated"}.issubset(tp.columns))
again = rc.generate_pseudo_points(rec, dec, train_frame, split_map["validation"], device, "again", mc_tag="pseudo:validation")
again = again[again["pred_var"] <= var_threshold].reset_index(drop=True)
check("S1 pseudo generation deterministic",
      np.allclose(again["flux_norm"].to_numpy(), pseudo_map["validation"]["flux_norm"].to_numpy()))
print(f"pseudo section {time.time() - t0:.1f}s")

# ------------------------------------------------------------------
# S4: reliability
# ------------------------------------------------------------------
datasets, loaders = rc.build_loaders_for_model_c(train_frame, train_log, split_map, global_stats, pseudo_map=pseudo_map)
tau = datasets["train"].reliability_var_tau
check("S4 tau_v = train median calibrated variance", np.isclose(tau, tp["pred_var"].median()), f"tau={tau:.4g}")
check("S4 same tau on all splits", all(np.isclose(d.reliability_var_tau, tau) for d in datasets.values()))
rel_vals = []
for i in range(len(datasets["train"].real_objects)):
    item = datasets["train"][i]
    mask = item["features"][:, 8].numpy()
    rel_vals.extend(item["reliability"].numpy()[mask < 0.5].tolist())
rel_vals = np.asarray(rel_vals)
rel_summary = rc.summarize_pseudo_reliability(tp, tau, prefix="train")
check("S4 pseudo reliability not constant", rel_vals.std() > 1e-3,
      f"q05={np.quantile(rel_vals, .05):.4f} q50={np.median(rel_vals):.4f} q95={np.quantile(rel_vals, .95):.4f}")
check("S4 reliability within [floor, cap]", rel_vals.min() >= cfg.reliability_floor - 1e-7 and rel_vals.max() <= cfg.pseudo_reliability_cap + 1e-7)
check("S4 fraction at cap < 50%", rel_summary["train_reliability_frac_cap"] < 0.5, str(rel_summary))
k1 = rc.build_classifier_datasets(train_frame, train_log, split_map, global_stats, pseudo_map=pseudo_map,
                                  pseudo_reliability_override=1.0)
item = k1["train"][0]
check("S4 K1 override -> pseudo reliability 1.0",
      np.allclose(item["reliability"].numpy()[item["features"][:, 8].numpy() < 0.5], 1.0))
k0 = rc.build_classifier_datasets(train_frame, train_log, split_map, global_stats, pseudo_map=pseudo_map, include_pseudo=False)
check("S4 include_pseudo=False -> no pseudo rows", (k0["train"][0]["features"][:, 8] > 0.5).all().item())

# ------------------------------------------------------------------
# Model C, Platt (S5), MC determinism (S1)
# ------------------------------------------------------------------
t0 = time.time()
model, hist = rc.train_classifier_em(loaders["train"], loaders["validation"], device, "smoke_modelC", epochs=1)
check("S8 Model C global dim = 2", model.global_dim == 2 and model.global_projection[0].in_features == 2)
platt = rc.fit_platt_scaling(model, loaders["validation"], device)
check("S5 Platt returns dict with a>0", isinstance(platt, dict) and platt["a"] > 0, str(platt))
ids, labels, probs, var, ent = rc.classifier_probabilities(model, loaders["validation"], device, mc_runs=1, temperature=platt)
_, _, logits = rc.collect_classifier_logits(model, loaders["validation"], device)
manual = torch.sigmoid(platt["a"] * (logits[:, 1] - logits[:, 0]) + platt["b"]).numpy()
check("S5 classifier_probabilities applies Platt", np.allclose(probs, manual, atol=1e-6))
mc_a = rc.classifier_probabilities(model, loaders["validation"], device, mc_runs=3, temperature=platt, mc_tag="mcdrop:validation")
mc_b = rc.classifier_probabilities(model, loaders["validation"], device, mc_runs=3, temperature=platt, mc_tag="mcdrop:validation")
check("S1 MC-dropout deterministic", np.array_equal(mc_a[2], mc_b[2]) and mc_a[3].max() > 0)
res = rc.evaluate_model_c_on_splits(model, loaders, device, "smoke_eval", return_val_predictions=True)
check("S5 evaluate_model_c_on_splits -> 5 items with return_val_predictions", len(res) == 5)
row, thr, cal_obj, int_pred, val_pred = res
check("S5 calibration slot carries Platt dict", isinstance(cal_obj, dict) and row["calibration_method"] == "platt")
check("evaluate_model_c_on_splits default 4 items", len(rc.evaluate_model_c_on_splits(model, loaders, device, "smoke_eval2")) == 4)
_, hist_dl = rc.train_classifier_em(loaders["train"], loaders["validation"], device, "smoke_dl", model=model,
                                    epochs=3, deadline_epoch=0.0)
check("S13 train_classifier_em deadline", len(hist_dl) == 1 and bool(hist_dl["stopped_by_deadline"].iloc[-1]))
print(f"classifier section {time.time() - t0:.1f}s")

# ------------------------------------------------------------------
# S7: Block 7 fakes
# ------------------------------------------------------------------
t0 = time.time()
source_ids = [o for o in split_map["train"]]
source_labels = [int(label_map[o]) for o in source_ids]
hard_df = rc.select_block7_minority_sources(source_ids, source_labels, minority_label=cfg.block7_minority_label)
candidates = rc.generate_fake_trajectories(rec, dec, train_frame, train_log, hard_df, device, "smoke_round",
                                           train_object_ids=split_map["train"], minority_label=cfg.block7_minority_label)
check("S7 fake candidates generated", not candidates.empty, f"{candidates['object_id'].nunique()} objects")
dup = candidates.duplicated(["object_id", "mjd", "passband"]).sum()
check("S7.3 no duplicate fake times", dup == 0)
src_err = train_frame.groupby(["object_id", "passband"])["flux_err_norm"].apply(lambda x: set(np.round(x, 6)))
ok_err = all(round(r.flux_err_norm, 6) in src_err[(r.source_object_id, r.passband)] for r in candidates.head(200).itertuples())
check("S7.2 fake flux_err_norm resampled from source band", ok_err)
fake_map, fake_summary = rc.generate_filtered_fake_trajectory_map(
    rec, dec, train_frame, train_log, hard_df, device, "EM_round_1_Block7_inner_1",
    train_object_ids=split_map["train"], classifier_model=model, global_stats=global_stats,
    threshold=thr, temperature=cal_obj, minority_label=cfg.block7_minority_label,
)
check("S7.5 summary has stage counts and r_fake quantiles",
      {"block7_quality_accepted_fake_objects", "block7_final_accepted_fake_objects",
       "block7_fake_reliability_q50"}.issubset(fake_summary))
fakes = fake_map["train"]
if fakes.empty:  # tiny data: filters may reject everything -> use candidates for the plumbing test
    fakes = candidates.copy()
    fakes["fake_reliability"] = 0.1
    print("note: filters accepted 0 fakes on the tiny subset; using raw candidates (r_fake=0.1) for plumbing")
n_pos = int(sum(source_labels))
bank, bank_summary = rc.update_fake_bank(pd.DataFrame(), fakes, n_train_positives=n_pos, new_round=True)
check("S7.4 fake bank capped at ratio * n_train_positives", bank_summary["block7_fake_bank_objects"] <= max(1, n_pos),
      str(bank_summary))
bank2, _ = rc.update_fake_bank(bank, None, n_train_positives=n_pos, new_round=True)
check("S7.4 bank regenerated per round (non-persistent)", bank2.empty)
f_datasets, f_loaders = rc.build_loaders_for_model_c(train_frame, train_log, split_map, global_stats,
                                                     pseudo_map=pseudo_map, fake_map={"train": bank})
fd = f_datasets["train"]
fake_index = len(fd.real_objects)
fitem = fd[fake_index]
check("S7.1 fake presented like real (mask=1, fake_flag=0, pred_var=0, rel=1)",
      bool((fitem["features"][:, 8] == 1).all() and (fitem["features"][:, 9] == 0).all()
           and (fitem["features"][:, 10] == 0).all() and (fitem["reliability"] == 1).all()))
check("S7.1 fake sample_weight = r_fake in [0.02, 0.25]", 0.02 <= float(fitem["sample_weight"]) <= 0.25,
      f"{float(fitem['sample_weight']):.4f}")
check("FEAT_DIM stays 16", fitem["features"].shape[1] == 16 == rc.FEAT_DIM)
batch = rc.collate_classifier([fd[0], fitem])
check("S7.1 collate carries sample_weight/is_fake", torch.allclose(batch["sample_weight"], torch.tensor([1.0, float(fitem["sample_weight"])]))
      and batch["is_fake"].tolist() == [False, True])
out_c = model(batch)
loss_v8 = rc.classifier_mask_reliability_loss(out_c, batch)
nb = dict(batch)
nb.pop("sample_weight")
loss_nw = rc.classifier_mask_reliability_loss(out_c, nb)
check("S7.1 sample_weight changes the loss", not torch.isclose(loss_v8, loss_nw))
model, _ = rc.train_classifier_em(f_loaders["train"], f_loaders["validation"], device, "smoke_block7", model=model, epochs=1)
print(f"block7 section {time.time() - t0:.1f}s")

# ------------------------------------------------------------------
# Block 8 (S2, S13)
# ------------------------------------------------------------------
t0 = time.time()
obj_rel = {split_map["train"][0]: 1.0, split_map["train"][1]: 0.5}
store, point_audit = rc.build_block8_pseudo_target_store(tp, train_frame, obj_rel)
rec_b, dec_b, b8_hist, base_metrics, decision = rc.run_fix9_block8_candidates(
    rec, dec, train_loader, val_loader, device, store, em_round=1)
check("S2 Block 8 uses selection masks", tuple(decision["validation_mask_seeds"]) == tuple(cfg.selection_mask_seeds)
      and int(base_metrics["mask_seed_count"]) == 3)
check("Block 8 C2 trained with non-empty store", decision["c2_trained"] and len(decision["evaluated"]) == 2)
seeds_used = set(b8_hist["train_mask_seed"].dropna().astype(int))
expected = rc.stable_seed(cfg.block8_fix9_train_mask_seed, "round:1")
check("S2 per-round Block-8 train mask seed", seeds_used == {expected} and expected != cfg.block8_fix9_train_mask_seed)
sel_metrics = rc.select_fix9_block8_candidate(base_metrics, [dict(c) for c in decision["evaluated"]])
check("select_fix9_block8_candidate deterministic", sel_metrics["selected_candidate"] == decision["selected_candidate"])
_, _, _, _, decision_dl = rc.run_fix9_block8_candidates(
    deepcopy(rec), deepcopy(dec), train_loader, val_loader, device, store, em_round=2, deadline_epoch=0.0)
check("S13 Block 8 deadline: C2 skipped, flag set", decision_dl["stopped_by_deadline"] and decision_dl["c2_skipped_by_deadline"])
_, _, _, _, decision_c1 = rc.run_fix9_block8_candidates(
    deepcopy(rec), deepcopy(dec), train_loader, val_loader, device, {}, em_round=3)
check("Block 8 empty store -> C1 only", not decision_c1["c2_trained"] and len(decision_c1["evaluated"]) == 1)
print(f"block8 section {time.time() - t0:.1f}s")

# ------------------------------------------------------------------
# Provenance helpers (S11)
# ------------------------------------------------------------------
import json  # noqa: E402
cfg_path = rc.dump_cfg_json(OUT / "run_config.json")
loaded = json.loads(cfg_path.read_text())
check("S11 strict-JSON cfg dump", loaded["mc_eval_seed"] == 777 and loaded["eval_gap_bins_norm"][-1] == "inf")
check("S11 code hash", len(rc.code_hash()) == 40)
check("S11 stable_seed deterministic", rc.stable_seed(5, "a") == rc.stable_seed(5, "a") != rc.stable_seed(5, "b"))

# ------------------------------------------------------------------
# Legacy fix9 numerics
# ------------------------------------------------------------------
rc.set_legacy_fix9(cfg)
check("legacy: GLOBAL dim 3, selection = reporting mask",
      rc.get_global_dim() == 3 and rc.pretrain_selection_mask_seeds() == (cfg.eval_mask_seed,)
      and rc.block8_validation_mask_seeds() == tuple(cfg.block8_fix9_validation_mask_seeds))
legacy_stats = rc.fit_global_stats(train_log, split_map["train"])
pseudo_legacy = {k: v.copy() for k, v in pseudo_map.items()}
conf_map = {o: float(c) for o, c in zip(split_map["train"], np.linspace(0.2, 1.0, len(split_map["train"])))}
leg_ds = rc.build_classifier_datasets(train_frame, train_log, split_map, legacy_stats, pseudo_map=pseudo_legacy,
                                      confidence_map=conf_map, fake_map={"train": bank})["train"]
check("legacy: tau = cfg.reliability_var_tau", np.isclose(leg_ds.reliability_var_tau, 0.0025))


def fix9_reliability(ds, oid):
    """Verbatim fix9 ReliabilitySequenceDataset reliability computation."""
    real = ds.real_groups[oid].copy()
    real["mask"] = 1.0
    real["fake_flag"] = 0.0
    real["pred_var"] = 0.0
    real["gap_l"] = 0.0
    real["gap_r"] = 0.0
    pseudo = ds.pseudo_groups.get(oid)
    if pseudo is not None:
        pseudo = pseudo.copy()
        pseudo["fake_flag"] = 0.0
        rows = pd.concat([real, pseudo], ignore_index=True, sort=False)
    else:
        rows = real
    rows = rows.sort_values(["mjd", "passband"]).reset_index(drop=True)
    if len(rows) > cfg.classifier_max_seq_len:
        keep = np.linspace(0, len(rows) - 1, cfg.classifier_max_seq_len).round().astype(int)
        rows = rows.iloc[keep].reset_index(drop=True)
    real_mask = rows["mask"].fillna(1.0).to_numpy(np.float32)
    pred_var = rows["pred_var"].fillna(0.0).to_numpy(np.float32)
    gap_l = rows["gap_l"].fillna(0.0).to_numpy(np.float32)
    gap_r = rows["gap_r"].fillna(0.0).to_numpy(np.float32)
    min_gap = np.minimum(gap_l, gap_r)
    reliability = np.ones(len(rows), dtype=np.float32)
    pseudo_index = real_mask < 0.5
    confidence = float(ds.object_confidence.get(oid, 1.0))
    if np.any(pseudo_index):
        raw = (np.exp(-pred_var[pseudo_index] / cfg.reliability_var_tau)
               * np.exp(-min_gap[pseudo_index] / cfg.reliability_gap_tau) * confidence)
        raw = np.minimum(raw, cfg.pseudo_reliability_cap)
        reliability[pseudo_index] = raw
    return np.clip(reliability, cfg.reliability_floor, 1.0).astype(np.float32)


n_cmp = 0
for i, oid in enumerate(leg_ds.real_objects):
    got = leg_ds[i]["reliability"].numpy()
    exp = fix9_reliability(leg_ds, oid)
    assert np.array_equal(got, exp), oid
    n_cmp += 1
check("legacy: reliability bit-identical to fix9 formula", n_cmp == len(leg_ds.real_objects), f"{n_cmp} objects")
lf = leg_ds[len(leg_ds.real_objects)]
check("legacy: fakes presented as fix9 (mask=0, fake_flag=1, sample_weight=1, rel=r_fake)",
      bool((lf["features"][:, 8] == 0).all() and (lf["features"][:, 9] == 1).all())
      and float(lf["sample_weight"]) == 1.0 and np.allclose(lf["reliability"].numpy(), lf["reliability"].numpy()[0]))
leg_loaders = rc.build_loaders_for_model_c(train_frame, train_log, split_map, legacy_stats, pseudo_map=pseudo_legacy)[1]
leg_model = rc.ReliabilityModelC().to(device)
check("legacy: Model C global dim 3", leg_model.global_projection[0].in_features == 3)
leg_model, _ = rc.train_classifier_em(leg_loaders["train"], leg_loaders["validation"], device, "legacy", model=leg_model, epochs=1)
res_leg = rc.evaluate_model_c_on_splits(leg_model, leg_loaders, device, "legacy_eval")
T = res_leg[2]
check("legacy: calibration slot is a float temperature in [1,5]", isinstance(T, float) and 1.0 <= T <= 5.0, f"T={T}")
check("legacy: temperature equals fit_temperature_scaling", np.isclose(T, rc.fit_temperature_scaling(leg_model, leg_loaders["validation"], device)))
_, _, p_leg, _, _ = rc.classifier_probabilities(leg_model, leg_loaders["validation"], device, mc_runs=1, temperature=T)
_, _, lg = rc.collect_classifier_logits(leg_model, leg_loaders["validation"], device)
check("legacy: probabilities = softmax(logits / T)[:, 1]", np.allclose(p_leg, F.softmax(lg / T, dim=-1)[:, 1].numpy(), atol=1e-7))
tp_leg = rc.generate_pseudo_points(rec, dec, train_frame, split_map["validation"], device, "legacy pseudo")
check("legacy: pseudo pred_var = raw MC variance", np.allclose(tp_leg["pred_var"], tp_leg["pred_var_raw"]))

# restore v8
rc.apply_overrides(cfg, {k: v for k, v in V8_STATE_FAST.items()})
check("restore v8 cfg", dataclasses.asdict(cfg) == V8_STATE_FAST and not cfg.legacy_fix9)

print("=" * 72)
print(f"ALL {len(CHECKS)} CHECKS PASSED in {time.time() - T_START:.1f}s")
