"""Tests for new/src/rapo_baselines.py on the real local Mallorn data and the fix9 split.

Run:  python3 new/tests/test_baselines.py          (plain runner, no pytest needed)
      python3 -m pytest new/tests/test_baselines.py (if pytest is installed)

Env: RAPO_BASELINES_CORE=reference forces the fix9 reference core (default: rapo_core,
falling back to the reference when rapo_core does not import).
"""
import sys
import time
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
import rapo_baselines as rb  # noqa: E402

N_VAL = 30
N_TRAIN_SIGMA = 300
SEED_BASE = 20260621  # fix9 reporting mask
GAP_COLS = [c for c in rb.FIX9_RAW_COLUMNS if c.endswith("_norm") and c != "time_norm"]


@lru_cache(maxsize=1)
def _setup():
    warnings.filterwarnings("ignore", message="rapo_core unavailable")
    core = rb.get_core()
    train_log, frame, split_map, _ = rb.load_fix9_data(core=core)
    val_ids = split_map["validation"][:N_VAL]
    train_ids = split_map["train"][:N_TRAIN_SIGMA]
    t0 = time.perf_counter()
    res, det = rb.imputation_baselines(frame, val_ids, "validation", SEED_BASE, "gap_stratified", frame, train_ids,
                                       core=core, return_details=True, verbose=False)
    det["total_s"] = time.perf_counter() - t0
    return core, train_log, frame, split_map, val_ids, train_ids, res, det


def _keys(df):
    return set(zip(df["object_id"].astype(str), df["passband"], df["time_norm"].astype(float)))


def _mtan_eval(core, frame, ids, strategy="gap_stratified", seed_base=SEED_BASE):
    """The core's own holdout evaluation with an untrained mTAN (CPU) on the same objects."""
    import torch

    torch.manual_seed(0)
    cfg = core.cfg
    ref_t = torch.linspace(0, 1, cfg.num_ref_points)
    rec = core.enc_mtan_rnn(core.DIM, ref_t, cfg.latent_dim, cfg.rec_hidden, cfg.embed_time, cfg.enc_num_heads, cfg.learn_emb)
    dec = core.dec_mtan_rnn(core.DIM, ref_t, cfg.latent_dim, cfg.gen_hidden, cfg.embed_time, cfg.dec_num_heads, cfg.learn_emb)
    loader = core.make_loader(core.MallornMTANDataset(frame, ids), shuffle=False)
    kwargs = {} if getattr(core, "IS_FIX9_REFERENCE", False) else {"seed_base": seed_base, "strategy": strategy}
    if getattr(core, "IS_FIX9_REFERENCE", False):
        assert seed_base == core.cfg.eval_mask_seed and strategy == "gap_stratified"
    import contextlib
    import io

    with contextlib.redirect_stderr(io.StringIO()):
        return core.evaluate_imputation_holdout_detailed(rec, dec, loader, torch.device("cpu"), num_samples=2, **kwargs)


def test_schema_and_finite_metrics():
    core, *_rest, res, det = _setup()
    assert set(res) == set(rb.BASELINE_NAMES)
    for name, df in res.items():
        assert list(df.columns) == rb.RAW_COLUMNS, name
        assert len(df) > 0
        assert (df["holdout_strategy"] == "gap_stratified").all()
        num = df[["truth", "pred_mean", "pred_std", "pred_var", "abs_error", "squared_error", "nll", "z_score"]]
        assert np.isfinite(num.to_numpy()).all(), name
        assert (df["pred_std"] > 0).all()
        s = core.summarize_imputation_quality(df, prefix="t")
        for key in ("t_impute_mae", "t_impute_rmse", "t_impute_nll", "t_coverage_1sigma", "t_coverage_2sigma"):
            assert np.isfinite(s[key]), (name, key)
        by_band, by_gap, _ = rb._grouped(core, df)
        assert len(by_band) > 0 and len(by_gap) > 0
        cal = core.fit_imputation_uncertainty_calibrator(df)
        out = core.apply_imputation_uncertainty_calibration(df, cal)
        assert np.isfinite(out["nll"]).all()
    # All three baselines are scored on the same points, in the same order.
    ref = res["B-lin"][rb.KEY_COLUMNS + ["truth"]]
    for name in ("B-mean", "B-GP"):
        pd.testing.assert_frame_equal(res[name][rb.KEY_COLUMNS + ["truth"]], ref)
    print(f"  wall times: {({k: round(v, 2) for k, v in det['wall_time_s'].items()})}, total {det['total_s']:.1f}s, "
          f"GP band fits {det['gp_band_fits']}, fallbacks {det['gp_band_fallbacks']}")
    for name, df in res.items():
        print(f"  {name}: {rb.summarize_row(core, df, name, 'val30', 'raw')}")


def test_hidden_set_identical_to_core_mtan_eval():
    core, _log, frame, _sm, val_ids, _tr, res, _det = _setup()
    mtan = _mtan_eval(core, frame, val_ids)
    assert list(mtan.columns) == rb.RAW_COLUMNS or list(mtan.columns) == rb.FIX9_RAW_COLUMNS
    assert _keys(mtan) == _keys(res["B-lin"]), "hidden point sets differ from the core's mTAN evaluation"
    merged = mtan.merge(res["B-GP"], on=rb.KEY_COLUMNS, suffixes=("_m", "_b"))
    assert len(merged) == len(mtan) == len(res["B-GP"])
    assert np.allclose(merged["truth_m"], merged["truth_b"], atol=0, rtol=0)
    for col in GAP_COLS:  # gap features bitwise identical (NaN-aware)
        a, b = merged[f"{col}_m"].to_numpy(), merged[f"{col}_b"].to_numpy()
        assert np.array_equal(a, b, equal_nan=True), col
    print(f"  identical to core mTAN holdout: {len(mtan)} points, all gap columns bitwise equal")


def test_hidden_set_matches_fix9_file_and_mjd():
    core, _log, frame, _sm, val_ids, _tr, res, _det = _setup()
    fix9 = pd.read_csv(rb.FIX9_OUT_DIR / "ver7_fix9_best_val_imputation_holdout_predictions_raw.csv", float_precision="round_trip")
    fix9 = fix9[fix9["object_id"].astype(str).isin(set(val_ids))]
    cmp = rb.compare_hidden_sets(res["B-lin"], fix9)
    assert cmp["identical"], cmp
    exact = res["B-lin"].merge(fix9, on=rb.KEY_COLUMNS, suffixes=("", "_fix9"))
    assert len(exact) == len(fix9) == len(res["B-lin"])
    assert (exact["truth"] - exact["truth_fix9"]).abs().max() < 1e-12
    # (object_id, mjd, passband): the hidden rows map to unique real observations.
    keys = rb.hidden_point_table(frame, val_ids, SEED_BASE, "gap_stratified", core)
    assert len(keys) == len(res["B-lin"])
    real = frame[frame["object_id"].isin(set(val_ids))][["object_id", "mjd", "passband", "flux_norm"]]
    hit = keys.merge(real, on=["object_id", "mjd", "passband"], how="left", validate="one_to_one")
    assert hit["flux_norm"].notna().all()
    assert np.allclose(hit["flux_norm"].astype(np.float32), hit["truth"].astype(np.float32))
    with_mjd = keys.merge(fix9[rb.KEY_COLUMNS], on=rb.KEY_COLUMNS)
    assert len(with_mjd) == len(fix9)
    print(f"  fix9 val file subset: {cmp}; (object_id, mjd, passband) all map to real rows; "
          f"max gap diff vs fix9 {(exact['same_band_gap_total_norm'] - exact['same_band_gap_total_norm_fix9']).abs().max():.2e}")


def test_pseudo_regime_if_core_supports_it():
    core, _log, frame, _sm, val_ids, train_ids, _res, _det = _setup()
    if getattr(core, "IS_FIX9_REFERENCE", False):
        print("  skipped (reference core has no pseudo_regime)")
        return
    res = rb.imputation_baselines(frame, val_ids, "validation", SEED_BASE, "pseudo_regime", frame, train_ids,
                                  baselines=("B-lin",), core=core, verbose=False)
    mtan = _mtan_eval(core, frame, val_ids, strategy="pseudo_regime")
    assert (res["B-lin"]["holdout_strategy"] == "pseudo_regime").all()
    assert _keys(mtan) == _keys(res["B-lin"])
    print(f"  pseudo_regime: {len(mtan)} hidden points, identical to core mTAN evaluation")


def test_gbm_baseline():
    _core, train_log, frame, split_map, *_ = _setup()
    out = rb.classification_gbm_baseline(train_log, frame, split_map, seed=0)
    for split in ("validation", "internal_test"):
        df = out[split]
        assert list(df.columns) == ["object_id", "label", "probability"]
        assert len(df) == len(split_map[split])
        assert set(df["object_id"]) == set(split_map[split])
        assert df["probability"].between(0, 1).all()
        m = out["metrics"][split]
        for key in ("pr_auc", "roc_auc", "brier", "f2", "precision", "recall", "threshold"):
            assert np.isfinite(m[key]), (split, key)
    assert 0.01 <= out["threshold"] <= 0.99
    assert "Z_err" not in out["feature_names"]
    print(f"  G-GBM ({out['wall_time_s']:.1f}s) threshold={out['threshold']:.2f} "
          f"val={ {k: round(v, 4) for k, v in out['metrics']['validation'].items()} } "
          f"internal={ {k: round(v, 4) for k, v in out['metrics']['internal_test'].items()} }")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    t0 = time.perf_counter()
    core = _setup()[0]
    print(f"core: {'fix9 reference' if getattr(core, 'IS_FIX9_REFERENCE', False) else 'rapo_core'} (setup {time.perf_counter() - t0:.1f}s)")
    failed = 0
    for test in tests:
        try:
            test()
            print(f"PASS {test.__name__}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            import traceback
            traceback.print_exc()
            print(f"FAIL {test.__name__}: {exc}")
    print(f"{len(tests) - failed}/{len(tests)} passed in {time.perf_counter() - t0:.1f}s")
    sys.exit(1 if failed else 0)
