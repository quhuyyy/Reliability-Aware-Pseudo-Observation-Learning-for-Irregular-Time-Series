# RAPO-ITS — Reliability-Aware Pseudo-Observation Learning for Irregular Time Series

Probabilistic imputation of irregularly sampled, multi-band astronomical light curves
(Mallorn data, passbands `u g r i z y`), with calibrated uncertainty, reliability-weighted
pseudo-observations and a guarded feedback loop. Rare-class (TDE) classification is used as
downstream evidence, not as the main objective.

![Architecture](docs/images/architecture.png)

## Pipeline

1. Object-level stratified split (train / validation / internal test).
2. mTAN-style continuous-time variational imputer (predictive mean + MC variance).
3. Masked-holdout evaluation and passband/gap-aware uncertainty calibration.
4. Selective same-band pseudo-observations (1–15 day gaps) with bounded reliability.
5. Reliability-aware Transformer classifier (Model C).
6. Block 7: minority-class trajectory generation in latent space.
7. Block 8: guarded imputer update (C0 no update / C1 real-masked fine-tune / C2 + pseudo auxiliary loss).

## Repository layout

```
rapo_its/                      # the library
├── config.py                  # CFG dataclass, global `cfg`, band constants, legacy-fix9 switch
├── state.py                   # shared state: current calibrator, band scaler, object spans
├── utils.py                   # seeding, deterministic Monte-Carlo, hashing, deadlines
├── data/
│   ├── loading.py             # read light curves, per-band scaling, metadata statistics
│   ├── mtan_dataset.py        # dataset / loader for the imputer
│   └── export.py              # real + pseudo point tables for the test export
├── models/
│   ├── mtan.py                # mTAN encoder / decoder
│   └── classifier.py          # reliability-aware Transformer (Model C)
├── imputation/
│   ├── losses.py              # likelihood, KL, forward pass
│   ├── masks.py               # holdout masks (gap-stratified, random, pseudo-regime)
│   ├── evaluation.py          # masked-holdout evaluation and reports
│   ├── calibration.py         # passband/gap-aware uncertainty calibration
│   ├── training.py            # imputer training loop
│   └── pseudo_points.py       # pseudo-observations and reliability weights
├── classification/
│   ├── dataset.py             # hybrid real + pseudo + fake sequence dataset
│   ├── training.py            # classifier training
│   ├── calibration.py         # temperature / Platt calibration, MC dropout
│   ├── metrics.py             # thresholds and binary metrics
│   └── evaluation.py          # validation / internal-test evaluation
├── augmentation/
│   └── fake_trajectories.py   # Block 7: minority-class latent augmentation
├── feedback/
│   └── guarded_update.py      # Block 8: guarded imputer update (C0 / C1 / C2)
├── pipeline/
│   ├── selection.py           # outer-loop selection and early-stopping scores
│   └── reporting.py           # per-round progress reports
└── baselines.py               # mean / linear / GP imputation, gradient-boosting classifier
scripts/
├── run_experiments.py         # experiment driver: imputation ablation, full loop, classifier ablation, export
├── run_baselines.py           # baselines on the fix9 reporting mask
├── aggregate_results.py       # multi-seed tables, figures, LaTeX macros
└── build_kaggle_notebooks.py  # self-contained Kaggle notebooks (2x T4)
configs/fix9_object_split.csv  # fixed train / validation / internal-test object split
tests/                         # core smoke test, baseline tests
docs/                          # design spec, API reference, changelog fix9 -> v8
```

Every function is also available from the package root, e.g. `rapo_its.cfg`,
`rapo_its.train_imputer_phase`, `rapo_its.generate_pseudo_points`.

## Data

Not included. Place the Mallorn data at `data/mallorn-astronomical-classification-challenge/`
(`train_log.csv`, `test_log.csv`, `sample_submission.csv`, `split_01 … split_20/`).

## Quick start

```bash
pip install -r requirements.txt
python3 -c "import rapo_its"                                              # import check (no side effects)
python3 tests/test_core_smoke.py                                          # CPU smoke test
python3 scripts/run_experiments.py --profile smoke --out /tmp/rapo_smoke launch   # tiny end-to-end run
python3 scripts/build_kaggle_notebooks.py                                 # Kaggle notebooks -> notebooks/
```
