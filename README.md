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

## 1. Setup

```bash
git clone https://github.com/quhuyyy/Reliability-Aware-Pseudo-Observation-Learning-for-Irregular-Time-Series.git
cd Reliability-Aware-Pseudo-Observation-Learning-for-Irregular-Time-Series
pip install -r requirements.txt
```

**Data** (not included in the repository): the Mallorn Astronomical Classification Challenge data.
Put it here:

```
data/mallorn-astronomical-classification-challenge/
├── train_log.csv
├── test_log.csv
├── sample_submission.csv
└── split_01/ … split_20/        # train_full_lightcurves.csv, test_full_lightcurves.csv
```

## 2. Full experiment

The full run trains on all 3,043 labelled objects (fixed split in `configs/fix9_object_split.csv`)
and runs, for every model seed:

| Stage | What it does |
|---|---|
| E1 | Imputation ablation: mTAN after 180 / 500 pretraining iterations, each with and without C1 fine-tuning |
| E2 | Full RAPO-ITS loop: pseudo-observations → classifier → Block 7 → Block 8, up to 12 rounds |
| E3 | Classification ablation K0–K4 (real only, + pseudo, + reliability, + Block 7 fakes), 2 classifier seeds |
| E4 | Official-test predictions (`submission_v8.csv`) and filled light curves (seed 0) |
| Baselines | Per-band mean, linear interpolation, Gaussian process, gradient boosting (CPU) |

A GPU is required. Every stage is time-guarded and resumable: run the same command again with the
same `--out` folder and finished stages are skipped.

### Option A — Kaggle (2× T4, recommended)

```bash
python3 scripts/build_kaggle_notebooks.py   # writes notebooks/RAPO_ITS_v8_session1.ipynb and _session2.ipynb
```

1. Upload `notebooks/RAPO_ITS_v8_session1.ipynb` to Kaggle. Under *Settings*, choose **Accelerator → GPU T4 ×2**.
2. *Add Input* → the Mallorn dataset (any dataset folder that contains `train_log.csv`).
3. *Save Version → Save & Run All*. Session 1 runs seeds 0 and 1 (one per GPU) plus the CPU
   baselines in about 11 hours, and stops cleanly before Kaggle's 12-hour limit.
4. Optional, for more seeds: upload `RAPO_ITS_v8_session2.ipynb`. Attach the Mallorn data **and the
   output of session 1**, then run it. It runs seeds 2 and 3 and finishes any stage that session 1 skipped.
5. Download `/kaggle/working/rapo_v8_results_small.zip` (tables, figures, summaries).

### Option B — your own GPU machine

```bash
python3 scripts/run_experiments.py --out runs/v8 launch --gpu0-seeds 0,2 --gpu1-seeds 1 --hours 30
python3 scripts/aggregate_results.py --runs runs/v8 --out runs/v8/aggregate
```

- With a single GPU, all seeds run one after another on it. `--hours` is the wall-clock budget;
  stages that do not fit are skipped and recorded, and you can resume them later by running the same command again.
- Progress: `runs/v8/worker_gpu*.log` and `runs/v8/seed_*/status.json`. Errors are written to `runs/v8/seed_*/_error_*.txt`.
- Official-test export only (after E3 has finished for seed 0):
  `python3 scripts/run_experiments.py --out runs/v8 export --seed 0`

### Outputs

```
runs/v8/
├── seed_0/ seed_1/ …         # per-seed checkpoints (imputer_I0/I1/I3.pt), round histories, predictions
│   └── submission_v8.csv     # seed 0 only (E4)
├── baselines/                # baseline imputation and classification results
└── aggregate/
    ├── RESULTS_SUMMARY.md    # main results, mean ± std over seeds, bootstrap CIs
    ├── tables/*.csv, *.tex   # paper tables
    ├── figures/*.pdf, *.png
    └── results_macros.tex    # LaTeX macros with every reported number
```

## 3. Quick checks (a few minutes, CPU)

These checks only make sure the code runs; they use tiny subsets and their numbers are not results.

```bash
python3 -c "import rapo_its"                                                     # import check
python3 tests/test_core_smoke.py                                                 # 82 unit checks of the core
python3 tests/test_baselines.py                                                  # baseline tests
python3 scripts/run_experiments.py --profile smoke --out /tmp/rapo_smoke launch  # whole pipeline on ~80 objects
```
