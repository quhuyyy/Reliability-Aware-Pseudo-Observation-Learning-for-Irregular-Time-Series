# RAPO-ITS — Reliability-Aware Pseudo-Observation Learning for Irregular Time Series

Probabilistic imputation of irregularly sampled, multi-band astronomical light curves
(Mallorn data, passbands `u g r i z y`), with calibrated uncertainty, reliability-weighted
pseudo-observations and a guarded feedback loop. Rare-class (TDE) classification is used as
downstream evidence, not as the main objective.

![Architecture](Architecture.png)

## Pipeline

1. Object-level stratified split (train / validation / internal test).
2. mTAN-style continuous-time variational imputer (predictive mean + MC variance).
3. Masked-holdout evaluation and passband/gap-aware uncertainty calibration.
4. Selective same-band pseudo-observations (1–15 day gaps) with bounded reliability.
5. Reliability-aware Transformer classifier (Model C).
6. Block 7: minority-class trajectory generation in latent space.
7. Block 8: guarded imputer update (C0 no update / C1 real-masked fine-tune / C2 + pseudo auxiliary loss).

## Repository layout

| Path | Content |
|---|---|
| `new/src/rapo_core.py` | Core model and training code (fix9 + v8 patches S1–S13). |
| `new/src/rapo_run.py` | Experiment driver (imputation ablation, full loop, classification ablation, test export). |
| `new/src/rapo_baselines.py` | Non-deep baselines (per-band mean, linear interpolation, GP, gradient boosting). |
| `new/src/rapo_aggregate.py` | Multi-seed aggregation into tables, figures and LaTeX macros. |
| `new/src/build_notebooks.py` | Builds the self-contained Kaggle notebooks (2× T4). |
| `new/tests/` | Core smoke test and baseline tests. |
| `new/docs/` | v8 design spec, core API, changelog fix9 → v8. |
| `main/code/ver7_fix9.ipynb` | fix9 notebook, the base implementation that v8 builds on. |

## Data

Not included. Place the Mallorn data at `data/mallorn-astronomical-classification-challenge/`
(`train_log.csv`, `test_log.csv`, `sample_submission.csv`, `split_01 … split_20/`).

## Quick start

```bash
pip install torch numpy pandas scipy scikit-learn matplotlib tqdm
python3 -c "import sys; sys.path.insert(0, 'new/src'); import rapo_core"   # import check
python3 new/tests/test_core_smoke.py                                        # CPU smoke test
python3 new/src/rapo_run.py --profile smoke --out /tmp/rapo_smoke launch    # tiny end-to-end run
python3 new/src/build_notebooks.py                                          # Kaggle notebooks
```
