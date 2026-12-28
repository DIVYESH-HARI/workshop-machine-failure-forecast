# Workshop Machine Failure Forecaster (ML-10)

This tool predicts whether a workshop machine will have a component failure within the next **48 operating hours**.
It schedules inspections within the available technician hours.
It shows each alert with its lead time, confidence (with an uncertainty range) and key factors.
It **recommends inspections only**. It never controls machinery, and it does not guarantee that a failure is prevented.

The data is real logged data from a public benchmark, not a synthetic set made for this project.
It is the Microsoft Azure Predictive Maintenance dataset: 100 machines, 876k hourly sensor readings, 3.3k maintenance records and 761 failures.
See [data/SOURCE_MANIFEST.md](data/SOURCE_MANIFEST.md).

## Setup and run
The trained model (`models/`) and processed data (`data/processed/`) are included, so the app runs straight away.
Double-click **start.bat**: it installs the packages, trains the model if it is missing (~20 s) and opens the dashboard.
Or run the steps by hand:
```powershell
pip install -r requirements.txt
```
```powershell
python -m src.train
```
```powershell
python -m src.eda
```
```powershell
python -m pytest -v
```
```powershell
streamlit run app.py
```
`src.train` builds the features, trains and evaluates all models, and saves `models/model_bundle.joblib` plus the files in `reports/`.
It takes about 20 s.
To set the team variant, change the horizon, the withheld machines, the split dates or the technician budget in [config.json](config.json).
Then re-run `src.train`.

## Deploy publicly on Render (free plan)
The repo includes [render.yaml](render.yaml). The trained model (`models/`) and processed data (`data/processed/`) are committed, so Render only installs packages and starts the app.
Training needs more than the free plan's 512 MB of memory, so it is not run on Render.
The app itself peaks at about 350 MB.

1. Push the repo to GitHub (it must include `models/` and `data/processed/`).
2. On https://dashboard.render.com choose **New → Blueprint**, connect your GitHub account and pick this repository.
3. Render reads `render.yaml`. Click **Apply**. The first build takes about 3–5 minutes.
4. The app is then public at `https://machine-failure-forecaster.onrender.com` (or a similar name Render assigns).

Notes:
- Free services sleep after 15 minutes without visitors. The next visit takes about a minute to wake the app.
- The audit log is written to the server's disk, which Render wipes on every redeploy or restart. On a public link, anyone can add entries.
- After retraining locally (`python -m src.train`), commit the new `models/` and `data/processed/` files and push. Render redeploys automatically.
- `requirements.txt` uses `xgboost-cpu`, a CPU-only build of XGBoost at the same version. It loads the same model and saves about 100 MB of memory.
  If your local environment already has `xgboost` installed, keep it: don't install both in one environment.

## Project structure
| Path | Purpose |
|---|---|
| `src/data.py` | Load the raw files and fix the schema (the raw files stay unchanged) |
| `src/features.py` | Leakage-safe, reset-aware features, labels, censoring and the feature ledger |
| `src/evaluate.py` | Event recall, lead time, false alarms/day and the technician-hours scheduler |
| `src/model.py` | Calibrated scoring, ensemble uncertainty, key factors and applicability checks |
| `src/train.py` | Splits, the 3 models, calibration, results, error analysis and the versioned model bundle |
| `src/eda.py` | Missingness, distributions, outliers and 3 labelled figures |
| `app.py` | Streamlit UI: dashboard, machine timeline, new-machine check, evaluation and audit log |
| `tests/test_acceptance.py` | AT-01..AT-03, leakage and censoring tests |
| `reports/` | Results table, capacity trade-off, error examples, feature ledger, EDA, experiment log, test log |

## Method
- **Event horizon (FR-01).** A prediction is made at 06:00 daily for each machine. Label = 1 if a failure occurs in (t, t+48 h].
- **Leakage guard (NFR-01).** Features use only data before t. Maintenance at t is never seen, because it is usually the repair that follows a failure.
  Snapshots within 24 h after a failure are excluded as post-fault.
- **Maintenance resets (AT-01).** Each maintenance event starts a new segment, and rolling sensor windows never cross it.
  Vibration drift is measured against the post-maintenance baseline ([reports/fig2_vibration_reset.png](reports/fig2_vibration_reset.png)).
- **Censoring.** If the 48 h window runs past the end of the data, the outcome is unknown and the snapshot is excluded.
  Machines 6 and 77 never failed, so they are right-censored.
- **At-risk examples.** There are 1,370 positive snapshots out of 35,017 usable ones (3.9 %).
- **Models (FR-02).**
  1. Usage-age baseline: logistic regression on machine age and hours since each component replacement.
  2. Logistic regression on all 31 features.
  3. XGBoost ensemble of 5 bootstrap models. Its spread gives the uncertainty range.
  All three are isotonic-calibrated on the validation period.
- **Splits (FR-03).** The split is time-ordered, with label windows purged at the boundaries:
  train before 1 Sep, calibration and threshold 1 Sep–1 Nov, test 1 Nov–31 Dec 2015.
  A **machine-held-out** set (machines 6, 23, 46, 58, 77, 91) is never used for training.
- **Alert policies.** (a) A probability threshold that maximises F1 on validation.
  (b) A technician budget: each day, inspect the top-k riskiest machines, where k = technician hours ÷ hours per inspection (FR-04).

## Results (test = Nov–Dec 2015, unseen period)
| split | model | policy | PR-AUC | ROC-AUC | events | caught | event recall | median lead (h) | false alarms/day |
|---|---|---|---|---|---|---|---|---|---|
| test | Usage-age baseline | threshold ≥ 0.11 | 0.097 | 0.768 | 107 | 69 | 0.645 | 48 | 17.9 |
| test | Usage-age baseline | top-4/day (8 h) | 0.097 | 0.768 | 107 | 18 | 0.168 | 48 | 3.5 |
| test | Logistic regression | threshold ≥ 0.18 | 0.284 | 0.820 | 107 | 94 | 0.879 | 24 | 4.6 |
| test | Logistic regression | top-4/day (8 h) | 0.284 | 0.820 | 107 | 74 | 0.692 | 24 | 2.7 |
| test | **XGBoost ensemble** | threshold ≥ 0.33 | **0.685** | 0.985 | 107 | 106 | 0.991 | 48 | 2.7 |
| test | **XGBoost ensemble** | top-4/day (8 h) | **0.685** | 0.985 | 107 | 92 | 0.860 | 24 | 1.8 |
| held-out machines | Usage-age baseline | threshold ≥ 0.11 | 0.062 | 0.790 | 26 | 20 | 0.769 | 48 | 1.4 |
| held-out machines | Logistic regression | threshold ≥ 0.18 | 0.114 | 0.862 | 26 | 25 | 0.962 | 24 | 0.5 |
| held-out machines | **XGBoost ensemble** | threshold ≥ 0.33 | **0.556** | 0.984 | 26 | 26 | 1.000 | 48 | 0.2 |

**Technician budget trade-off (AT-03, test period).**
At 8 h/day the plan catches 92 of 107 events (15 missed, 1.8 false alarms/day).
At 4 h/day it catches 75 (32 missed, 0.6 false alarms/day).
At 2 h/day it catches 45 (62 missed, 0.2 false alarms/day).
The full curve is in `reports/capacity_tradeoff.csv`, and the dashboard redraws it live.

## Requirement traceability
| Req | Implementation | Evidence / test |
|---|---|---|
| FR-01 horizon, resets, at-risk | `features.py` (`build_snapshots`, reset segments) | `test_labels_horizon_and_censoring`, `test_at01_*` |
| FR-02 baseline + 2 models | `train.py::train_models` | `results.csv`, `test_model_beats_usage_age_baseline_and_is_versioned` |
| FR-03 time-ordered + machine-held-out, false alarms/day | `train.py::split`, `evaluate.py::event_metrics` | `results.csv` |
| FR-04 inspection scheduling | `evaluate.py::schedule`, dashboard sliders | `capacity_tradeoff.csv`, `test_at03_*` |
| FR-05 alerts with lead time, confidence, factors | dashboard "Recommended inspections" | UI |
| NFR-01 no post-fault features | strictly-before-t features, post-fault exclusion | `test_no_post_fault_information_in_features`, `feature_ledger.csv` |
| NFR-02 no guarantee claims | sidebar notice and wording throughout | UI |
| NFR-03 override, audit, offline replay | override form → `data/audit_log.csv`; replay-date slider | Audit log page |
| AT-01 reset boundary | reset-aware rolling windows | `test_at01_*`, Fig 2 |
| AT-02 new machine, no failure history | `model.py::applicability`, New machine check page | `test_at02_*` |
| AT-03 reduced technician capacity | live trade-off chart | `test_at03_*` |

## Limitations (CP-4)
- The dataset has **no temperature** channel. Rotation speed stands in for load.
- Maintenance in this benchmark follows a regular ~15-day cadence, and "hours since maintenance" is a strong feature.
  That is real, legitimately available information, but the effect may be weaker in a workshop with irregular servicing.
- The scores are calibrated probabilities over a 48 h window, not certainties.
  The ensemble range widens where the models disagree.
- A score on a machine outside the training population, with < 7 days of history, missing logs or unusual readings, is labelled **Limited applicability**.
- The days scored by the dashboard are Nov–Dec 2015. Scores before Nov on the timeline are in-sample and look better than they are.

## AI-usage disclosure
This codebase was built with help from an AI assistant (Claude).
The student must be able to reproduce and explain every step, as the SRS requires.
