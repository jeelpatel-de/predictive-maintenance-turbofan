# Predicting jet-engine failures before they happen

![Predicting jet-engine failures before they happen: RUL prediction for 709 NASA turbofan engines](results/figures/hero.png)

[![tests](https://github.com/jeelpatel-de/predictive-maintenance-turbofan/actions/workflows/ci.yml/badge.svg)](https://github.com/jeelpatel-de/predictive-maintenance-turbofan/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5-orange)
![PyTorch](https://img.shields.io/badge/PyTorch-CNN-red)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
[![Open the live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://jeel-turbofan-fleet-health.streamlit.app)

Remaining-useful-life (RUL) prediction for **709 NASA turbofan engines** (160,359 flights,
6 flight regimes, 2 fault modes), turned into maintenance decisions that a fleet operator could act on.

**Try it live:** the [fleet health dashboard](https://jeel-turbofan-fleet-health.streamlit.app) shows the predicted remaining life, uncertainty range and maintenance status of every test engine. No install needed.

**Results.** On the 707 test engines that the models never saw, the typical error is **13.9 cycles**
(RMSE). The 80% prediction intervals contain the true remaining life for **78%** of them. In a
maintenance simulation on run-to-failure engines, acting on the predictions costs **37% less than the
best fixed overhaul schedule**: engines fly 93% of their life instead of 58%, with the same number of
in-service failures (6 of 709).

| | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| Flight conditions · fault modes | 1 · 1 | 6 · 1 | 1 · 2 | 6 · 2 |
| Training · test engines | 100 · 100 | 260 · 259 | 100 · 100 | 249 · 248 |
| Model chosen by cross-validation | GB + CNN ensemble | Gradient boosting | Gradient boosting | GB + CNN ensemble |
| Trained on | all 709 engines | all 709 engines | all 709 engines | all 709 engines |
| **Test RMSE** (cycles) | **13.3** | **14.0** | **13.2** | **14.4** |
| 80% interval coverage | 79% | 80% | 72% | 77% |
| **Maintenance cost vs best fixed schedule** | **28% lower** | **36% lower** | **39% lower** | **41% lower** |

**Contents:** [Why this problem](#why-this-problem) · [Data](#data) · [Method](#method) ·
[Experiments](#experiments-and-what-i-learned) · [Published work](#comparison-with-published-work) ·
[Limitations](#limitations) · [Run it yourself](#run-it-yourself) · [Structure](#project-structure)

## Why this problem

Unplanned downtime costs the world's 500 largest companies about **$1.4 trillion a year, 11% of their revenue**
(Siemens, *The True Cost of Downtime 2024*). Every maintenance team faces the same tradeoff: overhaul too early
and you throw away good life; overhaul too late and the machine fails in service, with repair costs, downtime and
secondary damage. A reliable estimate of the remaining life, with an honest uncertainty range, lets you service
each engine when it actually needs it.

## Data

[NASA C-MAPSS](data/README.md) turbofan engine degradation simulation (Saxena et al., PHM 2008), all four datasets.
Every row is one engine at one cycle (one flight): 3 operating settings and 21 sensors (temperatures,
pressures, shaft speeds, flows). Training engines run until they fail. Test engines stop at some point before
failure, and NASA gives their true remaining life. The data is stored compressed in [`data/`](data/).

Prefer Excel? [`data/CMAPSS_training_data.xlsx`](data/CMAPSS_training_data.xlsx) holds every training row
(709 engines, 160,359 cycles) with the remaining-life label the models learned from, a data dictionary with
sensor names and units, the six flight regimes, and the prediction for each of the 707 test engines. Labels
and scores are Excel formulas, so the test results below can be checked without Python.

## Method

```
sensors ─► detect flight regime ─► normalize per regime ─┬─► rolling features ─► gradient boosting ─┐
                                                          └─► 30-cycle windows ─► 1D CNN (PyTorch) ──┴─► RUL + interval ─► maintenance decision
```

1. **Flight-regime normalization.** FD002 and FD004 mix six operating points (altitude, Mach number, throttle).
   A sensor jumps far more between regimes than it drifts with wear. Each sensor is standardized within its own
   regime, the same idea as correcting gas-turbine measurements to standard-day conditions before comparing them.
   ![Raw vs regime-normalized sensor](results/figures/regimes.png)
2. **Features.** For the 14 sensors that carry wear information: current value, 10-cycle mean and standard
   deviation, 20-cycle least-squares slope and an exponentially weighted mean. Every window looks only backwards;
   a unit test checks that deleting future cycles changes nothing.
3. **Target.** RUL capped at 125 cycles (piece-wise linear degradation, the standard for C-MAPSS): early in life
   a healthy engine shows no sign of how long it will last.
4. **Models.** Ridge regression (baseline), histogram gradient boosting on the features, and a 1D convolutional
   network in PyTorch that reads the last 30 cycles of the normalized sensors directly. Plus an ensemble, the
   average of gradient boosting and CNN. Each is trained per dataset and, separately, on all 709 engines.
5. **Validation without leakage.** 5-fold cross-validation grouped by engine (an engine is never in both training
   and validation), scored on the last 150 cycles of each held-out engine, where maintenance decisions are made.
   Normalization statistics and model weights are refit inside every fold. The model for each dataset is chosen
   by this score alone; the NASA test set is used once, for the final numbers.
6. **Uncertainty.** Split-conformal prediction intervals, calibrated on out-of-fold errors, with a separate width
   per range of predicted RUL (errors are small close to failure and large early in life).
7. **Decision.** A maintenance simulation on the run-to-failure training engines, using out-of-fold predictions:
   plan an overhaul when the predicted RUL drops to a threshold, carried out 10 cycles later. It is compared with
   run-to-failure and with the best fixed overhaul interval. A failure costs 10× a planned overhaul. Thresholds
   and intervals are tuned on half of the engines and scored on the other half.

## Experiments and what I learned

### E1. Which model works best?

![Test RMSE for every model and dataset](results/figures/model_comparison.png)

Gradient boosting on the engineered features is the strongest single model on every dataset. The 1D CNN on
its own is 1.5 to 2.8 cycles worse in cross-validation, but it makes different mistakes, so averaging
the two (the ensemble) often helps: cross-validation picked it for FD001 and FD004. Ridge regression, the
linear baseline, is clearly behind: the wear signal is not linear. Differences below about 1 cycle between the
top models are within the noise of these test sets, and the choice never looks at the test set.

<details><summary>All models: CV RMSE / test RMSE / NASA score</summary>

| Model | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| Ridge regression | 16.54 / 15.66 / 382 | 17.80 / 16.21 / 1164 | 17.54 / 16.25 / 467 | 19.72 / 19.18 / 1861 |
| Gradient boosting | 15.10 / 13.17 / 283 | 16.35 / 14.06 / 977 | 14.47 / 14.16 / 375 | 16.75 / 15.10 / 1018 |
| 1D CNN | 16.55 / 14.44 / 357 | 18.09 / 15.53 / 1109 | 17.26 / 15.00 / 568 | 19.18 / 15.44 / 1247 |
| GB + CNN ensemble | 14.74 / 13.12 / 279 | 16.24 / 13.69 / 783 | 14.61 / 13.13 / 345 | 16.92 / 14.52 / 969 |
| Gradient boosting, all data | 14.47 / 13.33 / 356 | **15.93 / 13.96 / 883** | **13.27 / 13.23 / 345** | 16.14 / 14.90 / 961 |
| 1D CNN, all data | 15.96 / 14.67 / 489 | 17.90 / 14.28 / 1082 | 15.93 / 16.37 / 1491 | 17.60 / 15.64 / 1358 |
| GB + CNN ensemble, all data | **14.36 / 13.32 / 351** | 16.06 / 13.16 / 792 | 13.60 / 13.83 / 547 | **15.98 / 14.36 / 987** |

</details>

### E2. Does flight-regime normalization matter?

Gradient boosting with and without per-regime normalization, on the two multi-regime datasets:

| Dataset | CV RMSE without → with | Test RMSE without → with |
|---|---|---|
| FD002 | 19.00 → **16.35** (14% lower) | 16.10 → **14.06** (13% lower) |
| FD004 | 20.44 → **16.75** (18% lower) | 18.72 → **15.10** (19% lower) |

Normalizing per flight regime lowers the error more than any change of model. Without it, the model cannot tell
a change of flight condition from wear, because a sensor jumps far more between regimes than it drifts with age.

### E3. Does more data help?

![One model per dataset vs one model on all engines](results/figures/more_data.png)

Training one model on all 709 engines lowered the cross-validation error of both gradient boosting and the CNN
on all four datasets, by 0.2 to 1.6 cycles, even though the datasets differ in flight conditions and fault
modes. After per-regime normalization they speak the same language, so the extra engines add information
instead of confusion. As a result, the model chosen for every dataset is one trained on all engines. On the test
sets the gain is clear for gradient boosting on FD003 and mixed for the CNN, a reminder that test sets of 100 to
259 engines are noisy.

### E4. Can the uncertainty be trusted?

| | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| 80% interval: coverage | 79% | 80% | 72% | 77% |
| 80% interval: mean width (cycles) | 28 | 31 | 25 | 30 |
| 90% interval: coverage | 89% | 89% | 84% | 89% |
| 90% interval: mean width (cycles) | 37 | 41 | 35 | 40 |

The intervals are close to their target but slightly too narrow: 80% intervals contain the true RUL for
78% of the 707 test engines, 90% intervals for 88%. The gap is largest on FD003 (72%). The
intervals are calibrated on every cycle of the training engines, while each test engine is scored once, at a
random cut-off, so the two situations are not exactly alike. Calibrating on cycles that look like the test
situation is the next fix. Near failure the 80% intervals are tight (about ±4 to ±8 cycles for predictions
under 25) and they widen early in life, which is what a maintenance planner needs.

![Predicted RUL with 80% intervals](results/figures/rul_trajectories.png)

![Predicted vs true RUL for all test engines](results/figures/pred_vs_true.png)

### E5. What is it worth?

![Maintenance cost per 1,000 flights](results/figures/maintenance_cost.png)

| Strategy (all 709 engines) | Failures | Planned overhauls | Life used | Cost per 1,000 flights |
|---|---|---|---|---|
| Run to failure | 709 | 0 | 100% | 44.21 |
| Fixed interval | 6 | 703 | 58% | 8.15 |
| **Prediction-driven** | 6 | 703 | 93% | **5.13** |

The prediction-driven plan has the same number of in-service failures as the best fixed schedule
(6 each, out of 709 engines), but engines fly 93% of their life instead of 58%. So it needs far fewer
overhauls per flight: **37% lower cost** than the best fixed schedule and 88% lower than running
engines to failure. The saving stays positive for every dataset when a failure costs anywhere from 2× to 50× a
planned overhaul (12% to 43%). On FD001 it shrinks at the expensive end, because a cautious fixed schedule
gets harder to beat when failures are very costly.

![Saving vs failure cost](results/figures/cost_sensitivity.png)

## Comparison with published work

Test RMSE on the NASA test sets. These numbers give context, not a leaderboard: papers differ in the RUL cap
(125 or 130), window length and tuning effort, and many report their best run.

| Method | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| **This project** (model chosen by CV) | **13.32** | **13.96** | **13.23** | **14.36** |
| CNN, Babu et al. 2016 | 18.45 | 30.29 | 19.82 | 29.16 |
| LSTM | 16.5 | 18.1 | 15.9 | 17.2 |
| MS-DCNN | 11.44 | 19.35 | 11.67 | 22.22 |
| DA-CNN | 11.78 | 16.95 | 11.56 | 18.23 |

Published values as collected in the comparison table of Chaoub et al.,
[arXiv:2104.05049](https://arxiv.org/abs/2104.05049), and from Babu et al. (DASFAA 2016).

## Limitations

- **Simulated data.** C-MAPSS is a high-fidelity simulation. Real sensors drift, fail and get recalibrated, and
  real maintenance records are messy. Results on a real fleet would be worse.
- **Capped target.** The models cannot tell an engine with 130 cycles left from one with 300. They are built to be
  accurate in the last 125 cycles, where decisions happen.
- **Small test sets.** 100 to 259 engines per dataset, one prediction each: RMSE differences below about 1 cycle
  are within noise.
- **Simple cost model.** Failure = 10× planned overhaul and a fixed lead time. The saving holds over a wide range
  of failure costs (figure above), but real costs are fleet-specific.
- **Light CNN tuning.** One architecture, trained on a laptop CPU. One idea (engine age as an extra input) was
  tried and dropped because it did not improve cross-validation.

**Next steps:** validate on NASA's newer N-CMAPSS data (real flight profiles), try sequence models (LSTM,
transformer) with a proper hyperparameter search inside cross-validation, and train with a loss that punishes
late predictions harder, like the NASA score does.

## Run it yourself

```bash
git clone https://github.com/jeelpatel-de/predictive-maintenance-turbofan.git
cd predictive-maintenance-turbofan
pip install -r requirements-train.txt   # PyTorch CPU: pip install torch --index-url https://download.pytorch.org/whl/cpu

python run_experiments.py    # trains every model, about 35 min on a 4-core laptop CPU, writes results/
python make_figures.py       # redraws results/figures/
python make_excel.py         # rebuilds data/CMAPSS_training_data.xlsx
streamlit run streamlit_app.py   # fleet dashboard (also live at https://jeel-turbofan-fleet-health.streamlit.app)
pytest                       # 18 unit tests (also run by GitHub Actions on every push)
```

`python run_experiments.py --quick` runs a 1-minute smoke test on FD001 only.

Use a trained model (saved to `models/` by `run_experiments.py`):

```python
import sys; sys.path.insert(0, "src")
import joblib
from pdm.data import load_subset

bundle = joblib.load("models/FD004.joblib")    # {"selected": ..., "models": [...]}
_, test = load_subset("FD004")
rul = sum(m.predict(test) for m in bundle["models"]) / len(bundle["models"])   # one value per test cycle
```

## Project structure

```
src/pdm/
  data.py          load C-MAPSS, build RUL targets
  conditions.py    flight-regime detection and per-regime normalization
  features.py      backward-looking rolling features
  windows.py       30-cycle sensor windows for the CNN
  models.py        ridge, gradient boosting, 1D CNN (PyTorch)
  pipeline.py      end-to-end fit/predict, grouped cross-validation
  conformal.py     prediction intervals
  maintenance.py   maintenance strategy simulation and costs
  metrics.py       RMSE, MAE, NASA score, interval coverage
run_experiments.py all experiments, writes results/metrics.json and predictions
make_figures.py    every figure in results/figures/
make_excel.py      the training data and test results as an Excel workbook
streamlit_app.py   fleet health dashboard
tests/             unit tests: no look-ahead, regime mapping, costs, intervals, CNN
MODEL_CARD.md      intended use, evaluation and limits of the models
```

## About

I'm jeel, a mechanical engineer (B.E.) doing an M.Eng. in Interdisciplinary Engineering at Hochschule Trier,
Germany. My background is FEA and product design; I'm building towards AI for engineering: machine learning on
sensor and simulation data. I'm open to Werkstudent and internship roles in Germany.

Data: NASA Prognostics Center of Excellence. Code: MIT license.
