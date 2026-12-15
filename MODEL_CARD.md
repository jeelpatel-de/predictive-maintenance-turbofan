# Model card: turbofan remaining-useful-life models

## Model details
- **What it predicts:** remaining useful life (RUL) of a turbofan engine, in cycles (flights), capped at 125,
  with an 80% and a 90% prediction interval.
- **Inputs:** the engine's sensor history up to the current cycle: 3 operating settings (used to detect the
  flight regime) and 14 of the 21 sensors. Nothing from the future is used.
- **Models (one per dataset, chosen by cross-validation):**

| Dataset | Selected model | Trained on |
|---|---|---|
| FD001 | GB + CNN ensemble | all 709 training engines |
| FD002 | Gradient boosting | all 709 training engines |
| FD003 | Gradient boosting | all 709 training engines |
| FD004 | GB + CNN ensemble | all 709 training engines |

- **Model families compared:** ridge regression, histogram gradient boosting (scikit-learn 1.5.1, 400 trees,
  learning rate 0.05), a 1D convolutional network in PyTorch (3 convolution layers, 30-cycle input window,
  25 epochs with early stopping on held-out engines), and an ensemble (average of gradient boosting and CNN).
- **Version:** 1.0.0, December 2026. **License:** MIT.

## Intended use
- Portfolio and learning project: a worked example of predictive maintenance on public benchmark data.
- Decision-support demo: ranking engines by urgency and comparing maintenance strategies.
- **Not for** real aircraft or any safety-critical decision. The models were trained on simulated data and have
  not been validated on real engines.

## Training and evaluation data
NASA C-MAPSS (Saxena et al., 2008): 709 training engines (160,359 cycles) that run to failure, and
707 test engines (104,897 cycles) that stop before failure, with NASA's true RUL.

## Evaluation
- **Model choice:** 5-fold cross-validation grouped by engine, scored on the last 150 cycles of each held-out
  engine. All learned steps (normalization statistics, model weights) are refit inside every fold.
- **Final test:** the last recorded cycle of every test engine (NASA protocol), used once.

| Dataset | CV RMSE | Test RMSE | Test MAE | NASA score | 80% interval coverage | 90% interval coverage |
|---|---|---|---|---|---|---|
| FD001 | 14.36 | 13.32 | 9.22 | 351 | 79% | 89% |
| FD002 | 15.93 | 13.96 | 10.29 | 883 | 80% | 89% |
| FD003 | 13.27 | 13.23 | 9.71 | 345 | 72% | 84% |
| FD004 | 15.98 | 14.36 | 10.32 | 987 | 77% | 89% |

Whole fleet (707 test engines): RMSE 13.9, MAE 10.1, 80% coverage 78%,
90% coverage 88%.

## Uncertainty
Intervals come from split-conformal calibration on out-of-fold errors, with a separate width for each range of
predicted RUL (0-25, 25-50, 50-75, 75-100, 100+ cycles). Close to failure the 80% interval is about
9 to 15 cycles wide; early in life it is much wider. Coverage is checked on the test set (table above).

## Known limitations
- **Simulated data.** C-MAPSS is a high-fidelity simulation, not real engine data. Real sensors drift, fail and
  get recalibrated; maintenance history is messy. Performance on a real fleet will be worse.
- **Capped target.** The model cannot tell an engine with 130 cycles left from one with 300. It is built to be
  accurate when it matters: in the last 125 cycles.
- **Late predictions are dangerous.** Predicting more life than an engine has can lead to a failure. The NASA
  score in the table punishes this; any real use needs a safety margin (for example, act on the lower end of
  the interval).
- **Small test sets.** 100 to 259 test engines per dataset: differences below about 1 cycle of RMSE between
  models are within noise.
- **Cost model.** The maintenance study assumes a failure costs 10× a planned overhaul and a 10-cycle lead time.
  The saving stays positive for failure costs from 2× to 50× (see the README), but real costs are fleet-specific.
- **Intervals slightly too narrow.** On the test set, 80% intervals covered 78% of engines and 90% intervals 88%
  (72% and 84% on FD003). Treat them as a guide, not a guarantee.
