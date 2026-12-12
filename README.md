# DoorDash Delivery-Time Prediction

![CI](https://github.com/InjamamKarim/Delivery-Time-Prediction-for-DoorDash/actions/workflows/ci.yml/badge.svg)

Physics-informed, leak-free delivery duration (`delivery_minutes`) modeling, conformalized uncertainty quantification (CQR), and SHAP explainability on 10,000 chronological food delivery orders (March–August 2025).

---

## Decision Memo (Phase 0)

DoorDash currently displays a flat average ETA. Late deliveries cause customer refunds and churn, whereas modest early arrivals carry minimal cost. The model must predict `delivery_minutes` at order placement using only pre-placement information (`restaurant_avg_prep_minutes`, `distance_km`, `items_count`, `order_subtotal`, `courier_vehicle`, `courier_trips_completed`, `weather`, `city_zone`, `cuisine`, and `order_placed_at`). While point accuracy is measured in MAE (minutes), operational cost is asymmetric: under-prediction (promising too early) is worse than over-prediction. Therefore, we evaluate both L1 point accuracy (MAE) and pinball loss at $\tau = 0.8$, calibrate 80% prediction intervals via Conformalized Quantile Regression (CQR), and test whether static `restaurant_avg_prep_minutes` exhibits staleness or missing restaurant-day variance.

### Executive Summary for Product Managers

**What drives delivery time:**  
Delivery time is governed primarily by route distance divided by vehicle speed (`travel_time_prior`, adding ~2.5–4.8 minutes per km depending on bike/scooter/car assignment) and restaurant historical prep time (`restaurant_avg_prep_minutes`, ~1.2 min per nominal prep minute). These base components amplify nonlinearly during lunch (11:30–13:30) and dinner (17:30–20:30) congestion, on large multi-item orders (`prep × items`), and in adverse weather where heavy rain adds `+0.75 min/km` on top of a baseline delay shift. Once these physical mechanisms are encoded, our models cut validation MAE from **7.58 min** (flat mean) and **4.97 min** (pure physics baseline) down to **3.19 min** on July validation and **2.93 min** on the August holdout.

**Where the model fails:**  
Fifty percent of our largest validation errors (`5/10`, up to `+107.7` min residuals) occur on normal-looking orders with typical distance, prep average, and weather, driven by unobserved restaurant-day kitchen backlogs or courier dispatch delays not visible at placement time. Static `restaurant_avg_prep_minutes` has only one fixed value per `restaurant_id` across all six months, and restaurant-level residuals vary sharply across kitchens (ANOVA $F = 4.81, p = 3.50 \times 10^{-75}$). The remaining large residuals stem from rare tail combinations (`1/10`, e.g., 8-item orders at high-prep kitchens) and irreducible order-level randomness (`4/10`, including unusually fast prep).

---

## Validation & Internal Holdout Results (Phases 3–4)

Strict chronological split on `deliveries_train.csv` (`n = 8,000`):
- **Train (March–June 2025):** `5,288` raw rows $\rightarrow$ `5,257` cleaned rows after dropping `31` physically impossible rows (`delivery_minutes < restaurant_avg_prep_minutes + distance_km / 40 km/h * 60`); `0` data errors (`<= 0` or `> 360` min) observed, and all operational extremes (`> Q3 + 3·IQR = 73 min`) retained.
- **Validation (July 2025):** `1,351` rows (evaluated on all rows, including `8` physically fast/impossible recordings, for zero-cherry-picking evaluation).
- **Internal Holdout (August 2025):** `1,361` rows (locked hyperparameters, evaluated once).

| Model | July Val MAE [95% CI] | July RMSE [95% CI] | July Pinball ($\tau=0.8$) | Aug Holdout MAE [95% CI] | Aug Pinball ($\tau=0.8$) | Underpred. Rate (Aug) |
| --- | --- | --- | --- | --- | --- | --- |
| Flat Mean Baseline | 7.581 [7.189, 7.999] | 10.625 [9.351, 11.979] | 3.733 | 7.524 [7.205, 7.863] | 3.652 | 42.8% |
| Flat Median Baseline | 7.554 [7.146, 7.982] | 10.672 [9.363, 12.075] | 4.084 | 7.423 [7.098, 7.778] | 3.966 | 46.5% |
| Physics Baseline (`prep + dist/v_prior`) | 4.975 [4.650, 5.381] | 8.424 [6.538, 10.323] | 2.447 | 4.795 [4.555, 5.060] | 2.322 | 50.4% |
| Model A1: `Spline + RidgeCV` | 3.201 [2.911, 3.558] | 6.693 [4.503, 8.766] | 1.506 | 2.980 [2.804, 3.186] | 1.350 | 41.5% |
| Model A2: `Spline + PoissonRegressor` | 3.488 [3.182, 3.837] | 6.895 [4.819, 8.908] | 1.648 | 3.245 [3.059, 3.456] | 1.473 | 42.2% |
| Model B: `HistGradientBoosting (L2)` | 3.898 [3.577, 4.283] | 7.287 [5.345, 9.198] | 1.786 | — | — | — |
| **Model B: `HistGradientBoosting (L1)`** | **3.191 [2.907, 3.538]** | **6.714 [4.522, 8.809]** | **1.673** | **2.928 [2.754, 3.127]** | **1.496** | **49.0%** |
| Conservative Promise (`Quantile τ = 0.8`) | 3.815 [3.512, 4.164] | 7.085 [5.076, 9.065] | **1.330** | 3.514 [3.323, 3.721] | **1.124** | **25.8%** |

**Paired Bootstrap Comparison (1,000 resamples):**
- `Physics − HistGBR (L1)`: July $\Delta\text{MAE} = +1.784\ [1.591,\ 1.987]$ min ($p < 0.001$); August $\Delta\text{MAE} = +1.867\ [1.665,\ 2.072]$ min ($p < 0.001$).
- `Spline+RidgeCV − HistGBR (L1)`: July $\Delta\text{MAE} = +0.010\ [-0.073,\ +0.101]$ min ($p = 0.784$); August $\Delta\text{MAE} = +0.052\ [-0.031,\ +0.133]$ min ($p = 0.208$). Once physics features and interactions are engineered, a regularized spline linear model matches gradient boosting within 0.05 minutes; we retain `HistGradientBoostingRegressor` for unified quantile intervals and non-parametric interaction capture, while noting `Spline + RidgeCV` as an attractive low-complexity point alternative.

---

## Ablation Study & Feature Importance (Phase 5)

| Stage | Added Feature Group | July Val MAE [95% CI] | $\Delta$MAE vs Previous | LOGO Removal Degradation ($\Delta$MAE) |
| --- | --- | --- | --- | --- |
| 0 | `base` (`prep, distance, items, vehicle`) | 3.671 [3.371, 4.032] | — | +0.065 |
| 1 | `+ temporal` (cyclical hour/dow/month, peaks, weekend) | 3.467 [3.165, 3.814] | **-0.205** | **+0.231** |
| 2 | `+ physics` (`travel_time_prior, prep_ratio, prep×items, prep×dinner`) | 3.444 [3.144, 3.809] | -0.022 | -0.036 |
| 3 | `+ weather_interaction` (`weather, distance×bad_weather`) | 3.247 [2.968, 3.607] | **-0.197** | **+0.180** |
| 4 | `+ courier_experience` (`trips, log_trips, load_per_item`) | 3.202 [2.919, 3.556] | -0.045 | +0.045 |
| 5 | `+ context` (`cuisine, city_zone, order_subtotal`) | 3.191 [2.907, 3.538] | -0.011 | +0.011 |

**Validation Permutation Importance (30 repeats, raw features):**  
`distance_km` (`5.142 ± 0.117`), `restaurant_avg_prep_minutes` (`3.496 ± 0.090`), `courier_vehicle` (`1.027 ± 0.059`), `order_placed_at` (`0.510 ± 0.037`), `items_count` (`0.406 ± 0.040`), `weather` (`0.361 ± 0.030`), `courier_trips_completed` (`0.092 ± 0.023`), and `city_zone` (`0.026 ± 0.007`) are all stable (`mean > std`). By contrast, `order_subtotal` (`0.006 ± 0.010`, std > mean) and `cuisine` (`-0.005 ± 0.003`) add no reliable out-of-sample signal once prep time is known.

![Model Diagnostics and Ablation](reports/figures/fig_04_model_diagnostics_and_ablation.png)

---

## Uncertainty Quantification & CQR Calibration (Phase 6)

Raw quantile tree intervals $[q_{0.1}, q_{0.9}]$ substantially under-cover out of sample:
- **July Validation (Raw 80% PI):** `67.7%` empirical coverage (mean width `7.28 min`) — 12.3 pp below target.
- **July Split-Half CQR Check (Calibrate on July 1–15 $\rightarrow$ Evaluate on July 16–31):** `80.8%` empirical coverage (conformal margin `+1.18 min`, mean width `9.56 min`).
- **August Holdout (Calibrate on Full July $\rightarrow$ Evaluate on August):** Raw `68.2%` $\rightarrow$ **CQR Calibrated `81.6%`** (conformal margin `+1.19 min`, mean width `9.67 min`).

Using the $\tau = 0.8$ quantile prediction as a customer-facing conservative ETA reduces late-delivery rate on the August holdout from `49.0%` (point L1 model) down to **`25.8%`** (`+2.11 min` average buffer) while cutting $\tau=0.8$ pinball loss from `1.496` to **`1.124`**.

![CQR Prediction Intervals](reports/figures/fig_05_cqr_prediction_intervals.png)

---

## Global & Local SHAP Explainability (Phase 7)

> **Causal Disclaimer:** SHAP values describe the trained model's predictions, not the causal effect of interventions. Changing courier assignment or dispatch policy alters the underlying equilibrium in ways observational SHAP cannot predict.

- Top global drivers (all 95% bootstrap CIs on mean $|\text{SHAP}|$ exclude zero): `travel_time_prior` (`4.86m`, rank 1 in `100/100` bootstrap refits), `restaurant_avg_prep_minutes` (`3.63m`, rank 2 in `100/100`), `prep_x_items` (`0.84m`, rank 3 in `94/100`), `hour_cos` (`0.80m`), and `distance_x_bad_weather` (`0.39m`).
- Top SHAP interaction pairs: `restaurant_avg_prep_minutes × travel_time_prior` (`0.377`) and `travel_time_prior × is_bad_weather` (`0.283`).
- Top-10 Validation Residual Taxonomy: `50%` (`5/10`) `missing_feature` (restaurant-day / dispatch shocks), `40%` (`4/10`) `irreducible_noise`, `10%` (`1/10`) `model_limitation` (8-item tail regime).

![Global SHAP Beeswarm](reports/figures/fig_06_shap_beeswarm.png)

---

## Statistical Appendix (Phase 8)

| Hypothesis | Test | Result & Interpretation |
| --- | --- | --- |
| Target error structure (right skew) | MLE Lognormal vs Gamma AIC (`floc=0`) | Lognormal AIC = `59,040.1` vs Gamma AIC = `59,301.5` ($\Delta\text{AIC} = 261.4$); supports multiplicative error structure. |
| Extreme & impossible rows | Physical lower bound `prep + dist/40kmh*60` & IQR/MAD | `46` impossible (`0.58%`), `49` operational extremes (`>73m`, kept), `0` data errors (`<=0` or `>360m`). |
| Nonlinear dependence vs linear | Pearson $r$, Spearman $\rho$, Distance Corr `dcor`, Partial Corr | `distance_km`: $r=0.531$, `dcor=0.589`; partial $r(\text{dist}, y \mid \text{prep}) = 0.608$ ($p \approx 0$). |
| Delivery time differs by `weather` | Kruskal–Wallis + Dunn (Holm) + Cohen's $d$ | $H=146.30, p=1.65 \times 10^{-31}$; clear vs heavy rain $+5.46\text{m}$ ($d=-0.484$); clear vs cloudy $p=0.523$ ($d=0.009$, null). |
| Variance homogeneity across `courier_vehicle` | Levene's test | $F=20.32, p=1.57 \times 10^{-9}$ (heteroscedastic); confirms need for quantile/CQR intervals and exposes distance confounding (bikes receive 0% of orders $>6$ km; NLS speeds: bike `14.3`, scooter `20.3`, car `23.3 km/h`). |
| Distance effect amplified by bad weather | OLS with HC3 robust SE + 500-bootstrap CI | Bad weather interaction `+0.335 min/km` ($p=0.0031$, 95% CI `[0.109, 0.573]`); `heavy_rain × distance` `+0.748 min/km` ($p=0.00013$). |
| Bimodal hourly lunch/dinner peaks | 2nd-harmonic regression $F$-test | $F=37.05, p=9.65 \times 10^{-17}$; confirms two distinct daily congestion peaks. |
| Missingness mechanism (MCAR) | Little's MCAR + Logistic LLR + Point-Biserial | Little's $\chi^2=8.90, \text{df}=17, p=0.9435$; `courier_trips_completed` (4.11% missing, LLR $p=0.969$) and `weather` (2.85%, LLR $p=0.545$) are MCAR; `restaurant_avg_prep_minutes` has 0.0% missingness. |
| Staleness of `restaurant_avg_prep_minutes` | Per-restaurant uniqueness + residual ANOVA | Static value (`max unique = 1` per restaurant across 6 months); residual ANOVA $F=4.81, p=3.50 \times 10^{-75}$ indicates unmodeled restaurant-level prep variance. |
| Model A vs Model B MAE difference | Paired bootstrap on absolute errors ($B=1000$) | July $\Delta=+0.010\ [-0.073, +0.101]$, Aug $\Delta=+0.052\ [-0.031, +0.133]$; both credibly beat Physics baseline by $>1.78\text{m}$ ($p < 0.001$). |
| Feature importance rank stability | 100 bootstrap refits of SHAP mean ranking | `travel_time_prior` rank 1 (`100/100`), `restaurant_avg_prep_minutes` rank 2 (`100/100`), `prep_x_items` rank 3 (`94/100`). |

---

## Three Core Claims Supported by This Repository

1. **Distance and prep time dominate, but their effects are nonlinear and interact with weather and peak hours.** Supported by `dcor > |Pearson|` gaps (`0.589 vs 0.531`), HC3 interaction regression (`heavy_rain × distance = +0.748 min/km`, $p=0.00013$), 2nd-harmonic bimodal test ($F=37.05$), ablation drops (`-0.205m` temporal, `-0.197m` weather interaction), and SHAP dependence/interaction plots (`reports/figures/fig_07_shap_dependence.png`).
2. **The ML pipeline beats the physics baseline by 1.78–1.87 minutes MAE, and the improvement is statistically credible.** Paired bootstrap 95% CIs of `Physics − HistGBR (L1)` exclude zero on both July (`+1.784 [1.591, 1.987]`) and August (`+1.867 [1.665, 2.072]`).
3. **The model's remaining large errors are dominated by missing restaurant-day effects unobservable at placement time.** Static historical `restaurant_avg_prep_minutes` has 1 unique value per kitchen across six months, kitchen residuals differ strongly ($p = 3.5 \times 10^{-75}$), and `50%` of the top-10 worst validation errors are acute delay spikes (`+44` to `+108` min) on routine orders. Capturing historical prep variance and real-time kitchen backlog is the highest-leverage next feature investment.

---

## Project Structure & Reproduction

```text
Delivery-Time-Prediction-for-DoorDash/
├── .github/workflows/ci.yml           # Pytest CI on push/PR
├── Makefile                           # make eda | train | test | app | all
├── README.md
├── requirements.txt
├── pyproject.toml
├── predictions.csv                    # Final test predictions (order_id, predicted_minutes)
├── data/delivery-time-prediction/
│   ├── deliveries_train.csv           # 8,000 labeled orders (Mar-Aug 2025)
│   └── deliveries_test.csv            # 2,000 holdout orders (Mar-Aug 2025)
├── src/
│   ├── config.py                      # Paths, schema, physical speed bounds, seeds
│   ├── data.py                        # Loading, 3-bucket outlier audit, temporal split, data dictionary
│   ├── eda.py                         # Phase 1 EDA + Phase 8 hypothesis tests + figures
│   ├── features.py                    # Physics priors, cyclical encodings, Leakage-free transformer
│   ├── pipeline.py                    # ColumnTransformer + Spline/Ridge/Poisson + HistGBR + CQR
│   ├── evaluate.py                    # MAE, RMSE, pinball loss, CIs, paired bootstrap, diagnostics
│   ├── explain.py                     # SHAP global/dependence/interactions, stability, top-10 errors
│   └── train.py                       # Temporal CV tuning, ablations, CQR, final predictions.csv
├── tests/                             # 11 pytest unit & schema tests
├── notebooks/
│   ├── 01_eda_physics.ipynb           # Executed statistical & physical EDA notebook
│   └── 02_model_comparison.ipynb      # Executed modeling, ablation, CQR, & SHAP notebook
├── reports/
│   ├── data_dictionary.csv
│   ├── eda_stats.json
│   ├── model_results.json
│   ├── test_predictions_detailed.csv  # Test point, tau=0.8 promise, and CQR 80% bounds
│   ├── artifacts/                     # Precomputed validation metadata & SHAP arrays for dashboard
│   └── figures/                       # All static PNG & interactive Plotly HTML charts
└── app/
    └── streamlit_app.py               # Interactive Order Explainer, Global Dashboard, Error Explorer
```

### Reproduce End-to-End

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

make eda     # Run Phase 1 & 8 statistical/physical EDA and save figures + data_dictionary.csv
make train   # Run temporal CV, ablations, CQR calibration, SHAP, and generate predictions.csv
make test    # Run pytest unit & schema tests (11 tests)
make app     # Launch the interactive Streamlit dashboard
```
