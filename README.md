# DoorDash Delivery-Time Prediction: Physics-Structured ETA, Asymmetric Unit Economics & Production ML Architecture

![CI](https://github.com/InjamamKarim/Delivery-Time-Prediction-for-DoorDash/actions/workflows/ci.yml/badge.svg)

> **Executive Headline:** By replacing opaque tree complexity with **domain-structured spatial-modal physics**, **Newsvendor decision-theoretic ETA promises**, and **weather-stratified Mondrian Conformalized Quantile Regression (CQR)**, this system cuts holdout ETA error from **7.51 min** (flat mean) and **4.80 min** (global physics) down to **2.76 min** (within **0.05 min** of the theoretical Gaussian noise floor), cuts severe late deliveries (`>10 min` past quote) by **97.6%** (`12.34%` $\rightarrow$ `0.29%`), and delivers **$811,134 in verified P&L savings per 1M orders** (**$16.2M/year** in a single 20M-order metro) at **10.4 KB** model footprint and **58,000+ orders/sec** batch throughput.

---

## 1. Boardroom Executive Summary (For VPs, General Managers & Shareholders)

### The Business Problem
Showing a flat average ETA at checkout creates a costly two-sided trap:
- **Under-promising (Late Deliveries):** Orders arriving `>10 min` past the promised ETA trigger customer credits/refunds, support contacts, and DashPass churn (`~$4.50` expected loss per severe SLA breach plus `$0.08/min` mild lateness dissatisfaction).
- **Over-promising (Excessive Padding):** Arbitrarily padding ETAs lowers checkout cart conversion (`~$0.025/min` lost contribution margin per minute padded).

### Bottom-Line Financial Impact (Out-of-Sample August Holdout, $n = 1,361$)

| Dispatch / ETA Strategy | Holdout MAE | Late `>5m` | Severe SLA Breach `>10m` | Operational Cost / 1M Orders | Net Savings vs. Status Quo |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Flat Mean (Current Status Quo)** | 7.51 min | 24.54% | 12.34% | $942,516 | — |
| Global Physics Baseline (`prep + dist/v`) | 4.80 min | 16.61% | 3.16% | $387,003 | +$555,513 / 1M |
| Tier 2: Tuned GBDT (`HistGBR L1`, 688 KB) | 2.90 min | 7.57% | 0.51% | $178,635 | +$763,881 / 1M |
| Tier 1 Champion: `Physics-Huber` Point ($\tau=0.50$, 10 KB) | **2.76 min** | 6.32% | 0.37% | $166,157 | +$776,359 / 1M |
| **Recommended Production Policy (`τ* = 0.75` Promise)** | 3.43 min | **1.54%** | **0.29%** | **$131,383** | **+$811,134 / 1M** |

**CFO Stress-Test (3×3 Sensitivity Matrix):** Across every plausible combination of checkout conversion elasticity (`$0.015–$0.040/min`) and severe SLA penalty (`$2.50–$7.50/breach`), the recommended `τ* = 0.75` policy saves **$558K to $1.19M per 1M deliveries** versus status quo — and adds an extra **$12K–$51K per 1M deliveries** purely from switching customer-facing quotes from naive point predictions ($\tau=0.50$) to the Newsvendor profit optimum ($\tau^* = 0.75$, analytically predicted by $\tau^* = \frac{c_{\text{late}}}{c_{\text{late}} + c_{\text{pad}}} = 0.762$).

![Business Unit Economics and Pareto Frontier](reports/figures/fig_09_business_economics_and_pareto.png)

### Four Actionable Levers Operations & Product Can Execute Tomorrow

1. **Rebalance Downtown Fleet Assignment (Cars vs. Scooters):** Empirical spatial-modal speeds expose a 2× urban congestion cliff: **downtown cars average `8.8 km/h` — slower than downtown scooters (`9.6 km/h`)** and half the speed of suburban cars (`17.9 km/h`). Routing short downtown orders (`<3 km`) to scooters/bikes frees cars for suburban long-haul deliveries (`>6 km`, where bikes hold `0%` share).
2. **Pre-Trigger Rush-Hour Kitchen Buffers at Exact Step Cliffs (`11:00` & `18:00`):** Half-hour residual profiling reveals sharp step-function congestion regimes at **`[11:00–14:00)`** (lunch) and **`[18:00–21:00)`** (dinner), during which **kitchen prep time expands multiplicatively by `+25.2%`** (`+0.252 × avg_prep`, $p = 3.4 \times 10^{-21}$). Updating merchant prep padding 15 minutes before 11:00 and 18:00 prevents dasher wait bottlenecks.
3. **Deploy Graded Weather-Distance Pricing & Routing Quotes:** Adverse weather does not add a flat delay — **heavy rain adds `+1.17 min/km`** ($p = 3.5 \times 10^{-29}$), more than **2.2× worse than moderate rain (`+0.53 min/km`)**. Coupling dynamic weather-distance ETAs with **Mondrian (weather-stratified) 80% uncertainty windows** protects storm reliability without inflating clear-weather checkout ETAs.
4. **Redirect Q3 Engineering Budget from Static Restaurant Overrides to Live Kitchen Telemetry:** A naive residual audit suggested massive restaurant-level bias (ANOVA $F = 4.81, p = 3.5 \times 10^{-75}$). **We refuted this as an omitted-variable confounding artifact:** once `city_zone × vehicle` speeds and exact peak windows are controlled, static restaurant bias **completely vanishes** ($F = 0.99, p = 0.506$; Mar–Jun vs. Aug persistence $r = -0.028, p = 0.726$). The remaining `~0.3%–0.9%` extreme tail (`+50` to `+108 min` spikes) are **acute real-time shocks** — proving the highest-ROI next investment is **real-time merchant queue & dasher-accept telemetry**, not static per-restaurant lookup tables.

---

## 2. Scientific & Architectural Critique: Why Parsimonious Physics Beats Brute-Force Trees

A common junior ML trap is reaching immediately for a 500-tree gradient booster with 50 redundant features and heavy iterative imputation. Applying first-principles physics, statistical diagnostics, and cost-aware ML engineering yielded **five major upgrades**:

| Flaw Identified in Baseline ML Approach | Senior DS / ML Engineer Upgrade | Measurable Gain |
| --- | --- | --- |
| **Misspecified Rush Windows:** Hardcoded `[11:30–13:30]` & `[17:30–20:30]` missed step jumps at `11:00`/`18:00` and omitted `prep × lunch_peak`. | Empirically identified exact `[11:00–14:00)` & `[18:00–21:00)` cliffs + unified `prep × peak` (`+25.2%` prep expansion). | Major contributor to `-0.22 min` July MAE drop. |
| **Global Vehicle Speed Prior:** Assumed one speed per vehicle globally (`car = 14.7 km/h`), ignoring 2× downtown vs. suburb speed gap. | Leakage-free Empirical-Bayes `zone × vehicle` speed priors + explicit 15-cell `distance × zone × vehicle` physics basis. | Spatial-modal physics baseline alone drops MAE from `4.80m` $\rightarrow$ `4.06m`. |
| **Binary Weather Collapse + Heavy `IterativeImputer`:** Collapsed rain & heavy rain (`2.2×` slope gap) and ran 30-iter chained BayesianRidge on proven-MCAR data (9 convergence warnings). | Graded `dist × rain` & `dist × heavy_rain` with **MCAR Bayes-optimal prior imputation** ($P(\text{rain}), P(\text{heavy\_rain})$ fitted train-only) + median imputation. | **Zero warnings**, 100× faster preprocessing, unbiased missing-weather quotes. |
| **Confounded Restaurant Bias & Truncated Fast Tail:** Blamed static restaurant bias ($p=10^{-75}$) and dropped 31 rows `< avg_prep + d/40kmh` as "impossible" (confusing *mean* prep with *minimum* prep). | Controlled ANOVA proved zero static restaurant bias ($p=0.506$); fast-tail audit showed 0 true physical impossibilities (`y <= d/60kmh`) and verified `<0.003m` sensitivity. | Prevents wasted Q3 roadmap effort & eliminates left-tail truncation bias. |
| **Miscalibrated Tree CQR (`68%` raw, `9.56m` wide) & Heavy Serving Footprint (`688 KB`, `85 ms` p99):** | **Tier 1 Physics-Huber + Linear Quantile Mondrian CQR:** exact `79.7%` August coverage at **`8.31 min` width** (`13.1%` sharper), **`10.4 KB`**, **`13.3 ms` p99**, **58K ord/s**. | Statistically beats tuned `HistGBR L1` by `-0.133m` ($p<0.001$) at 66× smaller footprint. |

![Step-Change Rush Boundaries and Zone x Vehicle Effective Speeds](reports/figures/fig_03_geometry_and_harmonics.png)

---

## 3. Tiered Model Comparison, Statistical Proof & Bayes Noise Floor

Strict chronological evaluation on `deliveries_train.csv` ($n = 8,000$):
- **Train (March–June 2025):** `5,288` orders (all `0` data errors; fast-tail sensitivity audited and retained to prevent left-tail bias).
- **Validation (July 2025):** `1,351` orders (model selection, ablation, CQR/Mondrian calibration, and $\tau^*$ selection).
- **Locked Holdout (August 2025):** `1,361` orders (untouched during tuning; evaluated once).

| Tier / Model | July Val MAE [95% CI] | Aug Holdout MAE [95% CI] | Aug Pinball ($\tau=0.8$) | Single-Order p99 Latency | Throughput | Artifact Size |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tier 0: Flat Mean Baseline | 7.571 [7.178, 7.990] | 7.508 [7.191, 7.850] | 3.654 | — | — | <1 KB |
| Tier 0: Global Physics (`prep + dist/v`) | 4.975 [4.650, 5.381] | 4.795 [4.555, 5.060] | 2.322 | — | — | <1 KB |
| Tier 0: Spatial-Modal Physics (`prep + dist/v(z,v)`) | 4.249 [3.935, 4.654] | 4.059 [3.842, 4.298] | 1.999 | — | — | <1 KB |
| **Tier 1A: `Physics-Huber` (Champion)** | **2.975 [2.695, 3.322]** | **2.765 [2.587, 2.969]** | 1.431 | **13.28 ms** | **58,253 ord/s** | **10.4 KB** |
| Tier 1B: `Physics-L1 Quantile` ($\tau=0.50$) | 2.979 [2.700, 3.323] | 2.770 [2.594, 2.979] | 1.438 | 19.82 ms | **62,231 ord/s** | **4.2 KB** |
| Tier 1C: `Spline + RidgeCV` | 3.091 [2.806, 3.435] | 2.861 [2.682, 3.068] | 1.320 | 25.46 ms | 40,578 ord/s | 14.1 KB |
| Tier 2: `HistGradientBoosting (L1)` (Tuned) | 3.131 [2.841, 3.478] | 2.898 [2.723, 3.100] | 1.483 | 84.64 ms | 22,561 ord/s | 688.1 KB |
| Tier 3: `Hybrid Physics-Huber + Res-HistGBR` | 2.966 [2.686, 3.321] | 2.761 [2.587, 2.967] | 1.433 | 99.57 ms | 5,912 ord/s | 197.0 KB |
| **Customer Promise Policy (`Physics-QR τ* = 0.75`)** | 3.631 [3.344, 3.987] | 3.431 [3.237, 3.637] | **1.055** | 19.82 ms | 62,231 ord/s | 4.2 KB |
| Conservative Promise (`Physics-QR τ = 0.80`) | 3.842 [3.553, 4.198] | 3.666 [3.467, 3.876] | **1.036** | 19.82 ms | 62,231 ord/s | 4.2 KB |

### Paired Bootstrap Superiority Tests ($B = 1,000$ Resamples) & Bayes Noise Floor
- **`Physics-Huber` vs. Global Physics:** July $\Delta\text{MAE} = +2.000\ [1.806, 2.202]$ min ($p < 0.001$); August $\Delta\text{MAE} = +2.030\ [1.835, 2.228]$ min ($p < 0.001$).
- **`Physics-Huber` vs. Tuned `HistGBR (L1)`:** July $\Delta\text{MAE} = +0.156\ [0.092, 0.220]$ min ($p < 0.001$); August $\Delta\text{MAE} = +0.133\ [0.071, 0.203]$ min ($p < 0.001$). **The 10 KB parsimonious physics model statistically significantly outperforms the 688 KB gradient booster on both splits.**
- **`Physics-Huber` vs. Tier 3 `Hybrid Huber + Res-HistGBR`:** July $\Delta\text{MAE} = +0.009\ [-0.011, +0.029]$ ($p = 0.378$); August $\Delta\text{MAE} = +0.004\ [-0.015, +0.025]$ ($p = 0.718$). Adding a 197 KB residual GBDT adds 7.5× p99 latency with zero statistically credible accuracy gain — confirming **Tier 1A `Physics-Huber`** as the Pareto-dominant production champion.
- **Proximity to Irreducible Bayes Floor:** Normal-regime residual standard deviation on training is $\hat{\sigma} = 3.40\text{ min}$, implying a theoretical Gaussian MAE floor of $\sigma\sqrt{2/\pi} = \mathbf{2.716\text{ min}}$. On non-incident orders (residual $\le 25\text{ min}$, `99.7%` of August), `Physics-Huber` already achieves **`2.606 min` MAE** (July `2.621 min`), proving that virtually all explainable signal in pre-placement features has been extracted.

![ML Engineering Pareto and Mondrian CQR Subgroup Calibration](reports/figures/fig_10_latency_cost_pareto_and_mondrian_cqr.png)

---

## 4. Uncertainty Quantification: Marginal vs. Mondrian (Weather-Stratified) CQR

Raw quantile trees under-cover severely out of sample (`68%` instead of `80%`), forcing wide global conformal padding (`9.56 min`). By contrast, our **Tier 1 Physics-Quantile CQR** is naturally well-calibrated and **13.1% sharper (`8.31 min` vs. `9.56 min`)**:

| Uncertainty Method (August Holdout, Target = 80.0%) | Overall Coverage | Mean Width | Clear (`n=778`) | Rain (`n=166`) | Heavy Rain (`n=63`) | Missing Weather (`n=35`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tier 2 `HistGBR` Raw Quantiles $[q_{0.1}, q_{0.9}]$ | 68.5% | 7.21 min | — | — | — | — |
| Tier 2 `HistGBR` Marginal CQR (`+1.18m` margin) | 81.2% | 9.56 min | — | — | — | — |
| Tier 1 `Physics-QR` Marginal CQR (`-0.21m` margin) | 79.8% | 8.39 min | 79.9% (`8.27m`) | 81.9% (`8.82m`) | 76.2% (`9.29m`) | 62.9% (`8.30m`) |
| **Tier 1 `Physics-QR` Mondrian CQR (Weather-Stratified)** | **79.7%** | **8.31 min** | **79.2% (`8.13m`)** | **82.5% (`9.03m`)** | **77.8% (`9.50m`)** | **68.6% (`8.50m`)** |

Mondrian calibration tightens clear-weather intervals (`8.13 min`) while expanding storm/missing-weather bands (`+1.6 pp` coverage gain in `heavy_rain`, `+5.7 pp` in `missing` weather) without sacrificing marginal sharpness.

![CQR Prediction Intervals](reports/figures/fig_05_cqr_prediction_intervals.png)

---

## 5. Interpretable Physical Elasticities, Ablations & SHAP Audit

Because the Champion model is structured around domain physics, every coefficient maps directly to an operational mechanism (OLS normal-regime HC3 robust SEs & 500-bootstrap 95% CIs):

| Physical Mechanism | Coefficient | HC3 SE | 95% Bootstrap CI | Operational Interpretation |
| --- | ---: | ---: | --- | --- |
| `restaurant_avg_prep_minutes` | **+1.020** | 0.021 | `[+0.983, +1.059]` | ~1:1 pass-through of nominal kitchen prep outside peak hours. |
| `prep_x_peak` (`[11–14)` & `[18–21)`) | **+0.252** | 0.027 | `[+0.201, +0.303]` | Kitchen prep expands **+25.2%** during lunch and dinner rush ($p = 3.4 \times 10^{-21}$). |
| `travel_time_prior_zv` | **+0.738** | 0.008 | `[+0.724, +0.753]` | Spatial-modal `zone × vehicle` travel time prior ($p \approx 0$). |
| `items_count` | **+0.829** | 0.032 | `[+0.765, +0.889]` | Each additional item adds `+0.83 min` packing/prep overhead. |
| `dist_x_rain` | **+0.528** | 0.066 | `[+0.393, +0.659]` | Moderate rain slows transit by `+0.53 min/km` (+`0.75 min` base shift). |
| `dist_x_heavy_rain` | **+1.169** | 0.104 | `[+0.943, +1.359]` | Heavy rain slows transit by **`+1.17 min/km`** (+`1.10 min` base shift). |
| `is_weekend` | **+1.128** | 0.119 | `[+0.896, +1.348]` | Weekend demand adds `+1.13 min` baseline friction. |
| `log_courier_trips_imputed` | **-0.581** | 0.046 | `[-0.665, -0.495]` | Courier learning curve: `10×` more trips saves `~1.34 min` per delivery. |

![Model Diagnostics and Ablation](reports/figures/fig_04_model_diagnostics_and_ablation.png)
![Global SHAP Beeswarm](reports/figures/fig_06_shap_beeswarm.png)

> **Causal Disclaimer:** Observational coefficients and SHAP attributions describe conditional associations in historical dispatch data, not causal treatment effects under counterfactual dispatch reallocation.

---

## 6. Production MLOps Readiness: Drift Monitoring & SUTVA-Safe Switchback A/B Rollout

### Covariate Drift Audit (PSI vs. March–June Reference)
All features across July validation, August holdout, and the 2,000-row production test set (`deliveries_test.csv`) are rock-solid (`PSI < 0.02`, far below the `0.10` alert threshold):
- **July Validation:** `max_PSI = 0.0099` (`STABLE`)
- **August Holdout:** `max_PSI = 0.0174` (`STABLE`)
- **Test Set (`deliveries_test.csv`):** `max_PSI = 0.0083` (`STABLE`)

### Online Experimentation Blueprint (Why Naive A/B Testing Fails at DoorDash)
In a two-sided delivery marketplace, dasher supply and merchant kitchen queues are shared across concurrent orders in the same zone-hour — **order-level randomization violates SUTVA (network interference)** and biases treatment estimates.
- **Randomization Unit:** `1-hour × city_zone` **Switchback blocks** alternating Control (status quo) vs. Treatment (`Physics-Huber` + `τ* = 0.75` promise + Mondrian 80% range).
- **Cluster Design Effect:** At `120 orders/zone-hour` and intracluster correlation $\text{ICC} = 0.03$, the cluster Variance Inflation Factor is $\text{VIF} = 1 + (120 - 1)(0.03) = \mathbf{4.57\times}$.
- **Required Runtime ($\alpha = 0.05$, 80% Power, 5 Zones × 14h/day):**
  - Detecting `-0.20 min` MAE reduction: `39,732 orders/arm` (`332 zone-hours/arm`) $\approx$ **`9.5 days`**.
  - Detecting `-1.5 pp` Severe SLA Breach (`>10m`) drop: `32,676 orders/arm` (`273 zone-hours/arm`) $\approx$ **`7.8 days`**.
- **Launch Guardrails:** Checkout Conversion Rate (non-inferiority `-0.25 pp`), Support Contact Rate per 1K orders, Dasher Wait Time at Merchant, and Adverse-Weather CQR Coverage (`>= 78%`).

---

## 7. Project Structure & Reproducibility

```text
Delivery-Time-Prediction-for-DoorDash/
├── .github/workflows/ci.yml           # Automated pytest CI (19 tests, 0 warnings)
├── Makefile                           # make eda | train | test | app | all
├── README.md                          # Executive memo & ML system design dossier
├── predictions.csv                    # Final Champion test predictions (order_id, predicted_minutes)
├── data/delivery-time-prediction/
│   ├── deliveries_train.csv           # 8,000 labeled orders (Mar–Aug 2025)
│   └── deliveries_test.csv            # 2,000 holdout orders (Mar–Aug 2025)
├── src/
│   ├── config.py                      # Paths, schema, rush boundaries, unit-economics defaults
│   ├── data.py                        # Loading, extreme/fast-tail audit, temporal split, data dictionary
│   ├── eda.py                         # Statistical & physical EDA + controlled restaurant ANOVA refutation
│   ├── features.py                    # Spatial-modal speeds, exact peaks, graded weather, MCAR prior imputation
│   ├── pipeline.py                    # Tier 1 Physics-Huber/QR, Spline, Tier 2 HistGBR, Tier 3 Hybrid, Mondrian CQR
│   ├── economics.py                   # Asymmetric unit-economics engine, Newsvendor tau*, CFO sensitivity matrix
│   ├── monitoring.py                  # Latency/size/throughput benchmarks, PSI/KS drift, Switchback A/B power
│   ├── evaluate.py                    # MAE, RMSE, pinball loss, bootstrap CIs, paired tests, diagnostics
│   ├── explain.py                     # SHAP global/dependence/interactions, bootstrap rank stability, waterfalls
│   └── train.py                       # End-to-end training, evaluation, economics, MLOps & predictions.csv
├── tests/                             # 19 pytest unit, economics, monitoring, leakage & schema tests
├── notebooks/
│   ├── 01_eda_physics.ipynb
│   └── 02_model_comparison.ipynb
├── reports/
│   ├── data_dictionary.csv
│   ├── eda_stats.json
│   ├── model_results.json             # Complete auditable record of all metrics, tests, ROI & MLOps checks
│   ├── test_predictions_detailed.csv  # Test point ETA, optimal promise tau*, tau=0.8, and Mondrian CQR bounds
│   ├── artifacts/                     # Precomputed validation & SHAP arrays for Streamlit Console
│   └── figures/                       # Figures fig_01 .. fig_10 (PNG + interactive HTML)
└── app/
    └── streamlit_app.py               # 5-Tab Executive P&L Simulator, Pareto, SHAP, Drift & Incident Console
```

### Reproduce End-to-End

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

make eda     # Run statistical & physical EDA, controlled restaurant ANOVA, and figures fig_01..fig_03
make train   # Run tiered model benchmarks, Mondrian CQR, P&L optimization, drift/power, SHAP, & predictions.csv
make test    # Run full 19-test pytest suite (zero warnings)
make app     # Launch the 5-tab Executive P&L & ML Engineering Streamlit Console
```
