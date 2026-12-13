"""End-to-end Staff DS & ML Engineering pipeline: tiered models, Mondrian CQR, economics, MLOps, SHAP."""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.inspection import permutation_importance
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit

from src.config import (
    ARTIFACTS_DIR,
    BOOTSTRAP_N,
    DEFAULT_ECONOMICS_CONFIG,
    DETAILED_TEST_PREDICTIONS_PATH,
    ID_COL,
    IMPORTANCE_BOOTSTRAP_N,
    MAX_URBAN_SPEED_KMH,
    PERMUTATION_REPEATS,
    PREDICTIONS_PATH,
    QUANTILES,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COL,
)
from src.data import (
    classify_delivery_extremes,
    clean_training_data,
    load_raw_data,
    temporal_split,
)
from src.economics import (
    compute_order_economics,
    plot_business_economics_and_pareto,
    run_cfo_sensitivity_matrix,
    sweep_promise_quantiles,
)
from src.evaluate import (
    bootstrap_metric_ci,
    evaluate_point_predictions,
    interval_coverage,
    mean_absolute_error_vec,
    paired_bootstrap_mae_diff,
    plot_model_diagnostics,
)
from src.explain import compute_bootstrap_rank_stability, compute_shap_analysis
from src.features import (
    ABLATION_STAGE_ORDER,
    PHYSICS_STRUCTURED_COLS,
    compute_travel_time_prior,
    compute_vehicle_speed_priors,
    compute_zone_vehicle_speed_priors,
    compute_zone_vehicle_travel_time_prior,
    engineer_features,
)
from src.monitoring import (
    benchmark_model_efficiency,
    compute_drift_report,
    compute_subgroup_calibration,
    compute_switchback_experiment_design,
    plot_pareto_and_mondrian,
)
from src.pipeline import (
    ConformalQuantilePredictor,
    build_boosting_pipeline,
    build_hybrid_physics_gbdt_pipeline,
    build_physics_huber_pipeline,
    build_physics_quantile_pipeline,
    build_spline_poisson_pipeline,
    build_spline_ridge_pipeline,
)


def compute_linear_bootstrap_coefficients(
    train_df: pd.DataFrame,
    vehicle_speeds: Dict[str, float],
    zone_vehicle_speeds: Dict[Tuple[str, str], float],
    n_boot: int = 500,
) -> List[Dict[str, Any]]:
    """Compute interpretable OLS + HC3 + bootstrap CIs on the domain-structured physics features."""
    w_obs = train_df["weather"].dropna().astype(str)
    w_priors = {
        "rain": float((w_obs == "rain").mean()) if len(w_obs) else 0.13,
        "heavy_rain": float((w_obs == "heavy_rain").mean()) if len(w_obs) else 0.05,
    }
    med_lt = float(np.median(np.log1p(train_df["courier_trips_completed"].dropna().astype(float))))
    feat = engineer_features(
        train_df,
        vehicle_speeds_kmh=vehicle_speeds,
        zone_vehicle_speeds_kmh=zone_vehicle_speeds,
        weather_priors=w_priors,
        median_log_trips=med_lt,
    )

    # Compact executive-interpretable core terms (excluding 15-cell expansion for concise display)
    cols = [
        "restaurant_avg_prep_minutes",
        "prep_x_peak",
        "travel_time_prior_zv",
        "items_count",
        "is_rain_prob",
        "is_heavy_rain_prob",
        "dist_x_rain",
        "dist_x_heavy_rain",
        "is_lunch_peak",
        "is_dinner_peak",
        "is_weekend",
        "peak_x_downtown",
        "log_courier_trips_imputed",
    ]
    X_df = feat[cols].astype(float)
    y = train_df[TARGET_COL].to_numpy(dtype=float)

    # Exclude extreme >75m incidents for clean normal-regime physical elasticity estimation
    normal_mask = y < 75.0
    X_mat = sm.add_constant(X_df.loc[normal_mask].to_numpy(dtype=float))
    y_norm = y[normal_mask]
    ols_hc3 = sm.OLS(y_norm, X_mat).fit(cov_type="HC3")

    rng = np.random.default_rng(RANDOM_STATE)
    n = len(y_norm)
    boot = np.empty((n_boot, X_mat.shape[1]), dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        coef, *_ = np.linalg.lstsq(X_mat[idx], y_norm[idx], rcond=None)
        boot[b] = coef

    names = ["intercept"] + cols
    rows = []
    for j, name in enumerate(names):
        lo, hi = float(np.percentile(boot[:, j], 2.5)), float(np.percentile(boot[:, j], 97.5))
        rows.append(
            {
                "feature": name,
                "coef": float(ols_hc3.params[j]),
                "hc3_se": float(ols_hc3.bse[j]),
                "hc3_p_value": float(ols_hc3.pvalues[j]),
                "ci95_low": lo,
                "ci95_high": hi,
                "excludes_zero": bool((lo > 0.0) or (hi < 0.0)),
            }
        )
    return rows


def run_ablation_studies(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    best_params: Dict[str, Any],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Phase 5: Forward cumulative feature-group ablation and leave-one-group-out ablation."""
    forward_rows = []
    prev_mae = None
    active_groups: List[str] = []

    for stage_idx, grp in enumerate(ABLATION_STAGE_ORDER):
        active_groups.append(grp)
        pipe = build_boosting_pipeline(feature_groups=list(active_groups), **best_params)
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_val)
        ci = bootstrap_metric_ci(y_val, pred, mean_absolute_error_vec, n_boot=BOOTSTRAP_N)
        delta = None if prev_mae is None else float(ci["estimate"] - prev_mae)
        forward_rows.append(
            {
                "stage": stage_idx,
                "group_added": grp if stage_idx == 0 else f"+ {grp}",
                "active_groups": list(active_groups),
                "val_mae": ci["estimate"],
                "ci_low": ci["ci_low"],
                "ci_high": ci["ci_high"],
                "delta_mae_vs_prev": delta,
            }
        )
        prev_mae = ci["estimate"]

    full_mae = prev_mae
    logo_rows = []
    for grp in ABLATION_STAGE_ORDER:
        reduced = [g for g in ABLATION_STAGE_ORDER if g != grp]
        pipe = build_boosting_pipeline(feature_groups=reduced, **best_params)
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_val)
        ci = bootstrap_metric_ci(y_val, pred, mean_absolute_error_vec, n_boot=BOOTSTRAP_N)
        logo_rows.append(
            {
                "removed_group": grp,
                "val_mae_without_group": ci["estimate"],
                "ci_low": ci["ci_low"],
                "ci_high": ci["ci_high"],
                "degradation_mae": float(ci["estimate"] - float(full_mae)),
            }
        )

    return pd.DataFrame(forward_rows), pd.DataFrame(logo_rows)


def run_validation_permutation_importance(
    pipeline,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    n_repeats: int = PERMUTATION_REPEATS,
) -> List[Dict[str, Any]]:
    """Phase 5: Permutation importance on raw validation inputs (30 repeats) with mean +/- std."""
    raw_cols = [
        "restaurant_avg_prep_minutes",
        "distance_km",
        "items_count",
        "order_subtotal",
        "courier_vehicle",
        "courier_trips_completed",
        "weather",
        "city_zone",
        "cuisine",
        "order_placed_at",
    ]
    perm = permutation_importance(
        pipeline,
        X_val,
        y_val,
        scoring="neg_mean_absolute_error",
        n_repeats=n_repeats,
        random_state=RANDOM_STATE,
    )
    rows = []
    for idx, col in enumerate(X_val.columns):
        if col not in raw_cols:
            continue
        mean_imp = float(perm.importances_mean[idx])
        std_imp = float(perm.importances_std[idx])
        rows.append(
            {
                "feature": str(col),
                "mean_mae_increase": mean_imp,
                "std_mae_increase": std_imp,
                "stable_mean_gt_std": bool(mean_imp > std_imp and mean_imp > 0.0),
            }
        )
    rows.sort(key=lambda r: r["mean_mae_increase"], reverse=True)
    return rows


def run_training_pipeline() -> Dict[str, Any]:
    """Execute full Staff DS & ML Engineering pipeline and save artifacts + predictions.csv."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    train_raw, test_raw = load_raw_data()

    # Strict chronological split inside labeled data
    tr_raw, val_raw, holdout_raw = temporal_split(train_raw)

    # Audit fast-tail / data-error rows; keep fast-tail rows (below mean prep) to avoid left-tail truncation bias
    tr_classified = classify_delivery_extremes(tr_raw, max_speed_kmh=MAX_URBAN_SPEED_KMH)
    val_classified = classify_delivery_extremes(val_raw, max_speed_kmh=MAX_URBAN_SPEED_KMH)
    ho_classified = classify_delivery_extremes(holdout_raw, max_speed_kmh=MAX_URBAN_SPEED_KMH)

    tr_clean = clean_training_data(tr_raw, drop_impossible=False, max_speed_kmh=MAX_URBAN_SPEED_KMH)
    tr_drop_fast = clean_training_data(tr_raw, drop_impossible=True, max_speed_kmh=MAX_URBAN_SPEED_KMH)
    val_eval = clean_training_data(val_raw, drop_impossible=False, max_speed_kmh=MAX_URBAN_SPEED_KMH)
    ho_eval = clean_training_data(holdout_raw, drop_impossible=False, max_speed_kmh=MAX_URBAN_SPEED_KMH)

    X_tr, y_tr = tr_clean.drop(columns=[TARGET_COL]), tr_clean[TARGET_COL].to_numpy(dtype=float)
    X_val, y_val = val_eval.drop(columns=[TARGET_COL]), val_eval[TARGET_COL].to_numpy(dtype=float)
    X_ho, y_ho = ho_eval.drop(columns=[TARGET_COL]), ho_eval[TARGET_COL].to_numpy(dtype=float)

    # Leakage-free global vehicle & spatial-modal (zone x vehicle) speed priors from March-June train
    v_priors_tr = compute_vehicle_speed_priors(tr_clean, max_speed_kmh=MAX_URBAN_SPEED_KMH)
    zv_priors_tr = compute_zone_vehicle_speed_priors(tr_clean, max_speed_kmh=MAX_URBAN_SPEED_KMH)

    # ------------------------------------------------------------------
    # Tier 0: Honest Zero-ML Baselines (Mean, Median, Global Physics, Spatial-Modal Physics)
    # ------------------------------------------------------------------
    mean_pred_val = np.full(len(y_val), float(np.mean(y_tr)))
    median_pred_val = np.full(len(y_val), float(np.median(y_tr)))
    phys_pred_val = (
        val_eval["restaurant_avg_prep_minutes"].to_numpy(dtype=float)
        + compute_travel_time_prior(val_eval, v_priors_tr).to_numpy(dtype=float)
    )
    phys_zv_pred_val = (
        val_eval["restaurant_avg_prep_minutes"].to_numpy(dtype=float)
        + compute_zone_vehicle_travel_time_prior(val_eval, zv_priors_tr, v_priors_tr).to_numpy(dtype=float)
    )

    mean_pred_ho = np.full(len(y_ho), float(np.mean(y_tr)))
    median_pred_ho = np.full(len(y_ho), float(np.median(y_tr)))
    phys_pred_ho = (
        ho_eval["restaurant_avg_prep_minutes"].to_numpy(dtype=float)
        + compute_travel_time_prior(ho_eval, v_priors_tr).to_numpy(dtype=float)
    )
    phys_zv_pred_ho = (
        ho_eval["restaurant_avg_prep_minutes"].to_numpy(dtype=float)
        + compute_zone_vehicle_travel_time_prior(ho_eval, zv_priors_tr, v_priors_tr).to_numpy(dtype=float)
    )

    # ------------------------------------------------------------------
    # Tier 1: Cost-Effective Domain-Structured & Spline Linear Models
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    model_a_huber = build_physics_huber_pipeline(alpha=1.0, epsilon=1.35)
    model_a_huber.fit(X_tr, y_tr)
    fit_huber_s = time.perf_counter() - t0
    pred_a_huber_val = np.maximum(model_a_huber.predict(X_val), 1e-3)
    pred_a_huber_ho = np.maximum(model_a_huber.predict(X_ho), 1e-3)

    # Fast-tail truncation sensitivity audit (keep vs drop 31 fast-tail rows)
    huber_drop_fast = build_physics_huber_pipeline(alpha=1.0, epsilon=1.35)
    huber_drop_fast.fit(
        tr_drop_fast.drop(columns=[TARGET_COL]),
        tr_drop_fast[TARGET_COL].to_numpy(dtype=float),
    )
    fast_tail_sensitivity = {
        "keep_fast_tail_jul_mae": mean_absolute_error_vec(y_val, pred_a_huber_val),
        "drop_fast_tail_jul_mae": mean_absolute_error_vec(y_val, huber_drop_fast.predict(X_val)),
        "keep_fast_tail_aug_mae": mean_absolute_error_vec(y_ho, pred_a_huber_ho),
        "drop_fast_tail_aug_mae": mean_absolute_error_vec(y_ho, huber_drop_fast.predict(X_ho)),
        "keep_fast_tail_aug_bias": float(np.mean(pred_a_huber_ho - y_ho)),
        "drop_fast_tail_aug_bias": float(np.mean(huber_drop_fast.predict(X_ho) - y_ho)),
    }

    t0 = time.perf_counter()
    model_a_l1 = build_physics_quantile_pipeline(quantile=0.5, alpha=1e-4)
    model_a_l1.fit(X_tr, y_tr)
    fit_l1_s = time.perf_counter() - t0
    pred_a_l1_val = np.maximum(model_a_l1.predict(X_val), 1e-3)
    pred_a_l1_ho = np.maximum(model_a_l1.predict(X_ho), 1e-3)

    t0 = time.perf_counter()
    model_a_ridge = build_spline_ridge_pipeline()
    model_a_ridge.fit(X_tr, y_tr)
    fit_ridge_s = time.perf_counter() - t0
    pred_a_ridge_val = np.maximum(model_a_ridge.predict(X_val), 1e-3)
    pred_a_ridge_ho = np.maximum(model_a_ridge.predict(X_ho), 1e-3)

    model_a_poisson = build_spline_poisson_pipeline(alpha=0.5)
    model_a_poisson.fit(X_tr, y_tr)
    pred_a_poisson_val = np.maximum(model_a_poisson.predict(X_val), 1e-3)
    pred_a_poisson_ho = np.maximum(model_a_poisson.predict(X_ho), 1e-3)

    # ------------------------------------------------------------------
    # Tier 2: Non-Parametric GBDT Challenger (TimeSeriesSplit tuned)
    # ------------------------------------------------------------------
    tscv = TimeSeriesSplit(n_splits=5)
    base_b = build_boosting_pipeline(loss="absolute_error", max_iter=350)
    param_dist = {
        "model__learning_rate": [0.01, 0.05, 0.1],
        "model__max_depth": [3, 5, 7],
        "model__min_samples_leaf": [20, 50, 100],
        "model__l2_regularization": [0.0, 0.1, 1.0],
        "model__max_iter": [200, 350, 500],
    }
    search = RandomizedSearchCV(
        estimator=base_b,
        param_distributions=param_dist,
        n_iter=18,
        scoring="neg_mean_absolute_error",
        cv=tscv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    search.fit(X_tr, y_tr)
    best_params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    best_params["loss"] = "absolute_error"

    t0 = time.perf_counter()
    model_b = build_boosting_pipeline(**best_params)
    model_b.fit(X_tr, y_tr)
    fit_b_s = time.perf_counter() - t0
    pred_b_val = np.maximum(model_b.predict(X_val), 1e-3)
    pred_b_ho = np.maximum(model_b.predict(X_ho), 1e-3)

    l2_params = dict(best_params, loss="squared_error")
    model_b_l2 = build_boosting_pipeline(**l2_params)
    model_b_l2.fit(X_tr, y_tr)
    pred_b_l2_val = np.maximum(model_b_l2.predict(X_val), 1e-3)

    # ------------------------------------------------------------------
    # Tier 3: Advanced Hybrid Physics-Huber + Residual HistGBR L1
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    model_c_hybrid = build_hybrid_physics_gbdt_pipeline()
    model_c_hybrid.fit(X_tr, y_tr)
    fit_c_s = time.perf_counter() - t0
    pred_c_val = np.maximum(model_c_hybrid.predict(X_val), 1e-3)
    pred_c_ho = np.maximum(model_c_hybrid.predict(X_ho), 1e-3)

    # ------------------------------------------------------------------
    # Paired Bootstrap Superiority Tests (July & August)
    # ------------------------------------------------------------------
    paired_tests = {
        "july_physics_minus_huber": paired_bootstrap_mae_diff(y_val, phys_pred_val, pred_a_huber_val, n_boot=BOOTSTRAP_N),
        "august_physics_minus_huber": paired_bootstrap_mae_diff(y_ho, phys_pred_ho, pred_a_huber_ho, n_boot=BOOTSTRAP_N),
        "july_histgbr_minus_huber": paired_bootstrap_mae_diff(y_val, pred_b_val, pred_a_huber_val, n_boot=BOOTSTRAP_N),
        "august_histgbr_minus_huber": paired_bootstrap_mae_diff(y_ho, pred_b_ho, pred_a_huber_ho, n_boot=BOOTSTRAP_N),
        "july_huber_minus_hybrid": paired_bootstrap_mae_diff(y_val, pred_a_huber_val, pred_c_val, n_boot=BOOTSTRAP_N),
        "august_huber_minus_hybrid": paired_bootstrap_mae_diff(y_ho, pred_a_huber_ho, pred_c_ho, n_boot=BOOTSTRAP_N),
        "july_model_a_minus_model_b": paired_bootstrap_mae_diff(y_val, pred_a_ridge_val, pred_b_val, n_boot=BOOTSTRAP_N),
        "july_physics_minus_model_b": paired_bootstrap_mae_diff(y_val, phys_pred_val, pred_b_val, n_boot=BOOTSTRAP_N),
        "august_model_a_minus_model_b": paired_bootstrap_mae_diff(y_ho, pred_a_ridge_ho, pred_b_ho, n_boot=BOOTSTRAP_N),
        "august_physics_minus_model_b": paired_bootstrap_mae_diff(y_ho, phys_pred_ho, pred_b_ho, n_boot=BOOTSTRAP_N),
    }

    # Bayes Noise Floor Decomposition (Normal Regime vs Acute ~0.6% Incident Tail)
    tr_res_champ = y_tr - model_a_huber.predict(X_tr)
    val_res_champ = y_val - pred_a_huber_val
    ho_res_champ = y_ho - pred_a_huber_ho
    normal_tr_std = float(np.std(tr_res_champ[tr_res_champ <= 25.0], ddof=1))
    gaussian_mae_floor = float(normal_tr_std * np.sqrt(2.0 / np.pi))
    bayes_noise_floor = {
        "train_incident_rate_gt_25m_resid": float(np.mean(tr_res_champ > 25.0)),
        "july_incident_rate_gt_25m_resid": float(np.mean(val_res_champ > 25.0)),
        "august_incident_rate_gt_25m_resid": float(np.mean(ho_res_champ > 25.0)),
        "normal_regime_residual_sd_min": normal_tr_std,
        "theoretical_gaussian_mae_floor_min": gaussian_mae_floor,
        "champion_july_non_incident_mae_min": float(np.mean(np.abs(val_res_champ[val_res_champ <= 25.0]))),
        "champion_august_non_incident_mae_min": float(np.mean(np.abs(ho_res_champ[ho_res_champ <= 25.0]))),
    }

    # ------------------------------------------------------------------
    # Phase 5: Ablation & Validation Permutation Importance
    # ------------------------------------------------------------------
    forward_ablation, logo_ablation = run_ablation_studies(X_tr, y_tr, X_val, y_val, best_params)
    perm_importance = run_validation_permutation_importance(model_b, X_val, y_val)

    # ------------------------------------------------------------------
    # Phase 6: Uncertainty Quantification — HistGBR CQR vs Physics-Linear Marginal & Mondrian CQR
    # ------------------------------------------------------------------
    # 1) Tier 1 Physics-Linear Quantile CQR + Mondrian CQR (Champion UQ)
    cqr_lin = ConformalQuantilePredictor(
        quantiles=QUANTILES,
        model_params={"alpha": 1e-4},
        backend="linear_quantile",
    )
    cqr_lin.fit(X_tr, y_tr)
    q_val_lin_raw = cqr_lin.predict_quantiles(X_val, apply_cqr=False)
    cov_val_lin_raw = interval_coverage(y_val, q_val_lin_raw["pi80_low_raw"], q_val_lin_raw["pi80_high_raw"])

    mid_idx = len(X_val) // 2
    cqr_lin_split = ConformalQuantilePredictor(quantiles=QUANTILES, backend="linear_quantile")
    cqr_lin_split.models_ = cqr_lin.models_
    adj_lin_july_half = cqr_lin_split.calibrate_cqr(X_val.iloc[:mid_idx], y_val[:mid_idx], alpha=0.2)
    q_val_lin_half2 = cqr_lin_split.predict_quantiles(X_val.iloc[mid_idx:], apply_cqr=True)
    cov_val_lin_half2 = interval_coverage(
        y_val[mid_idx:], q_val_lin_half2["pi80_low_cqr"], q_val_lin_half2["pi80_high_cqr"]
    )

    mondrian_adjs_july = cqr_lin.calibrate_mondrian_cqr(X_val, y_val, alpha=0.2)
    adj_lin_july_full = cqr_lin.cqr_adjustment_
    q_val_lin_cqr = cqr_lin.predict_quantiles(X_val, apply_cqr=True)
    q_ho_lin_cqr = cqr_lin.predict_quantiles(X_ho, apply_cqr=True)

    cov_ho_lin_raw = interval_coverage(y_ho, q_ho_lin_cqr["pi80_low_raw"], q_ho_lin_cqr["pi80_high_raw"])
    cov_ho_lin_marg = interval_coverage(y_ho, q_ho_lin_cqr["pi80_low_cqr"], q_ho_lin_cqr["pi80_high_cqr"])
    cov_ho_lin_mond = interval_coverage(
        y_ho, q_ho_lin_cqr["pi80_low_mondrian"], q_ho_lin_cqr["pi80_high_mondrian"]
    )

    # 2) Tier 2 HistGBR CQR (for honest apples-to-apples comparison)
    cqr_tree = ConformalQuantilePredictor(
        quantiles=(0.1, 0.5, 0.8, 0.9),
        model_params=best_params,
        backend="histgbr",
    )
    cqr_tree.fit(X_tr, y_tr)
    q_val_tree_raw = cqr_tree.predict_quantiles(X_val, apply_cqr=False)
    cov_val_tree_raw = interval_coverage(y_val, q_val_tree_raw["pi80_low_raw"], q_val_tree_raw["pi80_high_raw"])
    adj_tree_july = cqr_tree.calibrate_cqr(X_val, y_val, alpha=0.2)
    q_ho_tree_cqr = cqr_tree.predict_quantiles(X_ho, apply_cqr=True)
    cov_ho_tree_raw = interval_coverage(y_ho, q_ho_tree_cqr["pi80_low_raw"], q_ho_tree_cqr["pi80_high_raw"])
    cov_ho_tree_cqr = interval_coverage(y_ho, q_ho_tree_cqr["pi80_low_cqr"], q_ho_tree_cqr["pi80_high_cqr"])

    # Subgroup calibration audit (August holdout) for Marginal vs Mondrian CQR
    subgroup_cal_august = compute_subgroup_calibration(
        ho_eval, y_ho, pred_a_huber_ho, q_ho_lin_cqr
    )

    # Conservative tau=0.8 metrics (Linear Quantile Champion)
    q80_val_metrics = evaluate_point_predictions(y_val, q_val_lin_cqr["q_0.8"].to_numpy(), n_boot=BOOTSTRAP_N)
    q80_ho_metrics = evaluate_point_predictions(y_ho, q_ho_lin_cqr["q_0.8"].to_numpy(), n_boot=BOOTSTRAP_N)

    # ------------------------------------------------------------------
    # Business Unit Economics & Newsvendor Optimal Promise Quantile
    # ------------------------------------------------------------------
    econ_sweep = sweep_promise_quantiles(
        y_cal=y_val,
        q_preds_cal=q_val_lin_cqr,
        y_eval=y_ho,
        q_preds_eval=q_ho_lin_cqr,
        config=DEFAULT_ECONOMICS_CONFIG,
    )
    opt_tau_col = econ_sweep["selected_optimal_col"]
    pred_opt_promise_val = q_val_lin_cqr[opt_tau_col].to_numpy()
    pred_opt_promise_ho = q_ho_lin_cqr[opt_tau_col].to_numpy()
    opt_promise_val_metrics = evaluate_point_predictions(y_val, pred_opt_promise_val, n_boot=BOOTSTRAP_N)
    opt_promise_ho_metrics = evaluate_point_predictions(y_ho, pred_opt_promise_ho, n_boot=BOOTSTRAP_N)

    august_strategy_econ = {
        "Flat Mean\n(Status Quo)": compute_order_economics(y_ho, mean_pred_ho),
        "Global Physics\nBaseline": compute_order_economics(y_ho, phys_pred_ho),
        "HistGBR (L1)\n(Tier 2)": compute_order_economics(y_ho, pred_b_ho),
        "Physics-Huber\nPoint (τ=0.50)": compute_order_economics(y_ho, pred_a_huber_ho),
        f"Optimal Promise\n(τ*={econ_sweep['selected_optimal_tau']:.2f})": compute_order_economics(
            y_ho, pred_opt_promise_ho
        ),
    }
    cfo_sensitivity = run_cfo_sensitivity_matrix(
        y_true=y_ho,
        pred_optimal_promise=pred_opt_promise_ho,
        pred_flat_baseline=mean_pred_ho,
        pred_point_l1=pred_a_huber_ho,
    )
    plot_business_economics_and_pareto(econ_sweep, august_strategy_econ)

    # ------------------------------------------------------------------
    # ML Engineering Efficiency, PSI Drift & Switchback A/B Power Analysis
    # ------------------------------------------------------------------
    tier_benchmarks = []
    for short_label, full_name, model_obj, fit_s, j_mae, a_mae in [
        ("Physics-Huber (T1)", "Tier 1A: Physics-Huber Robust Linear", model_a_huber, fit_huber_s,
         mean_absolute_error_vec(y_val, pred_a_huber_val), mean_absolute_error_vec(y_ho, pred_a_huber_ho)),
        ("Physics-L1 QR (T1)", "Tier 1B: Physics-L1 Quantile Linear", model_a_l1, fit_l1_s,
         mean_absolute_error_vec(y_val, pred_a_l1_val), mean_absolute_error_vec(y_ho, pred_a_l1_ho)),
        ("Spline+Ridge (T1)", "Tier 1C: Spline + RidgeCV", model_a_ridge, fit_ridge_s,
         mean_absolute_error_vec(y_val, pred_a_ridge_val), mean_absolute_error_vec(y_ho, pred_a_ridge_ho)),
        ("HistGBR L1 (T2)", "Tier 2: HistGradientBoosting (L1)", model_b, fit_b_s,
         mean_absolute_error_vec(y_val, pred_b_val), mean_absolute_error_vec(y_ho, pred_b_ho)),
        ("Hybrid Huber+GBDT (T3)", "Tier 3: Hybrid Physics-Huber + Res-HistGBR", model_c_hybrid, fit_c_s,
         mean_absolute_error_vec(y_val, pred_c_val), mean_absolute_error_vec(y_ho, pred_c_ho)),
    ]:
        eff = benchmark_model_efficiency(model_obj, X_ho, fit_seconds=fit_s)
        eff.update(
            {
                "short_label": short_label,
                "model": full_name,
                "july_mae": float(j_mae),
                "august_mae": float(a_mae),
            }
        )
        tier_benchmarks.append(eff)

    drift_report = compute_drift_report(
        ref_df=tr_clean,
        targets={
            "july_validation": val_eval,
            "august_holdout": ho_eval,
            "deliveries_test": test_raw,
        },
    )

    baseline_abs_err_sd = float(np.std(np.abs(y_ho - phys_pred_ho), ddof=1))
    baseline_sla_rate = float(np.mean((y_ho - mean_pred_ho) > 10.0))
    switchback_design = compute_switchback_experiment_design(
        baseline_mae_std=baseline_abs_err_sd,
        baseline_severe_late_rate=baseline_sla_rate,
        mde_mae_min=0.20,
        mde_severe_late_abs=0.015,
    )

    plot_pareto_and_mondrian(
        tier_benchmarks=tier_benchmarks,
        subgroup_cal_august=subgroup_cal_august,
        bayes_floor_mae=gaussian_mae_floor,
    )

    # Diagnostic plots (Phase 4-6 using Champion Physics-Huber + Linear Mondrian CQR)
    plot_model_diagnostics(val_eval, y_val, pred_a_huber_val, q_val_lin_cqr, forward_ablation)

    # ------------------------------------------------------------------
    # Phase 7: SHAP on GBDT + Exact HC3/Bootstrap Physics Elasticities
    # ------------------------------------------------------------------
    shap_results = compute_shap_analysis(
        model_b, X_tr, y_tr, X_val, y_val, pred_b_val, q_val_lin_cqr
    )
    # Enrich saved validation artifact CSV with champion & optimal promise predictions for dashboard
    val_app_path = ARTIFACTS_DIR / "val_predictions_and_meta.csv"
    val_app_df = pd.read_csv(val_app_path)
    val_app_df["champion_predicted_minutes"] = pred_a_huber_val
    val_app_df["champion_abs_error"] = np.abs(y_val - pred_a_huber_val)
    val_app_df["optimal_promise_minutes"] = pred_opt_promise_val
    val_app_df.to_csv(val_app_path, index=False)

    rank_stability = compute_bootstrap_rank_stability(
        model_b, X_tr, y_tr, X_val, n_boot=IMPORTANCE_BOOTSTRAP_N
    )
    linear_boot_coefs = compute_linear_bootstrap_coefficients(tr_clean, v_priors_tr, zv_priors_tr)

    # ------------------------------------------------------------------
    # Final Champion Refit on ALL deliveries_train.csv (Mar-Aug) -> predictions.csv
    # Champion selection: Tier 1A Physics-Huber (beats GBDT on Jul & Aug, matches Tier 3 within <0.01m
    # at 10x smaller size and sub-millisecond latency).
    # ------------------------------------------------------------------
    full_clean = clean_training_data(train_raw, drop_impossible=False, max_speed_kmh=MAX_URBAN_SPEED_KMH)
    X_full, y_full = full_clean.drop(columns=[TARGET_COL]), full_clean[TARGET_COL].to_numpy(dtype=float)

    final_model = build_physics_huber_pipeline(alpha=1.0, epsilon=1.35)
    final_model.fit(X_full, y_full)
    test_pred_point = np.maximum(final_model.predict(test_raw), 1e-3)

    final_cqr = ConformalQuantilePredictor(
        quantiles=QUANTILES,
        model_params={"alpha": 1e-4},
        backend="linear_quantile",
    )
    final_cqr.fit(X_full, y_full)
    final_cqr.cqr_adjustment_ = adj_lin_july_full
    final_cqr.mondrian_adjustments_ = dict(mondrian_adjs_july)
    test_q_preds = final_cqr.predict_quantiles(test_raw, apply_cqr=True)

    # Save exact schema submission predictions.csv
    submission_df = pd.DataFrame(
        {
            ID_COL: test_raw[ID_COL].astype(int),
            "predicted_minutes": np.round(test_pred_point, 4),
        }
    )
    submission_df.to_csv(PREDICTIONS_PATH, index=False)

    # Save detailed test predictions (point, profit-optimal promise, tau=0.8, marginal & Mondrian CQR bounds)
    detailed_test_df = test_raw[
        [ID_COL, "order_placed_at", "city_zone", "courier_vehicle", "distance_km", "restaurant_avg_prep_minutes", "weather"]
    ].copy()
    detailed_test_df["predicted_minutes"] = test_pred_point
    detailed_test_df["optimal_promise_minutes"] = test_q_preds[opt_tau_col].to_numpy()
    for col in test_q_preds.columns:
        detailed_test_df[col] = test_q_preds[col].to_numpy()
    detailed_test_df.to_csv(DETAILED_TEST_PREDICTIONS_PATH, index=False)

    results = {
        "champion_model": "Tier 1A: Physics-Huber Robust Linear (29 domain-physics terms)",
        "split_counts": {
            "march_june_raw": int(len(tr_raw)),
            "march_june_cleaned": int(len(tr_clean)),
            "march_june_below_mean_prep_bound": int((tr_classified["extreme_bucket"] == "impossible").sum()),
            "july_val": int(len(val_eval)),
            "july_below_mean_prep_bound": int((val_classified["extreme_bucket"] == "impossible").sum()),
            "august_holdout": int(len(ho_eval)),
            "august_below_mean_prep_bound": int((ho_classified["extreme_bucket"] == "impossible").sum()),
            "full_cleaned_for_test_refit": int(len(full_clean)),
            "deliveries_test": int(len(test_raw)),
        },
        "fast_tail_sensitivity_audit": fast_tail_sensitivity,
        "vehicle_speed_priors_kmh": v_priors_tr,
        "zone_vehicle_speed_priors_kmh": {f"{z}__{v}": round(s, 3) for (z, v), s in sorted(zv_priors_tr.items())},
        "best_histgbr_cv_mae": float(-search.best_score_),
        "best_histgbr_params": best_params,
        "bayes_noise_floor": bayes_noise_floor,
        "july_validation_metrics": {
            "baseline_mean": evaluate_point_predictions(y_val, mean_pred_val),
            "baseline_median": evaluate_point_predictions(y_val, median_pred_val),
            "baseline_physics": evaluate_point_predictions(y_val, phys_pred_val),
            "baseline_physics_zone_vehicle": evaluate_point_predictions(y_val, phys_zv_pred_val),
            "model_a_physics_huber": evaluate_point_predictions(y_val, pred_a_huber_val),
            "model_a_physics_l1_qr": evaluate_point_predictions(y_val, pred_a_l1_val),
            "model_a_spline_ridge": evaluate_point_predictions(y_val, pred_a_ridge_val),
            "model_a_spline_poisson": evaluate_point_predictions(y_val, pred_a_poisson_val),
            "model_b_histgbr_l1": evaluate_point_predictions(y_val, pred_b_val),
            "model_b_histgbr_l2": evaluate_point_predictions(y_val, pred_b_l2_val),
            "model_c_hybrid_huber_gbdt": evaluate_point_predictions(y_val, pred_c_val),
            "optimal_promise_tau_star": opt_promise_val_metrics,
            "conservative_tau_0_8": q80_val_metrics,
        },
        "august_holdout_metrics": {
            "baseline_mean": evaluate_point_predictions(y_ho, mean_pred_ho),
            "baseline_median": evaluate_point_predictions(y_ho, median_pred_ho),
            "baseline_physics": evaluate_point_predictions(y_ho, phys_pred_ho),
            "baseline_physics_zone_vehicle": evaluate_point_predictions(y_ho, phys_zv_pred_ho),
            "model_a_physics_huber": evaluate_point_predictions(y_ho, pred_a_huber_ho),
            "model_a_physics_l1_qr": evaluate_point_predictions(y_ho, pred_a_l1_ho),
            "model_a_spline_ridge": evaluate_point_predictions(y_ho, pred_a_ridge_ho),
            "model_a_spline_poisson": evaluate_point_predictions(y_ho, pred_a_poisson_ho),
            "model_b_histgbr_l1": evaluate_point_predictions(y_ho, pred_b_ho),
            "model_c_hybrid_huber_gbdt": evaluate_point_predictions(y_ho, pred_c_ho),
            "optimal_promise_tau_star": opt_promise_ho_metrics,
            "conservative_tau_0_8": q80_ho_metrics,
        },
        "paired_bootstrap_tests": paired_tests,
        "uncertainty_quantification": {
            "july_raw_80pct_pi": cov_val_lin_raw,
            "july_half2_cqr_80pct_pi": cov_val_lin_half2,
            "july_half1_cqr_adjustment_min": float(adj_lin_july_half),
            "july_full_cqr_adjustment_min": float(adj_lin_july_full),
            "july_mondrian_adjustments_min": mondrian_adjs_july,
            "august_raw_80pct_pi": cov_ho_lin_raw,
            "august_cqr_80pct_pi": cov_ho_lin_marg,
            "august_mondrian_cqr_80pct_pi": cov_ho_lin_mond,
            "histgbr_comparison": {
                "july_raw_80pct_pi": cov_val_tree_raw,
                "july_cqr_adjustment_min": float(adj_tree_july),
                "august_raw_80pct_pi": cov_ho_tree_raw,
                "august_cqr_80pct_pi": cov_ho_tree_cqr,
            },
            "august_subgroup_calibration": subgroup_cal_august,
        },
        "business_unit_economics": {
            "quantile_sweep": econ_sweep,
            "august_strategy_comparison": {
                k.replace("\n", " "): v for k, v in august_strategy_econ.items()
            },
            "cfo_sensitivity_matrix": cfo_sensitivity,
        },
        "mlops_readiness": {
            "model_tier_efficiency_benchmarks": tier_benchmarks,
            "covariate_drift_psi_ks": drift_report,
            "switchback_ab_experiment_design": switchback_design,
        },
        "ablation_forward": forward_ablation.to_dict(orient="records"),
        "ablation_leave_one_group_out": logo_ablation.to_dict(orient="records"),
        "validation_permutation_importance": perm_importance,
        "linear_bootstrap_coefficients": linear_boot_coefs,
        "bootstrap_rank_stability": rank_stability,
        "shap_explainability": shap_results,
    }

    with open(REPORTS_DIR / "model_results.json", "w", encoding="utf-8") as f_out:
        json.dump(results, f_out, indent=2, default=str)
    return results


if __name__ == "__main__":
    res = run_training_pipeline()
    july = res["july_validation_metrics"]
    aug = res["august_holdout_metrics"]
    print("=== JULY VALIDATION MAE (95% CI) ===")
    for k in [
        "baseline_mean",
        "baseline_physics",
        "baseline_physics_zone_vehicle",
        "model_a_physics_huber",
        "model_a_physics_l1_qr",
        "model_a_spline_ridge",
        "model_b_histgbr_l1",
        "model_c_hybrid_huber_gbdt",
    ]:
        m = july[k]["mae"]
        print(f"  {k:32s}: {m['estimate']:.3f} [{m['ci_low']:.3f}, {m['ci_high']:.3f}]")
    print("=== AUGUST HOLDOUT MAE (95% CI) ===")
    for k in [
        "baseline_mean",
        "baseline_physics",
        "baseline_physics_zone_vehicle",
        "model_a_physics_huber",
        "model_a_physics_l1_qr",
        "model_a_spline_ridge",
        "model_b_histgbr_l1",
        "model_c_hybrid_huber_gbdt",
    ]:
        m = aug[k]["mae"]
        print(f"  {k:32s}: {m['estimate']:.3f} [{m['ci_low']:.3f}, {m['ci_high']:.3f}]")
    uq = res["uncertainty_quantification"]
    print(
        "Linear Mondrian CQR August coverage / width:",
        round(uq["august_mondrian_cqr_80pct_pi"]["coverage"], 4),
        "/",
        round(uq["august_mondrian_cqr_80pct_pi"]["mean_width"], 2),
        "min (vs HistGBR CQR:",
        round(uq["histgbr_comparison"]["august_cqr_80pct_pi"]["coverage"], 4),
        "/",
        round(uq["histgbr_comparison"]["august_cqr_80pct_pi"]["mean_width"], 2),
        "min)",
    )
    econ = res["business_unit_economics"]
    opt_tau = econ["quantile_sweep"]["selected_optimal_tau"]
    base_cost = econ["august_strategy_comparison"]["Flat Mean (Status Quo)"]["total_cost_per_1m_orders_usd"]
    opt_cost = econ["august_strategy_comparison"][f"Optimal Promise (τ*={opt_tau:.2f})"]["total_cost_per_1m_orders_usd"]
    print(f"Business ROI (Aug Holdout): tau*={opt_tau:.2f} saves ${(base_cost - opt_cost):,.0f} per 1M orders!")
