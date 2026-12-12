"""Phase 3-6 & 9: End-to-end training, tuning, baselines, ablation, CQR, SHAP, and predictions.csv."""

from __future__ import annotations

import json
import os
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
from src.evaluate import (
    bootstrap_metric_ci,
    evaluate_point_predictions,
    interval_coverage,
    mean_absolute_error_vec,
    paired_bootstrap_mae_diff,
    pinball_loss,
    plot_model_diagnostics,
)
from src.explain import compute_bootstrap_rank_stability, compute_shap_analysis
from src.features import (
    ABLATION_STAGE_ORDER,
    compute_travel_time_prior,
    compute_vehicle_speed_priors,
    engineer_features,
)
from src.pipeline import (
    ConformalQuantilePredictor,
    build_boosting_pipeline,
    build_spline_poisson_pipeline,
    build_spline_ridge_pipeline,
)


def compute_linear_bootstrap_coefficients(
    train_df: pd.DataFrame,
    vehicle_speeds: Dict[str, float],
    n_boot: int = 500,
) -> List[Dict[str, Any]]:
    """Compute interpretable OLS coefficients with 95% bootstrap CIs on engineered physics features."""
    feat = engineer_features(train_df, vehicle_speeds_kmh=vehicle_speeds).copy()
    feat["log_trips_filled"] = feat["log_courier_trips"].fillna(feat["log_courier_trips"].median())
    feat["bad_weather_filled"] = feat["is_bad_weather"].fillna(0.0)
    feat["dist_x_bad_weather_filled"] = feat["distance_km"] * feat["bad_weather_filled"]

    cols = [
        "restaurant_avg_prep_minutes",
        "distance_km",
        "travel_time_prior",
        "items_count",
        "bad_weather_filled",
        "dist_x_bad_weather_filled",
        "is_dinner_peak",
        "is_lunch_peak",
        "log_trips_filled",
    ]
    X = sm.add_constant(feat[cols].to_numpy(dtype=float))
    y = feat[TARGET_COL].to_numpy(dtype=float)

    base_beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    rng = np.random.default_rng(RANDOM_STATE)
    n = len(y)
    boot = np.empty((n_boot, len(cols) + 1), dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        coef, *_ = np.linalg.lstsq(X[idx], y[idx], rcond=None)
        boot[b] = coef

    names = ["intercept"] + cols
    rows = []
    for j, name in enumerate(names):
        lo, hi = float(np.percentile(boot[:, j], 2.5)), float(np.percentile(boot[:, j], 97.5))
        rows.append(
            {
                "feature": name,
                "coef": float(base_beta[j]),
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
    """Execute Phases 2-9 end-to-end and generate predictions.csv and reports."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    train_raw, test_raw = load_raw_data()

    # Phase 3.1: Strict chronological split inside labeled data
    tr_raw, val_raw, holdout_raw = temporal_split(train_raw)

    # Audit impossible rows in each split; drop impossible/data_error from training only
    tr_classified = classify_delivery_extremes(tr_raw, max_speed_kmh=MAX_URBAN_SPEED_KMH)
    val_classified = classify_delivery_extremes(val_raw, max_speed_kmh=MAX_URBAN_SPEED_KMH)
    ho_classified = classify_delivery_extremes(holdout_raw, max_speed_kmh=MAX_URBAN_SPEED_KMH)

    tr_clean = clean_training_data(tr_raw, drop_impossible=True, max_speed_kmh=MAX_URBAN_SPEED_KMH)
    val_eval = clean_training_data(val_raw, drop_impossible=False, max_speed_kmh=MAX_URBAN_SPEED_KMH)
    ho_eval = clean_training_data(holdout_raw, drop_impossible=False, max_speed_kmh=MAX_URBAN_SPEED_KMH)

    X_tr, y_tr = tr_clean.drop(columns=[TARGET_COL]), tr_clean[TARGET_COL].to_numpy(dtype=float)
    X_val, y_val = val_eval.drop(columns=[TARGET_COL]), val_eval[TARGET_COL].to_numpy(dtype=float)
    X_ho, y_ho = ho_eval.drop(columns=[TARGET_COL]), ho_eval[TARGET_COL].to_numpy(dtype=float)

    # Leakage-free vehicle speed priors from cleaned March-June train
    v_priors_tr = compute_vehicle_speed_priors(tr_clean, max_speed_kmh=MAX_URBAN_SPEED_KMH)

    # Phase 3.2: Three honest baselines (mean, median, physics)
    mean_pred_val = np.full(len(y_val), float(np.mean(y_tr)))
    median_pred_val = np.full(len(y_val), float(np.median(y_tr)))
    phys_pred_val = (
        val_eval["restaurant_avg_prep_minutes"].to_numpy(dtype=float)
        + compute_travel_time_prior(val_eval, v_priors_tr).to_numpy(dtype=float)
    )

    mean_pred_ho = np.full(len(y_ho), float(np.mean(y_tr)))
    median_pred_ho = np.full(len(y_ho), float(np.median(y_tr)))
    phys_pred_ho = (
        ho_eval["restaurant_avg_prep_minutes"].to_numpy(dtype=float)
        + compute_travel_time_prior(ho_eval, v_priors_tr).to_numpy(dtype=float)
    )

    # Phase 4: Model A (Spline + RidgeCV and Spline + PoissonRegressor)
    model_a_ridge = build_spline_ridge_pipeline()
    model_a_ridge.fit(X_tr, y_tr)
    pred_a_ridge_val = np.maximum(model_a_ridge.predict(X_val), 1e-3)
    pred_a_ridge_ho = np.maximum(model_a_ridge.predict(X_ho), 1e-3)

    model_a_poisson = build_spline_poisson_pipeline(alpha=0.5)
    model_a_poisson.fit(X_tr, y_tr)
    pred_a_poisson_val = np.maximum(model_a_poisson.predict(X_val), 1e-3)
    pred_a_poisson_ho = np.maximum(model_a_poisson.predict(X_ho), 1e-3)

    # Phase 4: Model B (HistGradientBoostingRegressor) with TimeSeriesSplit tuning on March-June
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
    best_params = {
        k.replace("model__", ""): v for k, v in search.best_params_.items()
    }
    best_params["loss"] = "absolute_error"

    model_b = build_boosting_pipeline(**best_params)
    model_b.fit(X_tr, y_tr)
    pred_b_val = np.maximum(model_b.predict(X_val), 1e-3)
    pred_b_ho = np.maximum(model_b.predict(X_ho), 1e-3)

    # Also compare squared_error loss variant at best depth/lr on July validation
    l2_params = dict(best_params, loss="squared_error")
    model_b_l2 = build_boosting_pipeline(**l2_params)
    model_b_l2.fit(X_tr, y_tr)
    pred_b_l2_val = np.maximum(model_b_l2.predict(X_val), 1e-3)

    # Paired bootstrap comparisons on validation & August holdout
    paired_a_vs_b_val = paired_bootstrap_mae_diff(y_val, pred_a_ridge_val, pred_b_val, n_boot=BOOTSTRAP_N)
    paired_phys_vs_b_val = paired_bootstrap_mae_diff(y_val, phys_pred_val, pred_b_val, n_boot=BOOTSTRAP_N)
    paired_a_vs_b_ho = paired_bootstrap_mae_diff(y_ho, pred_a_ridge_ho, pred_b_ho, n_boot=BOOTSTRAP_N)
    paired_phys_vs_b_ho = paired_bootstrap_mae_diff(y_ho, phys_pred_ho, pred_b_ho, n_boot=BOOTSTRAP_N)

    # Phase 5: Ablation + Validation Permutation Importance
    forward_ablation, logo_ablation = run_ablation_studies(X_tr, y_tr, X_val, y_val, best_params)
    perm_importance = run_validation_permutation_importance(model_b, X_val, y_val)

    # Phase 6: Quantile regression + CQR calibration
    cqr = ConformalQuantilePredictor(quantiles=QUANTILES, model_params=best_params)
    cqr.fit(X_tr, y_tr)

    # Uncalibrated July predictions & split-July CQR check (first half cal -> second half check)
    q_val_uncal = cqr.predict_quantiles(X_val, apply_cqr=False)
    cov_val_raw = interval_coverage(y_val, q_val_uncal["pi80_low_raw"], q_val_uncal["pi80_high_raw"])

    mid_idx = len(X_val) // 2
    cqr_split = ConformalQuantilePredictor(quantiles=QUANTILES, model_params=best_params)
    cqr_split.models_ = cqr.models_
    adj_july_half = cqr_split.calibrate_cqr(X_val.iloc[:mid_idx], y_val[:mid_idx], alpha=0.2)
    q_val_half2 = cqr_split.predict_quantiles(X_val.iloc[mid_idx:], apply_cqr=True)
    cov_val_half2_cqr = interval_coverage(
        y_val[mid_idx:], q_val_half2["pi80_low_cqr"], q_val_half2["pi80_high_cqr"]
    )

    # Full July calibration -> Honest August holdout CQR evaluation
    adj_july_full = cqr.calibrate_cqr(X_val, y_val, alpha=0.2)
    q_val_cqr = cqr.predict_quantiles(X_val, apply_cqr=True)
    q_ho_cqr = cqr.predict_quantiles(X_ho, apply_cqr=True)

    cov_ho_raw = interval_coverage(y_ho, q_ho_cqr["pi80_low_raw"], q_ho_cqr["pi80_high_raw"])
    cov_ho_cqr = interval_coverage(y_ho, q_ho_cqr["pi80_low_cqr"], q_ho_cqr["pi80_high_cqr"])

    # Evaluate tau=0.8 conservative promise model on July and August
    q80_val_metrics = evaluate_point_predictions(y_val, q_val_cqr["q_0.8"].to_numpy(), n_boot=BOOTSTRAP_N)
    q80_ho_metrics = evaluate_point_predictions(y_ho, q_ho_cqr["q_0.8"].to_numpy(), n_boot=BOOTSTRAP_N)

    # Diagnostic plots (Phase 4-6)
    plot_model_diagnostics(val_eval, y_val, pred_b_val, q_val_cqr, forward_ablation)

    # Phase 7: SHAP Global, Dependence, Interaction, Top-10 Waterfalls, & Bootstrap Rank Stability
    shap_results = compute_shap_analysis(
        model_b, X_tr, y_tr, X_val, y_val, pred_b_val, q_val_cqr
    )
    rank_stability = compute_bootstrap_rank_stability(
        model_b, X_tr, y_tr, X_val, n_boot=IMPORTANCE_BOOTSTRAP_N
    )
    linear_boot_coefs = compute_linear_bootstrap_coefficients(tr_clean, v_priors_tr)

    # Final Refit on ALL cleaned deliveries_train.csv (March-August) for deliveries_test.csv submission
    full_clean = clean_training_data(train_raw, drop_impossible=True, max_speed_kmh=MAX_URBAN_SPEED_KMH)
    X_full, y_full = full_clean.drop(columns=[TARGET_COL]), full_clean[TARGET_COL].to_numpy(dtype=float)

    final_model = build_boosting_pipeline(**best_params)
    final_model.fit(X_full, y_full)
    test_pred_point = np.maximum(final_model.predict(test_raw), 1e-3)

    final_cqr = ConformalQuantilePredictor(quantiles=QUANTILES, model_params=best_params)
    final_cqr.fit(X_full, y_full)
    final_cqr.cqr_adjustment_ = adj_july_full  # Carry calibrated conformal margin from validation
    test_q_preds = final_cqr.predict_quantiles(test_raw, apply_cqr=True)

    # Save exact schema submission predictions.csv
    submission_df = pd.DataFrame(
        {
            ID_COL: test_raw[ID_COL].astype(int),
            "predicted_minutes": np.round(test_pred_point, 4),
        }
    )
    submission_df.to_csv(PREDICTIONS_PATH, index=False)

    # Save detailed test predictions for diagnostics/dashboard
    detailed_test_df = test_raw[[ID_COL, "order_placed_at", "city_zone", "courier_vehicle", "distance_km", "restaurant_avg_prep_minutes"]].copy()
    detailed_test_df["predicted_minutes"] = test_pred_point
    for col in test_q_preds.columns:
        detailed_test_df[col] = test_q_preds[col].to_numpy()
    detailed_test_df.to_csv(DETAILED_TEST_PREDICTIONS_PATH, index=False)

    results = {
        "split_counts": {
            "march_june_raw": int(len(tr_raw)),
            "march_june_cleaned": int(len(tr_clean)),
            "march_june_impossible_dropped": int((tr_classified["extreme_bucket"] == "impossible").sum()),
            "july_val": int(len(val_eval)),
            "july_impossible_present": int((val_classified["extreme_bucket"] == "impossible").sum()),
            "august_holdout": int(len(ho_eval)),
            "august_impossible_present": int((ho_classified["extreme_bucket"] == "impossible").sum()),
            "full_cleaned_for_test_refit": int(len(full_clean)),
            "deliveries_test": int(len(test_raw)),
        },
        "vehicle_speed_priors_kmh": v_priors_tr,
        "best_histgbr_cv_mae": float(-search.best_score_),
        "best_histgbr_params": best_params,
        "july_validation_metrics": {
            "baseline_mean": evaluate_point_predictions(y_val, mean_pred_val),
            "baseline_median": evaluate_point_predictions(y_val, median_pred_val),
            "baseline_physics": evaluate_point_predictions(y_val, phys_pred_val),
            "model_a_spline_ridge": evaluate_point_predictions(y_val, pred_a_ridge_val),
            "model_a_spline_poisson": evaluate_point_predictions(y_val, pred_a_poisson_val),
            "model_b_histgbr_l1": evaluate_point_predictions(y_val, pred_b_val),
            "model_b_histgbr_l2": evaluate_point_predictions(y_val, pred_b_l2_val),
            "conservative_tau_0_8": q80_val_metrics,
        },
        "august_holdout_metrics": {
            "baseline_mean": evaluate_point_predictions(y_ho, mean_pred_ho),
            "baseline_median": evaluate_point_predictions(y_ho, median_pred_ho),
            "baseline_physics": evaluate_point_predictions(y_ho, phys_pred_ho),
            "model_a_spline_ridge": evaluate_point_predictions(y_ho, pred_a_ridge_ho),
            "model_a_spline_poisson": evaluate_point_predictions(y_ho, pred_a_poisson_ho),
            "model_b_histgbr_l1": evaluate_point_predictions(y_ho, pred_b_ho),
            "conservative_tau_0_8": q80_ho_metrics,
        },
        "paired_bootstrap_tests": {
            "july_model_a_minus_model_b": paired_a_vs_b_val,
            "july_physics_minus_model_b": paired_phys_vs_b_val,
            "august_model_a_minus_model_b": paired_a_vs_b_ho,
            "august_physics_minus_model_b": paired_phys_vs_b_ho,
        },
        "uncertainty_quantification": {
            "july_raw_80pct_pi": cov_val_raw,
            "july_half2_cqr_80pct_pi": cov_val_half2_cqr,
            "july_half1_cqr_adjustment_min": float(adj_july_half),
            "july_full_cqr_adjustment_min": float(adj_july_full),
            "august_raw_80pct_pi": cov_ho_raw,
            "august_cqr_80pct_pi": cov_ho_cqr,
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
    for k in ["baseline_mean", "baseline_median", "baseline_physics", "model_a_spline_ridge", "model_a_spline_poisson", "model_b_histgbr_l1"]:
        m = july[k]["mae"]
        print(f"  {k:24s}: {m['estimate']:.3f} [{m['ci_low']:.3f}, {m['ci_high']:.3f}]")
    print("=== AUGUST HOLDOUT MAE (95% CI) ===")
    for k in ["baseline_mean", "baseline_median", "baseline_physics", "model_a_spline_ridge", "model_b_histgbr_l1"]:
        m = aug[k]["mae"]
        print(f"  {k:24s}: {m['estimate']:.3f} [{m['ci_low']:.3f}, {m['ci_high']:.3f}]")
    print("CQR August coverage (raw -> calibrated):",
          res["uncertainty_quantification"]["august_raw_80pct_pi"]["coverage"],
          "->",
          res["uncertainty_quantification"]["august_cqr_80pct_pi"]["coverage"])
