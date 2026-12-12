"""Phase 7: Global SHAP, dependence, interaction values, bootstrap rank stability, and top-error waterfalls."""

from __future__ import annotations

import os
from typing import Any, Dict, List

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import matplotlib
import numpy as np
import pandas as pd
import shap
from sklearn.base import clone

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import (
    ARTIFACTS_DIR,
    FIGURES_DIR,
    IMPORTANCE_BOOTSTRAP_N,
    RANDOM_STATE,
    REPORTS_DIR,
)
from src.pipeline import get_transformed_feature_names


def _transform_to_df(pipeline, X_raw: pd.DataFrame, feature_names: List[str]) -> pd.DataFrame:
    """Apply FeatureEngineer + ColumnTransformer and return a named DataFrame."""
    X_feat = pipeline.named_steps["features"].transform(X_raw)
    X_arr = pipeline.named_steps["prep"].transform(X_feat)
    return pd.DataFrame(X_arr, columns=feature_names, index=X_raw.index)


def _classify_error_source(
    row: pd.Series,
    residual: float,
    pi_width: float,
    rest_mean_resid: float,
    top_shap_feature: str,
) -> Dict[str, str]:
    """Classify a large residual into missing_feature, model_limitation, or irreducible_noise."""
    abs_res = abs(residual)
    is_extreme_feature = (
        row["distance_km"] > 8.5
        or row["items_count"] >= 6
        or str(row.get("weather", "")) == "heavy_rain"
    )
    has_rest_shock = abs(rest_mean_resid) > 8.0 and np.sign(rest_mean_resid) == np.sign(residual)

    if residual > max(2.2 * pi_width, 28.0) and not is_extreme_feature:
        category = "missing_feature"
        reason = (
            "Severe positive delay spike despite normal distance/prep/weather features, "
            "pointing to unobserved restaurant-day kitchen backup or courier dispatch delay."
        )
    elif has_rest_shock:
        category = "missing_feature"
        reason = (
            f"Restaurant exhibits persistent residual bias ({rest_mean_resid:+.1f} min) beyond "
            "static historical restaurant_avg_prep_minutes (missing dynamic prep variance/backlog)."
        )
    elif is_extreme_feature and abs_res > 18.0:
        category = "model_limitation"
        reason = (
            f"Tail-regime order (distance={row['distance_km']:.1f} km, items={int(row['items_count'])}, "
            f"weather={row.get('weather', 'missing')}); sparse training support near {top_shap_feature} tail."
        )
    else:
        category = "irreducible_noise"
        reason = (
            "Moderate-large residual within typical covariate support and no systematic restaurant "
            "bias; reflects unobservable order-level stochasticity."
        )
    return {"category": category, "reason": reason}


def compute_shap_analysis(
    pipeline,
    X_train_raw: pd.DataFrame,
    y_train: pd.Series | np.ndarray,
    X_val_raw: pd.DataFrame,
    y_val: pd.Series | np.ndarray,
    y_val_pred: np.ndarray,
    q_preds: pd.DataFrame,
) -> Dict[str, Any]:
    """Compute global SHAP values, bootstrap mean-|SHAP| CIs, interactions, and top-10 error waterfalls."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    feature_names = get_transformed_feature_names(pipeline, X_train_raw)
    X_val_t = _transform_to_df(pipeline, X_val_raw, feature_names)
    model = pipeline.named_steps["model"]

    explainer = shap.TreeExplainer(model)
    shap_values = np.asarray(explainer.shap_values(X_val_t), dtype=float)
    base_value = float(np.atleast_1d(explainer.expected_value)[0])

    # Bootstrap 95% CI for mean(|SHAP|)
    rng = np.random.default_rng(RANDOM_STATE)
    n_val = len(X_val_t)
    abs_shap = np.abs(shap_values)
    boot_means = np.empty((400, len(feature_names)), dtype=float)
    for b in range(400):
        idx = rng.integers(0, n_val, size=n_val)
        boot_means[b] = abs_shap[idx].mean(axis=0)

    mean_abs = abs_shap.mean(axis=0)
    ci_lo = np.percentile(boot_means, 2.5, axis=0)
    ci_hi = np.percentile(boot_means, 97.5, axis=0)

    shap_summary = []
    for j, name in enumerate(feature_names):
        shap_summary.append(
            {
                "feature": name,
                "mean_abs_shap": float(mean_abs[j]),
                "ci95_low": float(ci_lo[j]),
                "ci95_high": float(ci_hi[j]),
                "excludes_zero": bool(ci_lo[j] > 1e-6),
            }
        )
    shap_summary.sort(key=lambda r: r["mean_abs_shap"], reverse=True)

    # 1. Global Beeswarm Plot
    plt.figure(figsize=(10, 6.5))
    shap.summary_plot(shap_values, X_val_t, max_display=15, show=False)
    plt.title(
        "Global SHAP Beeswarm (Validation Set)\n"
        "Note: SHAP values describe model behavior, not causal effects of interventions.",
        fontsize=11,
    )
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig_06_shap_beeswarm.png", dpi=180, bbox_inches="tight")
    plt.close()

    # 2. Dependence Plots for distance_km, restaurant_avg_prep_minutes, and travel_time_prior
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    dep_targets = [
        ("distance_km", "is_bad_weather"),
        ("restaurant_avg_prep_minutes", "is_dinner_peak"),
        ("travel_time_prior", "distance_km"),
    ]
    for ax, (feat, inter_feat) in zip(axes, dep_targets):
        if feat in X_val_t.columns:
            inter_arg = inter_feat if inter_feat in X_val_t.columns else "auto"
            shap.dependence_plot(
                feat,
                shap_values,
                X_val_t,
                interaction_index=inter_arg,
                ax=ax,
                show=False,
            )
            ax.set_title(f"SHAP Dependence: {feat}")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_07_shap_dependence.png", dpi=180)
    plt.close(fig)

    # 3. SHAP Interaction Values on representative validation subset (400 rows)
    sample_n = min(400, n_val)
    sample_idx = rng.choice(n_val, size=sample_n, replace=False)
    X_sub = X_val_t.iloc[sample_idx]
    inter_vals = np.asarray(explainer.shap_interaction_values(X_sub), dtype=float)
    # Off-diagonal interaction strength: 2 * mean(|phi_{i,j}|)
    mean_abs_inter = np.abs(inter_vals).mean(axis=0)
    np.fill_diagonal(mean_abs_inter, 0.0)

    top_pairs = []
    for i in range(len(feature_names)):
        for j in range(i + 1, len(feature_names)):
            val = float(2.0 * mean_abs_inter[i, j])
            if val > 0.02:
                top_pairs.append(
                    {
                        "feature_1": feature_names[i],
                        "feature_2": feature_names[j],
                        "mean_abs_interaction": val,
                    }
                )
    top_pairs.sort(key=lambda r: r["mean_abs_interaction"], reverse=True)

    # Specifically extract distance_km x is_bad_weather / distance_x_bad_weather
    weather_dist_inter = None
    if "distance_km" in feature_names and "is_bad_weather" in feature_names:
        i_d = feature_names.index("distance_km")
        i_w = feature_names.index("is_bad_weather")
        weather_dist_inter = float(2.0 * mean_abs_inter[i_d, i_w])

    # 4. Top-10 Largest Residuals Waterfall & Error Taxonomy
    y_val_arr = np.asarray(y_val, dtype=float)
    residuals = y_val_arr - np.asarray(y_val_pred, dtype=float)
    abs_errors = np.abs(residuals)
    top10_pos = np.argsort(abs_errors)[::-1][:10]

    # Restaurant training residual benchmark for missing-feature diagnosis
    train_pred = pipeline.predict(X_train_raw)
    train_res_df = pd.DataFrame(
        {
            "restaurant_id": X_train_raw["restaurant_id"].to_numpy(),
            "resid": np.asarray(y_train, dtype=float) - train_pred,
        }
    )
    rest_mean_resid_map = train_res_df.groupby("restaurant_id")["resid"].mean().to_dict()

    top10_records = []
    for rank_i, pos in enumerate(top10_pos, start=1):
        row = X_val_raw.iloc[pos]
        sv_row = shap_values[pos]
        top_idx = np.argsort(np.abs(sv_row))[::-1][:5]
        top_contribs = [
            {
                "feature": feature_names[k],
                "shap_value": float(sv_row[k]),
                "feature_value": float(X_val_t.iloc[pos, k]),
            }
            for k in top_idx
        ]
        pi_w = float(q_preds["pi80_high_cqr"].iloc[pos] - q_preds["pi80_low_cqr"].iloc[pos])
        rest_bias = float(rest_mean_resid_map.get(row["restaurant_id"], 0.0))
        tax = _classify_error_source(
            row=row,
            residual=float(residuals[pos]),
            pi_width=pi_w,
            rest_mean_resid=rest_bias,
            top_shap_feature=top_contribs[0]["feature"],
        )
        top10_records.append(
            {
                "rank": rank_i,
                "order_id": int(row["order_id"]),
                "restaurant_id": int(row["restaurant_id"]),
                "actual_minutes": float(y_val_arr[pos]),
                "predicted_minutes": float(y_val_pred[pos]),
                "residual_actual_minus_pred": float(residuals[pos]),
                "abs_error": float(abs_errors[pos]),
                "pi80_low_cqr": float(q_preds["pi80_low_cqr"].iloc[pos]),
                "pi80_high_cqr": float(q_preds["pi80_high_cqr"].iloc[pos]),
                "distance_km": float(row["distance_km"]),
                "restaurant_avg_prep_minutes": float(row["restaurant_avg_prep_minutes"]),
                "items_count": int(row["items_count"]),
                "courier_vehicle": str(row["courier_vehicle"]),
                "weather": str(row["weather"]),
                "city_zone": str(row["city_zone"]),
                "restaurant_train_mean_resid": rest_bias,
                "error_category": tax["category"],
                "taxonomy_reason": tax["reason"],
                "top_shap_contributors": top_contribs,
            }
        )

    # Save waterfall plots for top 4 worst errors in a single clean figure
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    for idx_ax, (ax, pos) in enumerate(zip(axes.flat, top10_pos[:4])):
        rec = top10_records[idx_ax]
        sv_row = shap_values[pos]
        top_k = np.argsort(np.abs(sv_row))[-10:]
        vals = sv_row[top_k]
        names_k = [feature_names[k] for k in top_k]
        colors_k = ["#e45756" if v > 0 else "#4c78a8" for v in vals]
        ax.barh(range(len(vals)), vals, color=colors_k)
        ax.set_yticks(range(len(vals)))
        ax.set_yticklabels(names_k, fontsize=8)
        ax.axvline(0.0, color="black", lw=0.8)
        ax.set_title(
            f"Order {rec['order_id']} ({rec['error_category']})\n"
            f"Actual={rec['actual_minutes']:.1f}m | Pred={rec['predicted_minutes']:.1f}m | Err={rec['residual_actual_minus_pred']:+.1f}m",
            fontsize=9.5,
        )
        ax.set_xlabel("SHAP contribution (minutes)")
    fig.suptitle("Phase 7: Local SHAP Explanations for Largest Validation Errors", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_08_top_error_waterfalls.png", dpi=180)
    plt.close(fig)

    # Also generate native SHAP waterfall PNG for the #1 worst residual
    exp_obj = shap.Explanation(
        values=shap_values[top10_pos[0]],
        base_values=base_value,
        data=X_val_t.iloc[top10_pos[0]].to_numpy(),
        feature_names=feature_names,
    )
    plt.figure(figsize=(9.5, 5.5))
    shap.plots.waterfall(exp_obj, max_display=12, show=False)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig_08b_worst_order_waterfall.png", dpi=180, bbox_inches="tight")
    plt.close()

    # Save precomputed validation explainability bundle for Streamlit app
    val_app_df = X_val_raw.copy()
    val_app_df["actual_minutes"] = y_val_arr
    val_app_df["predicted_minutes"] = np.asarray(y_val_pred, dtype=float)
    val_app_df["abs_error"] = abs_errors
    val_app_df["residual"] = residuals
    for col in q_preds.columns:
        val_app_df[col] = q_preds[col].to_numpy()
    top_feat_idx = np.argmax(np.abs(shap_values), axis=1)
    val_app_df["top_shap_feature"] = [feature_names[j] for j in top_feat_idx]
    val_app_df["top_shap_value"] = [float(shap_values[i, top_feat_idx[i]]) for i in range(n_val)]
    val_app_df.to_csv(ARTIFACTS_DIR / "val_predictions_and_meta.csv", index=False)

    np.savez_compressed(
        ARTIFACTS_DIR / "val_shap_bundle.npz",
        shap_values=shap_values,
        X_transformed=X_val_t.to_numpy(dtype=float),
        feature_names=np.array(feature_names, dtype=object),
        base_value=np.array([base_value], dtype=float),
        order_ids=X_val_raw["order_id"].to_numpy(dtype=np.int64),
    )

    taxonomy_counts = pd.Series([r["error_category"] for r in top10_records]).value_counts().to_dict()
    return {
        "shap_base_value": base_value,
        "global_shap_summary": shap_summary,
        "top_shap_interactions": top_pairs[:12],
        "distance_bad_weather_shap_interaction": weather_dist_inter,
        "top10_error_taxonomy_counts": {str(k): int(v) for k, v in taxonomy_counts.items()},
        "top10_errors": top10_records,
        "causal_disclaimer": "SHAP values describe the model's behavior, not the causal effect of interventions.",
    }


def compute_bootstrap_rank_stability(
    pipeline,
    X_train_raw: pd.DataFrame,
    y_train: pd.Series | np.ndarray,
    X_val_raw: pd.DataFrame,
    n_boot: int = IMPORTANCE_BOOTSTRAP_N,
) -> List[Dict[str, Any]]:
    """Refit the tree regressor on 100 bootstrap samples of train and track SHAP importance rank stability."""
    feature_names = get_transformed_feature_names(pipeline, X_train_raw)
    X_train_t = _transform_to_df(pipeline, X_train_raw, feature_names).to_numpy(dtype=float)
    X_val_t = _transform_to_df(pipeline, X_val_raw, feature_names).to_numpy(dtype=float)
    y_train_arr = np.asarray(y_train, dtype=float)

    rng = np.random.default_rng(RANDOM_STATE)
    val_sub = X_val_t[rng.choice(len(X_val_t), size=min(250, len(X_val_t)), replace=False)]

    n_train = len(X_train_t)
    n_feats = len(feature_names)
    ranks = np.empty((n_boot, n_feats), dtype=int)

    base_model = pipeline.named_steps["model"]
    for b in range(n_boot):
        idx = rng.integers(0, n_train, size=n_train)
        m_b = clone(base_model)
        m_b.set_params(random_state=RANDOM_STATE + b)
        m_b.fit(X_train_t[idx], y_train_arr[idx])
        sv = np.abs(shap.TreeExplainer(m_b).shap_values(val_sub)).mean(axis=0)
        # Rank 1 = most important
        order = np.argsort(-sv)
        r_vec = np.empty(n_feats, dtype=int)
        r_vec[order] = np.arange(1, n_feats + 1)
        ranks[b] = r_vec

    stability = []
    for j, name in enumerate(feature_names):
        r_j = ranks[:, j]
        stability.append(
            {
                "feature": name,
                "mean_rank": float(np.mean(r_j)),
                "std_rank": float(np.std(r_j, ddof=1)),
                "min_rank": int(np.min(r_j)),
                "max_rank": int(np.max(r_j)),
                "rank_1_count": int(np.sum(r_j == 1)),
                "top_3_count": int(np.sum(r_j <= 3)),
                "n_boot": int(n_boot),
            }
        )
    stability.sort(key=lambda r: r["mean_rank"])
    return stability
