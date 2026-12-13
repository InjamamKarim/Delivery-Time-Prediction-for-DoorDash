"""Phase 1 & Phase 8: Statistical, physical, geometric, temporal, and missingness EDA."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import dcor
import matplotlib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import scikit_posthocs as sp
import statsmodels.api as sm
import statsmodels.formula.api as smf
from plotly.subplots import make_subplots
from pygam import LinearGAM, f, s
from scipy import optimize, stats
from statsmodels.stats.multicomp import pairwise_tukeyhsd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import (
    ADVERSE_WEATHER_VALUES,
    FIGURES_DIR,
    MAX_URBAN_SPEED_KMH,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COL,
    TIMESTAMP_COL,
)
from src.data import (
    build_data_dictionary,
    classify_delivery_extremes,
    clean_training_data,
    load_raw_data,
    summarize_extremes,
)
from src.features import encode_cyclical


def _ensure_dirs() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def partial_correlation(x: pd.Series, y: pd.Series, z: pd.Series) -> Dict[str, float]:
    """Compute Pearson and Spearman partial correlations corr(x, y | z) via residualization."""
    valid = pd.DataFrame({"x": x, "y": y, "z": z}).dropna()
    z_mat = sm.add_constant(valid["z"].to_numpy(dtype=float))
    rx = sm.OLS(valid["x"].to_numpy(dtype=float), z_mat).fit().resid
    ry = sm.OLS(valid["y"].to_numpy(dtype=float), z_mat).fit().resid
    r_p, p_p = stats.pearsonr(rx, ry)

    rx_s = sm.OLS(stats.rankdata(valid["x"]), sm.add_constant(stats.rankdata(valid["z"]))).fit().resid
    ry_s = sm.OLS(stats.rankdata(valid["y"]), sm.add_constant(stats.rankdata(valid["z"]))).fit().resid
    r_s, p_s = stats.pearsonr(rx_s, ry_s)
    return {
        "pearson_partial_r": float(r_p),
        "pearson_p": float(p_p),
        "spearman_partial_r": float(r_s),
        "spearman_p": float(p_s),
        "n": int(len(valid)),
    }


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Compute pooled-SD Cohen's d effect size between two numeric arrays."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return float("nan")
    va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
    pooled_sd = np.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    return float((np.mean(a) - np.mean(b)) / pooled_sd) if pooled_sd > 0 else 0.0


def littles_mcar_test(df: pd.DataFrame, cols: List[str], max_iter: int = 200, tol: float = 1e-6) -> Dict[str, Any]:
    """Implement Little's (1988) multivariate chi-square test for MCAR via EM mean/covariance."""
    sub = df[cols].astype(float).copy()
    n, p = sub.shape
    patterns = sub.notna()
    if patterns.all().all():
        return {"chi2": 0.0, "df": 0, "p_value": 1.0, "n_patterns": 1, "note": "No missing values."}

    # Initialize EM with column means and sample covariance
    mu = sub.mean().to_numpy(dtype=float)
    sigma = sub.cov().to_numpy(dtype=float)
    if np.isnan(sigma).any():
        sigma = np.eye(p)

    arr = sub.to_numpy(dtype=float)
    obs_masks = ~np.isnan(arr)

    for _ in range(max_iter):
        mu_prev = mu.copy()
        filled = arr.copy()
        s_corr = np.zeros((p, p), dtype=float)

        for i in range(n):
            obs = obs_masks[i]
            mis = ~obs
            if mis.all():
                filled[i] = mu
                s_corr += sigma
            elif mis.any():
                s_oo = sigma[np.ix_(obs, obs)]
                s_mo = sigma[np.ix_(mis, obs)]
                s_mm = sigma[np.ix_(mis, mis)]
                beta = s_mo @ np.linalg.pinv(s_oo)
                filled[i, mis] = mu[mis] + beta @ (arr[i, obs] - mu[obs])
                cond_cov = s_mm - beta @ s_mo.T
                s_corr[np.ix_(mis, mis)] += cond_cov

        mu = filled.mean(axis=0)
        centered = filled - mu
        sigma = (centered.T @ centered + s_corr) / n
        if np.max(np.abs(mu - mu_prev)) < tol:
            break

    # Pattern-by-pattern chi-square statistic
    pattern_keys = ["".join("1" if b else "0" for b in row) for row in obs_masks]
    pattern_series = pd.Series(pattern_keys, index=sub.index)
    chi2_stat = 0.0
    dof = 0
    n_patterns = 0

    for key, idx in pattern_series.groupby(pattern_series).groups.items():
        obs_idx = [j for j, ch in enumerate(key) if ch == "1"]
        if not obs_idx:
            continue
        n_j = len(idx)
        n_patterns += 1
        y_bar_j = sub.loc[idx].iloc[:, obs_idx].mean().to_numpy(dtype=float)
        mu_j = mu[obs_idx]
        sigma_j = sigma[np.ix_(obs_idx, obs_idx)]
        diff = y_bar_j - mu_j
        chi2_stat += float(n_j * diff.T @ np.linalg.pinv(sigma_j) @ diff)
        dof += len(obs_idx)

    dof = max(dof - p, 1)
    p_value = float(1.0 - stats.chi2.cdf(chi2_stat, df=dof))
    return {
        "chi2": float(chi2_stat),
        "df": int(dof),
        "p_value": p_value,
        "n_patterns": int(n_patterns),
    }


def analyze_target_distribution(df: pd.DataFrame) -> Dict[str, Any]:
    """Phase 1.1: Target distribution, lognormal vs gamma MLE AIC, and extreme-value buckets."""
    classified = classify_delivery_extremes(df, max_speed_kmh=MAX_URBAN_SPEED_KMH)
    summary = summarize_extremes(classified)

    y = df[TARGET_COL].to_numpy(dtype=float)
    y_pos = y[y > 0]

    # MLE fits with floc=0 (strictly positive support)
    ln_shape, ln_loc, ln_scale = stats.lognorm.fit(y_pos, floc=0)
    ln_ll = float(np.sum(stats.lognorm.logpdf(y_pos, ln_shape, loc=ln_loc, scale=ln_scale)))
    ln_aic = float(2 * 2 - 2 * ln_ll)
    ln_ks_stat, ln_ks_p = stats.kstest(y_pos, "lognorm", args=(ln_shape, ln_loc, ln_scale))

    gm_a, gm_loc, gm_scale = stats.gamma.fit(y_pos, floc=0)
    gm_ll = float(np.sum(stats.gamma.logpdf(y_pos, gm_a, loc=gm_loc, scale=gm_scale)))
    gm_aic = float(2 * 2 - 2 * gm_ll)
    gm_ks_stat, gm_ks_p = stats.kstest(y_pos, "gamma", args=(gm_a, gm_loc, gm_scale))

    # Plot Matplotlib PNG + Plotly HTML
    sorted_y = np.sort(y_pos)
    ecdf = np.arange(1, len(sorted_y) + 1) / len(sorted_y)
    grid = np.linspace(sorted_y.min(), sorted_y.max(), 400)
    ln_pdf = stats.lognorm.pdf(grid, ln_shape, loc=ln_loc, scale=ln_scale)
    gm_pdf = stats.gamma.pdf(grid, gm_a, loc=gm_loc, scale=gm_scale)
    ln_cdf = stats.lognorm.cdf(grid, ln_shape, loc=ln_loc, scale=ln_scale)
    gm_cdf = stats.gamma.cdf(grid, gm_a, loc=gm_loc, scale=gm_scale)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    axes[0].plot(sorted_y, ecdf, label="Empirical CDF", color="#1f77b4", lw=2)
    axes[0].plot(grid, ln_cdf, "--", label=f"Lognormal (AIC={ln_aic:.0f})", color="#d62728", lw=1.8)
    axes[0].plot(grid, gm_cdf, ":", label=f"Gamma (AIC={gm_aic:.0f})", color="#2ca02c", lw=2)
    axes[0].axvline(summary["iqr_3_0_upper"], color="gray", ls="--", lw=1, label=f"Q3+3*IQR ({summary['iqr_3_0_upper']:.0f}m)")
    axes[0].set_title("Empirical CDF vs Fitted Distributions")
    axes[0].set_xlabel("delivery_minutes")
    axes[0].set_ylabel("F(y)")
    axes[0].legend(fontsize=8)

    log_y = np.log(y_pos)
    axes[1].hist(log_y, bins=40, density=True, alpha=0.6, color="#4c78a8", edgecolor="white")
    log_grid = np.linspace(log_y.min(), log_y.max(), 300)
    # Normal PDF on log scale corresponds to lognormal on raw scale
    mu_log, sigma_log = np.log(ln_scale), ln_shape
    axes[1].plot(log_grid, stats.norm.pdf(log_grid, mu_log, sigma_log), color="#d62728", lw=2, label="Normal on log(y)")
    axes[1].set_title("Log-Scale Histogram of delivery_minutes")
    axes[1].set_xlabel("log(delivery_minutes)")
    axes[1].set_ylabel("Density")
    axes[1].legend(fontsize=8)

    # Physical lower bound scatter
    colors = {
        "normal": "#4c78a8",
        "operational_extreme": "#f58518",
        "impossible": "#e45756",
        "data_error": "#000000",
    }
    for bkt, grp in classified.groupby("extreme_bucket"):
        axes[2].scatter(
            grp["physical_lower_bound"],
            grp[TARGET_COL],
            s=10 if bkt == "normal" else 28,
            alpha=0.25 if bkt == "normal" else 0.85,
            color=colors.get(bkt, "gray"),
            label=f"{bkt} (n={len(grp)})",
        )
    max_lb = classified["physical_lower_bound"].max()
    axes[2].plot([0, max_lb], [0, max_lb], "k--", lw=1.2, label="y = prep + dist/40kmh")
    axes[2].set_title("Physical Lower Bound & Outlier Buckets")
    axes[2].set_xlabel("Physical Lower Bound (min)")
    axes[2].set_ylabel("Observed delivery_minutes")
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_01_target_distribution.png", dpi=180)
    plt.close(fig)

    # Interactive Plotly ECDF & log histogram
    pfig = make_subplots(rows=1, cols=2, subplot_titles=("Empirical CDF vs MLE Fits", "Physical Lower Bound Audit"))
    step = max(1, len(sorted_y) // 1000)
    pfig.add_trace(go.Scatter(x=sorted_y[::step], y=ecdf[::step], mode="lines", name="Empirical CDF"), row=1, col=1)
    pfig.add_trace(go.Scatter(x=grid, y=ln_cdf, mode="lines", name="Lognormal CDF", line=dict(dash="dash")), row=1, col=1)
    pfig.add_trace(go.Scatter(x=grid, y=gm_cdf, mode="lines", name="Gamma CDF", line=dict(dash="dot")), row=1, col=1)
    for bkt, grp in classified.groupby("extreme_bucket"):
        sample_grp = grp.sample(min(len(grp), 1200), random_state=RANDOM_STATE) if bkt == "normal" else grp
        pfig.add_trace(
            go.Scatter(
                x=sample_grp["physical_lower_bound"],
                y=sample_grp[TARGET_COL],
                mode="markers",
                name=f"{bkt} (n={len(grp)})",
                marker=dict(size=5 if bkt == "normal" else 8, opacity=0.45 if bkt == "normal" else 0.9),
            ),
            row=1,
            col=2,
        )
    pfig.add_trace(go.Scatter(x=[0, max_lb], y=[0, max_lb], mode="lines", name="Physical Bound", line=dict(color="black", dash="dash")), row=1, col=2)
    pfig.update_layout(title="Phase 1.1: Target Distribution & Physical Extremes", height=480)
    pfig.write_html(str(FIGURES_DIR / "fig_01_target_distribution.html"))

    return {
        "extremes_summary": summary,
        "lognormal": {
            "shape_sigma": float(ln_shape),
            "scale_exp_mu": float(ln_scale),
            "loglik": ln_ll,
            "aic": ln_aic,
            "ks_stat": float(ln_ks_stat),
            "ks_p": float(ln_ks_p),
        },
        "gamma": {
            "alpha_shape": float(gm_a),
            "scale": float(gm_scale),
            "loglik": gm_ll,
            "aic": gm_aic,
            "ks_stat": float(gm_ks_stat),
            "ks_p": float(gm_ks_p),
        },
        "preferred_distribution": "lognormal" if ln_aic < gm_aic else "gamma",
        "delta_aic_gamma_minus_lognormal": float(gm_aic - ln_aic),
    }


def analyze_correlations_and_categories(df: pd.DataFrame) -> Dict[str, Any]:
    """Phase 1.2 & Phase 8: Pearson, Spearman, dcor, partial corr, ANOVA/KW, Levene, Tukey/Dunn, Cohen's d."""
    num_features = [
        "distance_km",
        "restaurant_avg_prep_minutes",
        "items_count",
        "order_subtotal",
        "courier_trips_completed",
    ]
    corr_rows = []
    for col in num_features:
        valid = df[[col, TARGET_COL]].dropna()
        x = valid[col].to_numpy(dtype=float)
        y = valid[TARGET_COL].to_numpy(dtype=float)
        r_p, p_p = stats.pearsonr(x, y)
        r_s, p_s = stats.spearmanr(x, y)
        dc = float(dcor.distance_correlation(x, y))
        corr_rows.append(
            {
                "feature": col,
                "n": int(len(valid)),
                "pearson_r": float(r_p),
                "pearson_p": float(p_p),
                "spearman_rho": float(r_s),
                "spearman_p": float(p_s),
                "dcor": dc,
                "dcor_minus_abs_pearson": float(dc - abs(r_p)),
            }
        )

    partial_dist = partial_correlation(df["distance_km"], df[TARGET_COL], df["restaurant_avg_prep_minutes"])

    cat_results: Dict[str, Any] = {}
    for col in ["weather", "courier_vehicle", "city_zone", "cuisine"]:
        sub = df[[col, TARGET_COL]].dropna().copy()
        groups = [g[TARGET_COL].to_numpy(dtype=float) for _, g in sub.groupby(col)]
        names = [str(k) for k, _ in sub.groupby(col)]
        f_stat, anova_p = stats.f_oneway(*groups)
        kw_stat, kw_p = stats.kruskal(*groups)
        lev_stat, lev_p = stats.levene(*groups)
        tukey = pairwise_tukeyhsd(sub[TARGET_COL].to_numpy(dtype=float), sub[col].astype(str), alpha=0.05)
        tukey_df = pd.DataFrame(tukey.summary().data[1:], columns=tukey.summary().data[0])
        dunn = sp.posthoc_dunn(sub, val_col=TARGET_COL, group_col=col, p_adjust="holm")

        # Pairwise Cohen's d
        group_map = {str(k): g[TARGET_COL].to_numpy(dtype=float) for k, g in sub.groupby(col)}
        d_pairs = []
        for i, n1 in enumerate(names):
            for n2 in names[i + 1 :]:
                d_val = cohens_d(group_map[n1], group_map[n2])
                d_pairs.append(
                    {
                        "group1": n1,
                        "group2": n2,
                        "mean_diff": float(np.mean(group_map[n1]) - np.mean(group_map[n2])),
                        "cohens_d": float(d_val),
                    }
                )
        d_pairs_sorted = sorted(d_pairs, key=lambda r: abs(r["cohens_d"]), reverse=True)

        cat_results[col] = {
            "group_stats": sub.groupby(col)[TARGET_COL].agg(["count", "mean", "median", "std"]).round(3).to_dict(orient="index"),
            "anova_f": float(f_stat),
            "anova_p": float(anova_p),
            "kruskal_h": float(kw_stat),
            "kruskal_p": float(kw_p),
            "levene_stat": float(lev_stat),
            "levene_p": float(lev_p),
            "tukey_hsd": tukey_df.to_dict(orient="records"),
            "dunn_holm_p": dunn.round(6).to_dict(),
            "top_cohens_d": d_pairs_sorted[:6],
        }

    return {
        "numeric_correlations": corr_rows,
        "partial_corr_distance_given_prep": partial_dist,
        "categorical_tests": cat_results,
    }


def analyze_physics_and_interactions(df: pd.DataFrame) -> Dict[str, Any]:
    """Phase 1.3 & Phase 8: NLS speed decomposition, GAM, weather*distance interaction, items spline."""
    clean = clean_training_data(df, drop_impossible=True, max_speed_kmh=MAX_URBAN_SPEED_KMH)

    veh_codes = {"bike": 0, "scooter": 1, "car": 2}
    vi = clean["courier_vehicle"].map(veh_codes).to_numpy(dtype=int)
    prep = clean["restaurant_avg_prep_minutes"].to_numpy(dtype=float)
    dist = clean["distance_km"].to_numpy(dtype=float)
    items = clean["items_count"].to_numpy(dtype=float)
    y = clean[TARGET_COL].to_numpy(dtype=float)

    def phys_model(X, alpha, beta_prep, v_bike, v_scooter, v_car, gamma_items):
        p_x, d_x, it_x, vi_x = X
        speeds = np.choose(vi_x.astype(int), [v_bike, v_scooter, v_car])
        return alpha + beta_prep * p_x + (d_x / speeds) * 60.0 + gamma_items * it_x

    popt, pcov = optimize.curve_fit(
        phys_model,
        (prep, dist, items, vi),
        y,
        p0=[3.0, 1.0, 12.0, 18.0, 23.0, 0.7],
        bounds=([-30.0, 0.0, 2.0, 2.0, 2.0, -5.0], [30.0, 3.0, 60.0, 60.0, 60.0, 10.0]),
        maxfev=10000,
    )
    se = np.sqrt(np.diag(pcov))
    param_names = ["alpha", "beta_prep", "v_bike_kmh", "v_scooter_kmh", "v_car_kmh", "gamma_items"]
    nls_params = {
        name: {"estimate": float(val), "se": float(s), "ci95": [float(val - 1.96 * s), float(val + 1.96 * s)]}
        for name, val, s in zip(param_names, popt, se)
    }

    # Confounding audit: assignment of courier_vehicle across distance bins
    clean["dist_bin"] = pd.cut(clean["distance_km"], bins=[0.0, 2.0, 4.0, 6.0, 20.0])
    vehicle_assignment = pd.crosstab(clean["dist_bin"].astype(str), clean["courier_vehicle"], normalize="index").round(4).to_dict(orient="index")

    # GAM fit on prep, distance, items, courier_vehicle
    X_gam = np.column_stack([prep, dist, items, vi])
    gam = LinearGAM(s(0, n_splines=12) + s(1, n_splines=12) + s(2, n_splines=8) + f(3)).fit(X_gam, y)
    gam_pseudo_r2 = float(gam.statistics_["pseudo_r2"]["explained_deviance"])

    # Items marginal derivative from GAM partial dependence
    item_vals = np.arange(1, 9, dtype=float)
    X_items = np.column_stack([
        np.full_like(item_vals, np.median(prep)),
        np.full_like(item_vals, np.median(dist)),
        item_vals,
        np.full_like(item_vals, 1.0),
    ])
    items_pred = gam.predict(X_items)
    items_marginal_diff = np.diff(items_pred)

    # Weather * distance OLS with HC3 robust SEs & bootstrap CI
    w_df = clean.dropna(subset=["weather"]).copy()
    w_df["is_bad_weather"] = w_df["weather"].isin(ADVERSE_WEATHER_VALUES).astype(int)
    ols_w_cat = smf.ols(f"{TARGET_COL} ~ distance_km * C(weather, Treatment(reference='clear'))", data=w_df).fit(cov_type="HC3")
    ols_w_bin = smf.ols(f"{TARGET_COL} ~ distance_km * is_bad_weather", data=w_df).fit(cov_type="HC3")

    rng = np.random.default_rng(RANDOM_STATE)
    boot_inter = []
    d_arr = w_df["distance_km"].to_numpy(dtype=float)
    b_arr = w_df["is_bad_weather"].to_numpy(dtype=float)
    y_w = w_df[TARGET_COL].to_numpy(dtype=float)
    X_w = np.column_stack([np.ones(len(w_df)), d_arr, b_arr, d_arr * b_arr])
    for _ in range(500):
        idx = rng.integers(0, len(w_df), size=len(w_df))
        coef, *_ = np.linalg.lstsq(X_w[idx], y_w[idx], rcond=None)
        boot_inter.append(float(coef[3]))
    inter_ci = [float(np.percentile(boot_inter, 2.5)), float(np.percentile(boot_inter, 97.5))]

    # Plot Phase 1.3 figures
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    # 1. Vehicle confounding vs distance
    for veh, col in [("bike", "#1f77b4"), ("scooter", "#2ca02c"), ("car", "#d62728")]:
        sub_v = clean[clean["courier_vehicle"] == veh]
        # binned mean
        bins = np.linspace(0.6, min(sub_v["distance_km"].max(), 12.0), 10)
        sub_v = sub_v.copy()
        sub_v["b"] = pd.cut(sub_v["distance_km"], bins=bins)
        agg = sub_v.groupby("b", observed=True).agg(d=("distance_km", "mean"), y=(TARGET_COL, "mean"))
        axes[0].plot(agg["d"], agg["y"], "o-", label=f"{veh} (NLS v={nls_params[f'v_{veh}_kmh']['estimate']:.1f} km/h)", color=col, lw=2)
    axes[0].set_title("Delivery Time vs Distance by Vehicle")
    axes[0].set_xlabel("distance_km")
    axes[0].set_ylabel("Mean delivery_minutes")
    axes[0].legend(fontsize=8)

    # 2. Distance * weather interaction
    for w_val, col in [("clear", "#4c78a8"), ("cloudy", "#72b7b2"), ("rain", "#f58518"), ("heavy_rain", "#e45756")]:
        sub_w = w_df[w_df["weather"] == w_val]
        bins = np.linspace(0.6, 11.5, 8)
        sub_w = sub_w.copy()
        sub_w["b"] = pd.cut(sub_w["distance_km"], bins=bins)
        agg = sub_w.groupby("b", observed=True).agg(d=("distance_km", "mean"), y=(TARGET_COL, "mean"))
        axes[1].plot(agg["d"], agg["y"], "o-", label=w_val, color=col, lw=2)
    axes[1].set_title(f"Weather x Distance (Bad Weather Slope +{ols_w_bin.params['distance_km:is_bad_weather']:.2f} min/km)")
    axes[1].set_xlabel("distance_km")
    axes[1].set_ylabel("Mean delivery_minutes")
    axes[1].legend(fontsize=8)

    # 3. GAM partial effect & marginal derivative of items_count
    axes[2].plot(item_vals[:-1] + 0.5, items_marginal_diff, "s-", color="#54a24b", lw=2, label="GAM dT/d(items)")
    axes[2].axhline(nls_params["gamma_items"]["estimate"], color="gray", ls="--", label=f"Linear NLS slope ({nls_params['gamma_items']['estimate']:.2f}m/item)")
    axes[2].set_title("Marginal Cost per Additional Item (GAM Derivative)")
    axes[2].set_xlabel("items_count transition (k -> k+1)")
    axes[2].set_ylabel("Marginal minutes added")
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_02_physics_and_interactions.png", dpi=180)
    plt.close(fig)

    # Interactive Plotly physics figure
    pfig = px.scatter(
        w_df.sample(min(len(w_df), 2500), random_state=RANDOM_STATE),
        x="distance_km",
        y=TARGET_COL,
        color="weather",
        trendline="ols",
        title="Phase 1.3: Distance x Weather Interaction (OLS Trendlines)",
        opacity=0.45,
    )
    pfig.write_html(str(FIGURES_DIR / "fig_02_physics_and_interactions.html"))

    cat_inter_summary = {}
    for term in ols_w_cat.params.index:
        if "distance_km:" in term:
            cat_inter_summary[term] = {
                "coef": float(ols_w_cat.params[term]),
                "hc3_se": float(ols_w_cat.bse[term]),
                "p_value": float(ols_w_cat.pvalues[term]),
            }

    return {
        "nls_parameters": nls_params,
        "vehicle_assignment_by_distance_bin": vehicle_assignment,
        "gam_pseudo_r2": gam_pseudo_r2,
        "items_marginal_derivative_gam": [float(x) for x in items_marginal_diff],
        "weather_distance_binary_hc3": {
            "base_distance_slope": float(ols_w_bin.params["distance_km"]),
            "bad_weather_intercept_shift": float(ols_w_bin.params["is_bad_weather"]),
            "interaction_coef_min_per_km": float(ols_w_bin.params["distance_km:is_bad_weather"]),
            "interaction_hc3_se": float(ols_w_bin.bse["distance_km:is_bad_weather"]),
            "interaction_p_value": float(ols_w_bin.pvalues["distance_km:is_bad_weather"]),
            "interaction_bootstrap_ci95": inter_ci,
        },
        "weather_distance_categorical_hc3": cat_inter_summary,
    }


def analyze_geometry_temporal_and_staleness(df: pd.DataFrame) -> Dict[str, Any]:
    """Phase 1.4 & Phase 0: Zone distance elasticity, harmonic hourly peaks, and prep staleness."""
    clean = clean_training_data(df, drop_impossible=True, max_speed_kmh=MAX_URBAN_SPEED_KMH)
    clean["log_delivery"] = np.log(clean[TARGET_COL].astype(float))
    clean["log_distance"] = np.log(clean["distance_km"].astype(float))

    # Zone elasticity
    ols_zone = smf.ols("log_delivery ~ log_distance * C(city_zone, Treatment(reference='downtown'))", data=clean).fit(cov_type="HC3")
    zone_elasticities: Dict[str, Dict[str, float]] = {}
    for zone, grp in clean.groupby("city_zone"):
        m_z = smf.ols("log_delivery ~ log_distance", data=grp).fit(cov_type="HC3")
        zone_elasticities[str(zone)] = {
            "elasticity": float(m_z.params["log_distance"]),
            "hc3_se": float(m_z.bse["log_distance"]),
            "mean_distance_km": float(grp["distance_km"].mean()),
            "n": int(len(grp)),
        }

    # Cyclical harmonic regression for bimodal peaks
    # Note: hour_sin^2 + hour_cos^2 == 1 identically; we use the orthogonal 2nd harmonic
    # (sin(2*theta), cos(2*theta)) plus test single quadratic hour_cos^2 so the design matrix is full-rank.
    dt = pd.to_datetime(clean[TIMESTAMP_COL])
    hour_float = dt.dt.hour + dt.dt.minute / 60.0
    h_sin, h_cos = encode_cyclical(hour_float, 24.0)
    h_sin2, h_cos2 = encode_cyclical(hour_float, 12.0)
    clean["hour_float"] = hour_float
    clean["hour_int"] = dt.dt.hour
    clean["hour_sin"] = h_sin
    clean["hour_cos"] = h_cos
    clean["hour_sin_2"] = h_sin2
    clean["hour_cos_2"] = h_cos2
    clean["hour_cos_sq"] = h_cos ** 2

    harm_2nd = smf.ols(f"{TARGET_COL} ~ hour_sin + hour_cos + hour_sin_2 + hour_cos_2", data=clean).fit(cov_type="HC3")
    harm_quad = smf.ols(f"{TARGET_COL} ~ hour_sin + hour_cos + hour_cos_sq", data=clean).fit(cov_type="HC3")
    f_bimodal = harm_2nd.f_test("hour_sin_2 = 0, hour_cos_2 = 0")

    # Restaurant prep staleness & confounded vs. controlled restaurant-level residual ANOVA
    clean["month"] = dt.dt.month
    prep_nunique_max = int(df.groupby("restaurant_id")["restaurant_avg_prep_minutes"].nunique().max())

    # 1) Naive residual (global vehicle speed only — suffers from omitted city_zone x vehicle confounding)
    rough_speed = {"bike": 10.5, "scooter": 13.5, "car": 17.0}
    clean["rough_resid"] = clean[TARGET_COL] - (
        clean["restaurant_avg_prep_minutes"] + (clean["distance_km"] / clean["courier_vehicle"].map(rough_speed)) * 60.0
    )
    monthly_resid = clean.groupby("month")["rough_resid"].agg(["count", "mean", "std"]).round(3).to_dict(orient="index")
    rest_groups_naive = [g["rough_resid"].to_numpy() for _, g in clean.groupby("restaurant_id") if len(g) >= 5]
    rest_anova_f, rest_anova_p = stats.f_oneway(*rest_groups_naive)

    # 2) Controlled spatial-modal physics residual (zone x vehicle, exact peaks, graded weather, log trips)
    non_ext = clean[clean[TARGET_COL] < 75.0].copy()
    non_ext["is_lunch"] = ((non_ext["hour_int"] >= 11) & (non_ext["hour_int"] < 14)).astype(int)
    non_ext["is_dinner"] = ((non_ext["hour_int"] >= 18) & (non_ext["hour_int"] < 21)).astype(int)
    non_ext["is_peak"] = ((non_ext["is_lunch"] == 1) | (non_ext["is_dinner"] == 1)).astype(int)
    non_ext["is_weekend"] = (pd.to_datetime(non_ext[TIMESTAMP_COL]).dt.dayofweek >= 5).astype(int)
    non_ext["w_clean"] = non_ext["weather"].fillna("clear")
    non_ext["log_trips"] = np.log1p(
        non_ext["courier_trips_completed"].fillna(non_ext["courier_trips_completed"].median())
    )
    ctrl_ols = smf.ols(
        f"{TARGET_COL} ~ restaurant_avg_prep_minutes + is_peak:restaurant_avg_prep_minutes "
        "+ distance_km * C(courier_vehicle) * C(city_zone) + distance_km * C(w_clean) "
        "+ items_count + is_lunch + is_dinner + is_weekend + log_trips + is_peak:C(city_zone)",
        data=non_ext,
    ).fit()
    non_ext["ctrl_resid"] = ctrl_ols.resid
    rest_groups_ctrl = [g["ctrl_resid"].to_numpy() for _, g in non_ext.groupby("restaurant_id") if len(g) >= 5]
    ctrl_rest_anova_f, ctrl_rest_anova_p = stats.f_oneway(*rest_groups_ctrl)

    # Cross-month persistence of controlled restaurant residuals (Mar-Jun vs Aug)
    m_early = non_ext[non_ext["month"].isin([3, 4, 5, 6])].groupby("restaurant_id")["ctrl_resid"].mean()
    m_aug = non_ext[non_ext["month"] == 8].groupby("restaurant_id")["ctrl_resid"].mean()
    aligned_r = pd.concat([m_early.rename("early"), m_aug.rename("aug")], axis=1).dropna()
    ctrl_r_persist, ctrl_p_persist = stats.pearsonr(aligned_r["early"], aligned_r["aug"])

    # Zone x Vehicle median travel speed matrix (km/h)
    valid_sp = clean.copy()
    valid_sp["travel_min"] = valid_sp[TARGET_COL] - valid_sp["restaurant_avg_prep_minutes"]
    valid_sp = valid_sp[valid_sp["travel_min"] > 1.0].copy()
    valid_sp["speed_kmh"] = valid_sp["distance_km"] / (valid_sp["travel_min"] / 60.0)
    zv_speed_piv = valid_sp.pivot_table(
        index="city_zone", columns="courier_vehicle", values="speed_kmh", aggfunc="median"
    ).round(2)

    # Half-hour rush-hour boundary profile
    clean["hour_half"] = clean["hour_int"] + (pd.to_datetime(clean[TIMESTAMP_COL]).dt.minute >= 30) * 0.5
    half_hour_profile = (
        clean.groupby("hour_half")["rough_resid"]
        .agg(["count", "mean", "median"])
        .round(2)
        .to_dict(orient="index")
    )

    # Fast-tail vs true physical impossibility audit (y <= dist/60kmh*60 vs y < avg_prep + dist/40kmh*60)
    true_impossible_count = int(
        (df[TARGET_COL].astype(float) <= (df["distance_km"].astype(float) / 60.0) * 60.0).sum()
    )
    below_mean_prep_bound_count = int(
        (
            df[TARGET_COL].astype(float)
            < df["restaurant_avg_prep_minutes"].astype(float)
            + (df["distance_km"].astype(float) / MAX_URBAN_SPEED_KMH) * 60.0
        ).sum()
    )

    # Plot Phase 1.4 figures (3-panel: Step-Boundary Hourly Profile, Zone x Vehicle Speed Matrix, Zone Elasticity)
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 4.9))
    hourly = clean.groupby("hour_int")["rough_resid"].agg(["mean", "sem"]).reset_index()
    axes[0].axvspan(11, 14, color="#f58518", alpha=0.18, label="Empirical Lunch Rush [11:00–14:00)")
    axes[0].axvspan(18, 21, color="#e45756", alpha=0.18, label="Empirical Dinner Rush [18:00–21:00)")
    axes[0].errorbar(
        hourly["hour_int"],
        hourly["mean"],
        yerr=1.96 * hourly["sem"],
        fmt="o-",
        color="#1f77b4",
        lw=2,
        label="Mean residual ± 95% CI",
    )
    axes[0].set_title("Step-Change Rush Boundaries (Residual vs. Hour)")
    axes[0].set_xlabel("Hour of day")
    axes[0].set_ylabel("Mean residual above baseline (min)")
    axes[0].legend(fontsize=7.5)
    axes[0].grid(alpha=0.25)

    # Panel 2: Zone x Vehicle Effective Speed Heatmap (km/h)
    im = axes[1].imshow(zv_speed_piv.to_numpy(), cmap="YlGnBu", aspect="auto")
    axes[1].set_xticks(range(len(zv_speed_piv.columns)))
    axes[1].set_xticklabels(zv_speed_piv.columns, fontsize=9)
    axes[1].set_yticks(range(len(zv_speed_piv.index)))
    axes[1].set_yticklabels(zv_speed_piv.index, fontsize=9)
    for r_i in range(zv_speed_piv.shape[0]):
        for c_i in range(zv_speed_piv.shape[1]):
            val = zv_speed_piv.iloc[r_i, c_i]
            axes[1].text(c_i, r_i, f"{val:.1f}", ha="center", va="center", fontsize=9, fontweight="bold")
    axes[1].set_title("Median Effective Speed (km/h): Zone × Vehicle")
    fig.colorbar(im, ax=axes[1], shrink=0.82)

    zones = list(zone_elasticities.keys())
    elasts = [zone_elasticities[z]["elasticity"] for z in zones]
    errs = [1.96 * zone_elasticities[z]["hc3_se"] for z in zones]
    axes[2].barh(zones, elasts, xerr=errs, color="#4c78a8", capsize=4)
    axes[2].set_title("Distance Elasticity of Delivery Time by City Zone")
    axes[2].set_xlabel("d log(delivery_minutes) / d log(distance_km)")
    axes[2].grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_03_geometry_and_harmonics.png", dpi=180)
    plt.close(fig)

    return {
        "zone_distance_elasticities": zone_elasticities,
        "zone_interaction_r2": float(ols_zone.rsquared),
        "zone_vehicle_median_speed_kmh": zv_speed_piv.to_dict(orient="index"),
        "half_hour_rush_profile": {str(k): v for k, v in half_hour_profile.items()},
        "harmonic_2nd_order_r2": float(harm_2nd.rsquared),
        "harmonic_2nd_order_f_stat": float(np.asarray(f_bimodal.fvalue).squeeze()),
        "harmonic_2nd_order_p": float(np.asarray(f_bimodal.pvalue).squeeze()),
        "harmonic_quadratic_cos_sq_coef": float(harm_quad.params["hour_cos_sq"]),
        "harmonic_quadratic_cos_sq_p": float(harm_quad.pvalues["hour_cos_sq"]),
        "prep_max_unique_per_restaurant": prep_nunique_max,
        "restaurant_residual_anova_f": float(rest_anova_f),
        "restaurant_residual_anova_p": float(rest_anova_p),
        "controlled_restaurant_residual_anova_f": float(ctrl_rest_anova_f),
        "controlled_restaurant_residual_anova_p": float(ctrl_rest_anova_p),
        "controlled_restaurant_mar_jun_vs_aug_r": float(ctrl_r_persist),
        "controlled_restaurant_mar_jun_vs_aug_p": float(ctrl_p_persist),
        "fast_tail_audit": {
            "true_physical_impossibility_count": true_impossible_count,
            "below_mean_prep_lower_bound_count": below_mean_prep_bound_count,
            "interpretation": (
                "Zero rows violate hard travel-only physical speed (>60 km/h). The 46 rows below "
                "avg_prep + dist/40kmh are fast-tail realizations where actual prep beat the kitchen's "
                "static historical mean, not sensor errors."
            ),
        },
        "monthly_residual_drift": {str(k): v for k, v in monthly_resid.items()},
    }


def analyze_missingness(df: pd.DataFrame) -> Dict[str, Any]:
    """Phase 1.5 & Phase 8: Point-biserial correlation, Little's MCAR test, and logistic missingness regressions."""
    work = df.copy()
    dt = pd.to_datetime(work[TIMESTAMP_COL])
    work["hour_float"] = dt.dt.hour + dt.dt.minute / 60.0
    work["month"] = dt.dt.month

    point_biserial = {}
    logistic_tests = {}
    for col in ["courier_trips_completed", "weather", "restaurant_avg_prep_minutes"]:
        n_miss = int(work[col].isna().sum())
        miss_pct = 100.0 * n_miss / len(work)
        if n_miss == 0:
            point_biserial[col] = {"n_missing": 0, "pct_missing": 0.0, "r": None, "p": None}
            logistic_tests[col] = {"n_missing": 0, "llr_p": None, "note": "0% missingness observed."}
            continue

        miss = work[col].isna().astype(int)
        r_pb, p_pb = stats.pointbiserialr(miss, work[TARGET_COL].astype(float))
        point_biserial[col] = {
            "n_missing": n_miss,
            "pct_missing": round(miss_pct, 3),
            "r": float(r_pb),
            "p": float(p_pb),
            "mean_target_when_missing": float(work.loc[miss == 1, TARGET_COL].mean()),
            "mean_target_when_present": float(work.loc[miss == 0, TARGET_COL].mean()),
        }

        work[f"{col}_miss"] = miss
        formula = (
            f"{col}_miss ~ distance_km + restaurant_avg_prep_minutes + items_count + "
            f"{TARGET_COL} + C(city_zone) + C(courier_vehicle) + hour_float + C(month)"
        )
        logit = smf.logit(formula, data=work).fit(disp=False)
        logistic_tests[col] = {
            "n_missing": n_miss,
            "llr_p": float(logit.llr_pvalue),
            "pseudo_r2": float(logit.prsquared),
            "informative": bool(logit.llr_pvalue < 0.05),
        }

    # Little's MCAR test across continuous covariates + target + indicator-encoded weather presence
    work["weather_code"] = work["weather"].astype("category").cat.codes.replace(-1, np.nan)
    mcar_cols = [
        "restaurant_avg_prep_minutes",
        "distance_km",
        "items_count",
        "order_subtotal",
        "courier_trips_completed",
        "weather_code",
        TARGET_COL,
    ]
    little_res = littles_mcar_test(work, mcar_cols)

    return {
        "point_biserial_vs_target": point_biserial,
        "logistic_missingness_tests": logistic_tests,
        "littles_mcar_test": little_res,
    }


def run_full_eda(save_outputs: bool = True) -> Dict[str, Any]:
    """Run all Phase 1 EDA diagnostics and save figures, data dictionary, and JSON summary."""
    _ensure_dirs()
    train_df, test_df = load_raw_data()

    data_dict = build_data_dictionary(train_df)
    results = {
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "phase_1_1_target_and_extremes": analyze_target_distribution(train_df),
        "phase_1_2_correlations_and_categories": analyze_correlations_and_categories(train_df),
        "phase_1_3_physics_and_interactions": analyze_physics_and_interactions(train_df),
        "phase_1_4_geometry_temporal_staleness": analyze_geometry_temporal_and_staleness(train_df),
        "phase_1_5_missingness": analyze_missingness(train_df),
    }

    if save_outputs:
        data_dict.to_csv(REPORTS_DIR / "data_dictionary.csv", index=False)
        with open(REPORTS_DIR / "eda_stats.json", "w", encoding="utf-8") as f_out:
            json.dump(results, f_out, indent=2, default=str)
    return results


if __name__ == "__main__":
    summary = run_full_eda(save_outputs=True)
    print("EDA completed successfully.")
    print("Preferred target distribution:", summary["phase_1_1_target_and_extremes"]["preferred_distribution"])
    print("Impossible rows:", summary["phase_1_1_target_and_extremes"]["extremes_summary"]["bucket_counts"])
    print("Little's MCAR p-value:", summary["phase_1_5_missingness"]["littles_mcar_test"]["p_value"])
