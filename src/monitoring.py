"""Production ML engineering benchmarks: inference latency, footprint, PSI drift, subgroup CQR, A/B power."""

from __future__ import annotations

import os
import pickle
import time
from typing import Any, Dict, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import FIGURES_DIR
from src.evaluate import interval_coverage


def benchmark_model_efficiency(
    model: Any,
    X_sample: pd.DataFrame,
    fit_seconds: float,
    n_single_runs: int = 80,
) -> Dict[str, float]:
    """Measure serialized artifact size (KB), single-order p50/p99 latency (ms), and batch throughput."""
    payload = pickle.dumps(model)
    artifact_kb = len(payload) / 1024.0

    # Warm-up
    single_row = X_sample.iloc[[0]]
    _ = model.predict(single_row)

    single_times_ms = np.empty(n_single_runs, dtype=float)
    for i in range(n_single_runs):
        row = X_sample.iloc[[i % len(X_sample)]]
        t0 = time.perf_counter()
        _ = model.predict(row)
        single_times_ms[i] = (time.perf_counter() - t0) * 1000.0

    batch_n = min(1000, len(X_sample))
    X_batch = X_sample.iloc[:batch_n]
    t0 = time.perf_counter()
    _ = model.predict(X_batch)
    batch_sec = max(time.perf_counter() - t0, 1e-9)

    return {
        "fit_seconds": float(fit_seconds),
        "artifact_size_kb": float(artifact_kb),
        "single_order_p50_ms": float(np.percentile(single_times_ms, 50)),
        "single_order_p99_ms": float(np.percentile(single_times_ms, 99)),
        "batch_1000_ms": float((batch_sec / batch_n) * 1000.0 * 1000.0),
        "throughput_orders_per_sec": float(batch_n / batch_sec),
    }


def compute_psi_numeric(
    expected: np.ndarray,
    actual: np.ndarray,
    n_bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) between reference and target numeric distributions."""
    e = np.asarray(expected, dtype=float)
    a = np.asarray(actual, dtype=float)
    e = e[np.isfinite(e)]
    a = a[np.isfinite(a)]
    if len(e) == 0 or len(a) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(e, quantiles))
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    e_counts, _ = np.histogram(e, bins=edges)
    a_counts, _ = np.histogram(a, bins=edges)
    e_pct = np.clip(e_counts / max(len(e), 1), eps, 1.0)
    a_pct = np.clip(a_counts / max(len(a), 1), eps, 1.0)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def compute_psi_categorical(
    expected: pd.Series,
    actual: pd.Series,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) for categorical features (including missing)."""
    e_s = expected.fillna("__MISSING__").astype(str)
    a_s = actual.fillna("__MISSING__").astype(str)
    cats = sorted(set(e_s.unique()) | set(a_s.unique()))
    e_dist = e_s.value_counts(normalize=True)
    a_dist = a_s.value_counts(normalize=True)
    psi = 0.0
    for c in cats:
        pe = max(float(e_dist.get(c, 0.0)), eps)
        pa = max(float(a_dist.get(c, 0.0)), eps)
        psi += (pa - pe) * np.log(pa / pe)
    return float(psi)


def compute_drift_report(
    ref_df: pd.DataFrame,
    targets: Dict[str, pd.DataFrame],
    numeric_cols: Tuple[str, ...] = (
        "distance_km",
        "restaurant_avg_prep_minutes",
        "items_count",
        "order_subtotal",
        "courier_trips_completed",
    ),
    categorical_cols: Tuple[str, ...] = (
        "city_zone",
        "courier_vehicle",
        "weather",
        "cuisine",
    ),
) -> Dict[str, Any]:
    """Compute PSI & KS covariate drift across temporal splits and test set vs. March-June train."""
    report: Dict[str, Any] = {}
    for split_name, df_tgt in targets.items():
        rows = []
        for col in numeric_cols:
            psi = compute_psi_numeric(ref_df[col].to_numpy(), df_tgt[col].to_numpy())
            ref_v = ref_df[col].dropna().to_numpy(dtype=float)
            tgt_v = df_tgt[col].dropna().to_numpy(dtype=float)
            ks_stat, ks_p = stats.ks_2samp(ref_v, tgt_v)
            status = "stable" if psi < 0.10 else ("moderate_drift" if psi < 0.25 else "major_drift")
            rows.append(
                {
                    "feature": col,
                    "type": "numeric",
                    "psi": psi,
                    "ks_stat": float(ks_stat),
                    "ks_p": float(ks_p),
                    "status": status,
                }
            )
        for col in categorical_cols:
            psi = compute_psi_categorical(ref_df[col], df_tgt[col])
            status = "stable" if psi < 0.10 else ("moderate_drift" if psi < 0.25 else "major_drift")
            rows.append(
                {
                    "feature": col,
                    "type": "categorical",
                    "psi": psi,
                    "ks_stat": None,
                    "ks_p": None,
                    "status": status,
                }
            )
        max_psi = max(r["psi"] for r in rows) if rows else 0.0
        report[split_name] = {
            "n_rows": int(len(df_tgt)),
            "max_psi": float(max_psi),
            "overall_status": "stable" if max_psi < 0.10 else "investigate",
            "features": rows,
        }
    return report


def compute_subgroup_calibration(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    q_preds: pd.DataFrame,
    slice_cols: Tuple[str, ...] = ("weather", "city_zone", "courier_vehicle"),
) -> Dict[str, List[Dict[str, Any]]]:
    """Audit MAE, bias, severe late rate (>10m), and Marginal vs Mondrian CQR coverage per subgroup."""
    y_arr = np.asarray(y_true, dtype=float)
    p_arr = np.asarray(y_pred, dtype=float)
    work = df.copy().reset_index(drop=True)
    work["weather"] = work["weather"].fillna("missing").astype(str)

    # Add peak vs off-peak operational slice
    hr = pd.to_datetime(work["order_placed_at"]).dt.hour
    work["time_regime"] = np.where(
        ((hr >= 11) & (hr < 14)) | ((hr >= 18) & (hr < 21)),
        "rush_peak",
        "off_peak",
    )

    out: Dict[str, List[Dict[str, Any]]] = {}
    for col in (*slice_cols, "time_regime"):
        rows = []
        for val, grp in work.groupby(col):
            idx = grp.index.to_numpy()
            yt = y_arr[idx]
            yp = p_arr[idx]
            marg = interval_coverage(
                yt,
                q_preds["pi80_low_cqr"].to_numpy()[idx],
                q_preds["pi80_high_cqr"].to_numpy()[idx],
            )
            row: Dict[str, Any] = {
                "slice_value": str(val),
                "n": int(len(idx)),
                "mae_min": float(np.mean(np.abs(yt - yp))),
                "bias_pred_minus_actual": float(np.mean(yp - yt)),
                "severe_late_gt_10m": float(np.mean((yt - yp) > 10.0)),
                "marginal_cqr_coverage": marg["coverage"],
                "marginal_cqr_width": marg["mean_width"],
            }
            if "pi80_low_mondrian" in q_preds.columns:
                mond = interval_coverage(
                    yt,
                    q_preds["pi80_low_mondrian"].to_numpy()[idx],
                    q_preds["pi80_high_mondrian"].to_numpy()[idx],
                )
                row["mondrian_cqr_coverage"] = mond["coverage"]
                row["mondrian_cqr_width"] = mond["mean_width"]
            rows.append(row)
        out[col] = rows
    return out


def compute_switchback_experiment_design(
    baseline_mae_std: float,
    baseline_severe_late_rate: float,
    mde_mae_min: float = 0.20,
    mde_severe_late_abs: float = 0.015,
    alpha: float = 0.05,
    power: float = 0.80,
    orders_per_city_hour: int = 120,
    icc_cluster: float = 0.03,
) -> Dict[str, Any]:
    """Power analysis for an online DoorDash geo-time Switchback A/B test (SUTVA-safe).

    Why Switchback instead of order-level randomization:
      In a two-sided delivery marketplace, dasher supply and merchant kitchen queues are shared
      across concurrent orders in the same zone-hour. Naive order-level randomization violates
      SUTVA (network interference). Alternating control/treatment in 1-hour zone switchback blocks
      eliminates cross-order supply spillover, inflating variance by VIF = 1 + (m - 1) * ICC.
    """
    z_alpha = float(stats.norm.ppf(1.0 - alpha / 2.0))
    z_beta = float(stats.norm.ppf(power))
    z_sum_sq = (z_alpha + z_beta) ** 2

    # 1. Naive i.i.d. sample size per arm for continuous MAE metric
    n_iid_mae = int(np.ceil(2.0 * (baseline_mae_std ** 2) * z_sum_sq / (mde_mae_min ** 2)))

    # 2. Naive i.i.d. sample size per arm for Severe SLA Breach rate (>10m)
    p1 = max(min(baseline_severe_late_rate, 0.99), 0.001)
    p2 = max(p1 - mde_severe_late_abs, 0.0005)
    p_bar = 0.5 * (p1 + p2)
    n_iid_sla = int(
        np.ceil(
            (z_alpha * np.sqrt(2.0 * p_bar * (1.0 - p_bar)) + z_beta * np.sqrt(p1 * (1.0 - p1) + p2 * (1.0 - p2))) ** 2
            / max((p1 - p2) ** 2, 1e-9)
        )
    )

    # 3. Switchback cluster variance inflation factor: VIF = 1 + (m - 1) * ICC
    vif = 1.0 + (orders_per_city_hour - 1) * icc_cluster
    n_switchback_mae_per_arm = int(np.ceil(n_iid_mae * vif))
    n_switchback_sla_per_arm = int(np.ceil(n_iid_sla * vif))
    hours_mae = int(np.ceil(n_switchback_mae_per_arm / orders_per_city_hour))
    hours_sla = int(np.ceil(n_switchback_sla_per_arm / orders_per_city_hour))

    return {
        "alpha": alpha,
        "power": power,
        "randomization_unit": "1-hour x city_zone Switchback blocks (SUTVA-safe)",
        "orders_per_zone_hour_assumed": orders_per_city_hour,
        "intracluster_correlation_icc": icc_cluster,
        "design_effect_vif": float(vif),
        "mae_experiment": {
            "mde_min": mde_mae_min,
            "baseline_abs_error_sd_min": float(baseline_mae_std),
            "iid_orders_per_arm": n_iid_mae,
            "switchback_orders_per_arm": n_switchback_mae_per_arm,
            "switchback_zone_hours_per_arm": hours_mae,
            "estimated_days_across_5_zones_14h_day": round((2 * hours_mae) / (5 * 14), 1),
        },
        "severe_sla_experiment": {
            "baseline_rate": float(p1),
            "target_rate": float(p2),
            "mde_abs_pp": float(mde_severe_late_abs * 100.0),
            "iid_orders_per_arm": n_iid_sla,
            "switchback_orders_per_arm": n_switchback_sla_per_arm,
            "switchback_zone_hours_per_arm": hours_sla,
            "estimated_days_across_5_zones_14h_day": round((2 * hours_sla) / (5 * 14), 1),
        },
        "guardrail_metrics": [
            "Checkout Conversion Rate (non-inferiority margin: -0.25 pp)",
            "Customer Support Contact Rate per 1,000 orders",
            "Dasher Wait Time at Merchant (minutes)",
            "CQR 80% Empirical Coverage in Adverse Weather (>= 78%)",
        ],
    }


def plot_pareto_and_mondrian(
    tier_benchmarks: List[Dict[str, Any]],
    subgroup_cal_august: Dict[str, List[Dict[str, Any]]],
    bayes_floor_mae: float,
) -> None:
    """Save ML Engineering Pareto & Mondrian CQR figure (fig_10_latency_cost_pareto_and_mondrian_cqr.png)."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))

    # Panel 1: Accuracy vs Inference Latency & Artifact Size Pareto
    df_b = pd.DataFrame(tier_benchmarks)
    colors = ["#2ca02c", "#1f77b4", "#4c78a8", "#e45756", "#9467bd"]
    label_offsets = [
        (8, -14),   # Physics-Huber
        (8, 8),     # Physics-L1 QR
        (8, -6),    # Spline+Ridge
        (-105, -24),  # HistGBR L1
        (-115, 8),  # Hybrid Huber+GBDT
    ]
    legend_handles = []
    for i, (_, r) in enumerate(df_b.iterrows()):
        sz = max(75.0, min(420.0, np.sqrt(max(r["artifact_size_kb"], 1.0)) * 18.0))
        col = colors[i % len(colors)]
        axes[0].scatter(
            r["single_order_p99_ms"],
            r["august_mae"],
            s=sz,
            color=col,
            alpha=0.88,
            edgecolors="black",
            linewidth=0.9,
            zorder=4,
        )
        dx, dy = label_offsets[i % len(label_offsets)]
        axes[0].annotate(
            f"{r['short_label']} ({r['august_mae']:.2f}m, {r['artifact_size_kb']:.0f}KB)",
            (r["single_order_p99_ms"], r["august_mae"]),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8,
            fontweight="bold" if i == 0 else "normal",
        )
        legend_handles.append(
            plt.Line2D(
                [0], [0], marker="o", color="w", label=f"{r['model']} ({r['artifact_size_kb']:.0f} KB)",
                markerfacecolor=col, markeredgecolor="black", markersize=7,
            )
        )
    floor_line = axes[0].axhline(
        bayes_floor_mae,
        color="#d62728",
        ls="--",
        lw=1.5,
        label=f"Non-Incident Gaussian Bayes Floor ({bayes_floor_mae:.2f}m)",
    )
    legend_handles.append(floor_line)
    axes[0].set_xscale("log")
    axes[0].set_xlim(left=min(df_b["single_order_p99_ms"]) * 0.85, right=max(df_b["single_order_p99_ms"]) * 1.45)
    axes[0].set_ylim(bayes_floor_mae - 0.025, max(df_b["august_mae"]) + 0.035)
    axes[0].set_title("ML Engineering Pareto: Holdout MAE vs. p99 Inference Latency")
    axes[0].set_xlabel("Single-Order p99 Latency (ms, log scale)")
    axes[0].set_ylabel("August Holdout MAE (min)")
    axes[0].legend(handles=legend_handles, fontsize=7.5, loc="upper left", framealpha=0.92)
    axes[0].grid(True, which="both", alpha=0.25)

    # Panel 2: Marginal vs Mondrian CQR Coverage by Weather Regime (August Holdout)
    w_rows = subgroup_cal_august.get("weather", [])
    w_df = pd.DataFrame(w_rows)
    x = np.arange(len(w_df))
    width = 0.36
    axes[1].bar(
        x - width / 2,
        100.0 * w_df["marginal_cqr_coverage"],
        width=width,
        color="#4c78a8",
        label="Marginal CQR (Global Margin)",
    )
    if "mondrian_cqr_coverage" in w_df.columns:
        axes[1].bar(
            x + width / 2,
            100.0 * w_df["mondrian_cqr_coverage"],
            width=width,
            color="#2ca02c",
            label="Mondrian CQR (Weather-Stratified)",
        )
    axes[1].axhline(80.0, color="#d62728", ls="--", lw=1.6, label="Nominal Target (80.0%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(
        [f"{r['slice_value']}\n(n={r['n']})" for _, r in w_df.iterrows()],
        fontsize=8.5,
    )
    axes[1].set_ylim(55, 95)
    axes[1].set_title("August Holdout Subgroup Calibration: Marginal vs. Mondrian CQR")
    axes[1].set_ylabel("Empirical 80% Interval Coverage (%)")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_10_latency_cost_pareto_and_mondrian_cqr.png", dpi=180)
    plt.close(fig)
