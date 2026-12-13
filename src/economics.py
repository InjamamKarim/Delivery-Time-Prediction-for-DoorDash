"""Decision-theoretic ETA unit-economics engine, Newsvendor quantile optimization, and CFO sensitivity."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import DEFAULT_ECONOMICS_CONFIG, FIGURES_DIR


def analytical_newsvendor_quantile(
    cost_per_late_min: float,
    cost_per_pad_min: float,
) -> float:
    """Closed-form Bayes-optimal quantile tau* = c_late / (c_late + c_pad) under linear asymmetric loss."""
    if cost_per_late_min <= 0 or cost_per_pad_min <= 0:
        raise ValueError("Both cost_per_late_min and cost_per_pad_min must be strictly positive.")
    return float(cost_per_late_min / (cost_per_late_min + cost_per_pad_min))


def compute_order_economics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    config: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Evaluate operational & financial P&L cost per order and per 1M deliveries.

    Cost model per order i:
      Cost_i = c_pad * max(y_hat - y, 0)                      [checkout conversion loss]
             + c_late * max(y - y_hat, 0)                     [mild lateness dissatisfaction]
             + C_sla * 1{y - y_hat > severe_sla_minutes}      [refund/credit + support + churn LTV]
    """
    cfg = dict(DEFAULT_ECONOMICS_CONFIG)
    if config:
        cfg.update(config)

    y_arr = np.asarray(y_true, dtype=float)
    p_arr = np.asarray(y_pred, dtype=float)

    late_min = np.maximum(y_arr - p_arr, 0.0)
    early_min = np.maximum(p_arr - y_arr, 0.0)

    c_pad = float(cfg["cost_per_pad_min"])
    c_late = float(cfg["cost_per_late_min"])
    sla_thresh = float(cfg["severe_sla_minutes"])
    c_sla = float(cfg["severe_sla_penalty_usd"])
    mod_thresh = float(cfg.get("moderate_late_minutes", 5.0))

    severe_breach = (late_min > sla_thresh).astype(float)
    moderate_late = (late_min > mod_thresh).astype(float)

    pad_cost = c_pad * early_min
    late_cost = c_late * late_min
    sla_cost = c_sla * severe_breach
    total_cost = pad_cost + late_cost + sla_cost

    mean_cost = float(np.mean(total_cost))
    return {
        "total_cost_per_order_usd": mean_cost,
        "total_cost_per_1m_orders_usd": mean_cost * 1_000_000.0,
        "conversion_pad_cost_per_order_usd": float(np.mean(pad_cost)),
        "mild_late_cost_per_order_usd": float(np.mean(late_cost)),
        "severe_sla_cost_per_order_usd": float(np.mean(sla_cost)),
        "late_rate_gt_0m": float(np.mean(late_min > 0.0)),
        "moderate_late_rate_gt_5m": float(np.mean(moderate_late)),
        "severe_sla_breach_rate_gt_10m": float(np.mean(severe_breach)),
        "mean_padding_min": float(np.mean(early_min)),
        "mean_lateness_min": float(np.mean(late_min)),
        "mae_min": float(np.mean(np.abs(y_arr - p_arr))),
    }


def _tau_col(tau: float) -> str:
    if abs(tau * 10 - round(tau * 10)) < 1e-9:
        return f"q_{tau:.1f}"
    return f"q_{tau:.2f}"


def sweep_promise_quantiles(
    y_cal: np.ndarray,
    q_preds_cal: pd.DataFrame,
    y_eval: np.ndarray,
    q_preds_eval: pd.DataFrame,
    candidate_taus: Tuple[float, ...] = (0.5, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9),
    config: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Select the profit-maximizing promise quantile tau* on validation and evaluate on holdout."""
    cfg = dict(DEFAULT_ECONOMICS_CONFIG)
    if config:
        cfg.update(config)

    sweep_rows: List[Dict[str, Any]] = []
    best_tau = None
    best_cal_cost = float("inf")

    for tau in candidate_taus:
        col = _tau_col(tau)
        if col not in q_preds_cal.columns or col not in q_preds_eval.columns:
            continue
        cal_econ = compute_order_economics(y_cal, q_preds_cal[col].to_numpy(), config=cfg)
        eval_econ = compute_order_economics(y_eval, q_preds_eval[col].to_numpy(), config=cfg)
        sweep_rows.append(
            {
                "tau": float(tau),
                "col": col,
                "cal_cost_per_order_usd": cal_econ["total_cost_per_order_usd"],
                "cal_severe_sla_rate": cal_econ["severe_sla_breach_rate_gt_10m"],
                "cal_late_rate": cal_econ["late_rate_gt_0m"],
                "eval_cost_per_order_usd": eval_econ["total_cost_per_order_usd"],
                "eval_cost_per_1m_usd": eval_econ["total_cost_per_1m_orders_usd"],
                "eval_conversion_cost_usd": eval_econ["conversion_pad_cost_per_order_usd"],
                "eval_late_cost_usd": eval_econ["mild_late_cost_per_order_usd"],
                "eval_sla_cost_usd": eval_econ["severe_sla_cost_per_order_usd"],
                "eval_late_rate_gt_0m": eval_econ["late_rate_gt_0m"],
                "eval_moderate_late_rate_gt_5m": eval_econ["moderate_late_rate_gt_5m"],
                "eval_severe_sla_rate_gt_10m": eval_econ["severe_sla_breach_rate_gt_10m"],
                "eval_mean_padding_min": eval_econ["mean_padding_min"],
                "eval_mae_min": eval_econ["mae_min"],
            }
        )
        if cal_econ["total_cost_per_order_usd"] < best_cal_cost:
            best_cal_cost = cal_econ["total_cost_per_order_usd"]
            best_tau = float(tau)

    if best_tau is None:
        raise ValueError("No valid candidate quantile columns found in q_preds.")

    analytical_tau = analytical_newsvendor_quantile(
        cfg["cost_per_late_min"], cfg["cost_per_pad_min"]
    )
    selected_row = next(r for r in sweep_rows if r["tau"] == best_tau)
    return {
        "economics_config": cfg,
        "analytical_linear_newsvendor_tau": analytical_tau,
        "selected_optimal_tau": best_tau,
        "selected_optimal_col": _tau_col(best_tau),
        "selected_eval_summary": selected_row,
        "sweep_table": sweep_rows,
    }


def run_cfo_sensitivity_matrix(
    y_true: np.ndarray,
    pred_optimal_promise: np.ndarray,
    pred_flat_baseline: np.ndarray,
    pred_point_l1: np.ndarray,
    pad_cost_scenarios: Tuple[Tuple[str, float], ...] = (
        ("Low Conversion Elasticity ($0.015/m)", 0.015),
        ("Base Conversion Elasticity ($0.025/m)", 0.025),
        ("High Conversion Elasticity ($0.040/m)", 0.040),
    ),
    sla_cost_scenarios: Tuple[Tuple[str, float], ...] = (
        ("Conservative SLA Penalty ($2.50)", 2.50),
        ("Base SLA Penalty ($4.50)", 4.50),
        ("High LTV/DashPass Penalty ($7.50)", 7.50),
    ),
) -> List[Dict[str, Any]]:
    """3x3 CFO stress test showing $/1M orders savings across cost parameter uncertainty."""
    rows: List[Dict[str, Any]] = []
    for pad_label, c_pad in pad_cost_scenarios:
        for sla_label, c_sla in sla_cost_scenarios:
            cfg = dict(
                DEFAULT_ECONOMICS_CONFIG,
                cost_per_pad_min=c_pad,
                severe_sla_penalty_usd=c_sla,
            )
            e_base = compute_order_economics(y_true, pred_flat_baseline, config=cfg)
            e_pt = compute_order_economics(y_true, pred_point_l1, config=cfg)
            e_opt = compute_order_economics(y_true, pred_optimal_promise, config=cfg)
            rows.append(
                {
                    "conversion_scenario": pad_label,
                    "sla_scenario": sla_label,
                    "cost_per_pad_min": c_pad,
                    "severe_sla_penalty_usd": c_sla,
                    "baseline_cost_per_1m_usd": e_base["total_cost_per_1m_orders_usd"],
                    "point_l1_cost_per_1m_usd": e_pt["total_cost_per_1m_orders_usd"],
                    "optimal_promise_cost_per_1m_usd": e_opt["total_cost_per_1m_orders_usd"],
                    "savings_vs_baseline_per_1m_usd": (
                        e_base["total_cost_per_1m_orders_usd"]
                        - e_opt["total_cost_per_1m_orders_usd"]
                    ),
                    "savings_vs_point_l1_per_1m_usd": (
                        e_pt["total_cost_per_1m_orders_usd"]
                        - e_opt["total_cost_per_1m_orders_usd"]
                    ),
                }
            )
    return rows


def plot_business_economics_and_pareto(
    sweep_result: Dict[str, Any],
    strategy_comparison: Dict[str, Dict[str, float]],
) -> None:
    """Save executive P&L & Pareto chart (fig_09_business_economics_and_pareto.png)."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sweep_df = pd.DataFrame(sweep_result["sweep_table"])
    opt_tau = sweep_result["selected_optimal_tau"]

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2))

    # Panel 1: Convex U-curve of Asymmetric Unit Cost vs Promise Quantile tau
    axes[0].plot(
        sweep_df["tau"],
        sweep_df["eval_cost_per_1m_usd"] / 1000.0,
        "o-",
        color="#1f77b4",
        lw=2.4,
        label="Holdout Total ETA Cost ($K / 1M orders)",
    )
    axes[0].plot(
        sweep_df["tau"],
        sweep_df["cal_cost_per_order_usd"] * 1000.0,
        "--",
        color="#7f7f7f",
        lw=1.5,
        label="July Validation Cost ($K / 1M orders)",
    )
    opt_row = sweep_df[sweep_df["tau"] == opt_tau].iloc[0]
    axes[0].axvline(opt_tau, color="#d62728", ls=":", lw=1.8)
    axes[0].scatter(
        [opt_tau],
        [opt_row["eval_cost_per_1m_usd"] / 1000.0],
        color="#d62728",
        s=90,
        zorder=5,
        label=f"Selected tau* = {opt_tau:.2f} (${opt_row['eval_cost_per_1m_usd']/1000:.0f}K/1M)",
    )
    axes[0].set_title("Asymmetric Unit Cost vs. Promise Quantile (Newsvendor Optimum)")
    axes[0].set_xlabel("Customer-Facing ETA Quantile (tau)")
    axes[0].set_ylabel("Expected Cost ($ Thousands per 1M Orders)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    # Panel 2: Cost Decomposition Waterfall / Stacked Bars across Strategies (August Holdout)
    labels = list(strategy_comparison.keys())
    conv_k = [strategy_comparison[k]["conversion_pad_cost_per_order_usd"] * 1000.0 for k in labels]
    late_k = [strategy_comparison[k]["mild_late_cost_per_order_usd"] * 1000.0 for k in labels]
    sla_k = [strategy_comparison[k]["severe_sla_cost_per_order_usd"] * 1000.0 for k in labels]
    x = np.arange(len(labels))
    axes[1].bar(x, conv_k, color="#4c78a8", label="Checkout Padding Cost")
    axes[1].bar(x, late_k, bottom=conv_k, color="#f58518", label="Mild Lateness Cost")
    axes[1].bar(
        x,
        sla_k,
        bottom=np.array(conv_k) + np.array(late_k),
        color="#e45756",
        label="Severe SLA Breach (>10m)",
    )
    for i, total in enumerate(np.array(conv_k) + np.array(late_k) + np.array(sla_k)):
        axes[1].text(i, total + 18, f"${total:.0f}K", ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=18, ha="right", fontsize=8.5)
    axes[1].set_title("August Holdout P&L Cost Breakdown ($K per 1M Orders)")
    axes[1].set_ylabel("Total Operational Cost ($K / 1M Orders)")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)

    # Panel 3: Conversion Padding vs. Moderate/Severe Lateness Pareto Frontier
    axes[2].plot(
        sweep_df["eval_mean_padding_min"],
        100.0 * sweep_df["eval_moderate_late_rate_gt_5m"],
        "o-",
        color="#2ca02c",
        lw=2.2,
        label="Late > 5 min Rate (%)",
    )
    axes[2].plot(
        sweep_df["eval_mean_padding_min"],
        100.0 * sweep_df["eval_severe_sla_rate_gt_10m"],
        "s--",
        color="#d62728",
        lw=2.0,
        label="Severe SLA Breach > 10 min (%)",
    )
    for _, r in sweep_df.iterrows():
        axes[2].annotate(
            f"τ={r['tau']:.2f}",
            (r["eval_mean_padding_min"], 100.0 * r["eval_moderate_late_rate_gt_5m"]),
            textcoords="offset points",
            xytext=(4, 5),
            fontsize=7.5,
        )
    axes[2].set_title("Pareto Frontier: Checkout Padding vs. Late Delivery Rates")
    axes[2].set_xlabel("Average ETA Padding Shown at Checkout (min)")
    axes[2].set_ylabel("Out-of-Sample Late Delivery Rate (%)")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_09_business_economics_and_pareto.png", dpi=180)
    plt.close(fig)
