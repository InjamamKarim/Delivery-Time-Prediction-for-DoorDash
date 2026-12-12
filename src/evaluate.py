"""Evaluation metrics, pinball loss, bootstrap CIs, paired bootstrap tests, and diagnostic plots."""

from __future__ import annotations

import os
from typing import Any, Dict, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import BOOTSTRAP_N, FIGURES_DIR, RANDOM_STATE


def mean_absolute_error_vec(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute MAE."""
    return float(np.mean(np.abs(np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float))))


def root_mean_squared_error_vec(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute RMSE."""
    return float(np.sqrt(np.mean((np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)) ** 2)))


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, tau: float = 0.8) -> float:
    """Compute quantile (pinball) loss at quantile level tau."""
    diff = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float(np.mean(np.maximum(tau * diff, (tau - 1.0) * diff)))


def interval_coverage(y_true: np.ndarray, low: np.ndarray, high: np.ndarray) -> Dict[str, float]:
    """Compute empirical prediction interval coverage and mean width."""
    y_arr = np.asarray(y_true, dtype=float)
    lo_arr = np.asarray(low, dtype=float)
    hi_arr = np.asarray(high, dtype=float)
    inside = (y_arr >= lo_arr) & (y_arr <= hi_arr)
    return {
        "coverage": float(np.mean(inside)),
        "mean_width": float(np.mean(hi_arr - lo_arr)),
        "median_width": float(np.median(hi_arr - lo_arr)),
    }


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn,
    n_boot: int = BOOTSTRAP_N,
    seed: int = RANDOM_STATE,
) -> Dict[str, float]:
    """Compute point estimate and 95% percentile bootstrap CI for any (y_true, y_pred) metric."""
    y_arr = np.asarray(y_true, dtype=float)
    p_arr = np.asarray(y_pred, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(y_arr)
    vals = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals[i] = metric_fn(y_arr[idx], p_arr[idx])
    return {
        "estimate": float(metric_fn(y_arr, p_arr)),
        "ci_low": float(np.percentile(vals, 2.5)),
        "ci_high": float(np.percentile(vals, 97.5)),
        "std": float(np.std(vals, ddof=1)),
    }


def paired_bootstrap_mae_diff(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    n_boot: int = BOOTSTRAP_N,
    seed: int = RANDOM_STATE,
) -> Dict[str, Any]:
    """Paired bootstrap test for delta_MAE = MAE(A) - MAE(B)."""
    y_arr = np.asarray(y_true, dtype=float)
    err_a = np.abs(y_arr - np.asarray(pred_a, dtype=float))
    err_b = np.abs(y_arr - np.asarray(pred_b, dtype=float))
    diff = err_a - err_b

    rng = np.random.default_rng(seed)
    n = len(y_arr)
    boot_diffs = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_diffs[i] = float(np.mean(diff[idx]))

    ci_lo, ci_hi = float(np.percentile(boot_diffs, 2.5)), float(np.percentile(boot_diffs, 97.5))
    # Two-sided bootstrap p-value around 0
    p_val = float(2.0 * min(np.mean(boot_diffs <= 0.0), np.mean(boot_diffs >= 0.0)))
    return {
        "mae_a": float(np.mean(err_a)),
        "mae_b": float(np.mean(err_b)),
        "delta_mae_a_minus_b": float(np.mean(diff)),
        "ci95_low": ci_lo,
        "ci95_high": ci_hi,
        "excludes_zero": bool((ci_lo > 0.0) or (ci_hi < 0.0)),
        "p_value_two_sided": min(p_val, 1.0),
    }


def evaluate_point_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_boot: int = BOOTSTRAP_N,
) -> Dict[str, Any]:
    """Compute MAE, RMSE, bias, and quantile loss at tau=0.8 with 95% bootstrap CIs."""
    y_arr = np.asarray(y_true, dtype=float)
    p_arr = np.asarray(y_pred, dtype=float)
    return {
        "mae": bootstrap_metric_ci(y_arr, p_arr, mean_absolute_error_vec, n_boot=n_boot),
        "rmse": bootstrap_metric_ci(y_arr, p_arr, root_mean_squared_error_vec, n_boot=n_boot),
        "pinball_0_8": bootstrap_metric_ci(
            y_arr, p_arr, lambda yt, yp: pinball_loss(yt, yp, tau=0.8), n_boot=n_boot
        ),
        "mean_signed_error": float(np.mean(p_arr - y_arr)),
        "underprediction_rate": float(np.mean(y_arr > p_arr)),
    }


def plot_model_diagnostics(
    val_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    q_preds: pd.DataFrame,
    ablation_df: pd.DataFrame,
) -> None:
    """Save diagnostic figures: predicted vs actual, zone x hour MAE heatmap, ablation, intervals."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Predicted vs Actual + Residuals by Vehicle + Error Heatmap
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.0))
    for veh, col in [("bike", "#1f77b4"), ("scooter", "#2ca02c"), ("car", "#d62728")]:
        mask = val_df["courier_vehicle"].to_numpy() == veh
        axes[0].scatter(y_true[mask], y_pred[mask], s=14, alpha=0.45, label=veh, color=col)
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    axes[0].plot(lims, lims, "k--", lw=1.2)
    axes[0].set_title("Validation: Predicted vs Actual (by Vehicle)")
    axes[0].set_xlabel("Actual delivery_minutes")
    axes[0].set_ylabel("Predicted delivery_minutes")
    axes[0].legend(fontsize=8)

    # Zone x hour bucket MAE heatmap
    diag = val_df.copy()
    diag["abs_err"] = np.abs(y_true - y_pred)
    diag["hour_bucket"] = pd.cut(
        pd.to_datetime(diag["order_placed_at"]).dt.hour,
        bins=[9, 11, 14, 17, 21, 24],
        labels=["10-11", "12-14 (Lunch)", "15-17", "18-21 (Dinner)", "22-23"],
    )
    piv = diag.pivot_table(index="city_zone", columns="hour_bucket", values="abs_err", aggfunc="mean", observed=False)
    im = axes[1].imshow(piv.to_numpy(), cmap="YlOrRd", aspect="auto")
    axes[1].set_xticks(range(len(piv.columns)))
    axes[1].set_xticklabels(piv.columns, rotation=25, ha="right", fontsize=8)
    axes[1].set_yticks(range(len(piv.index)))
    axes[1].set_yticklabels(piv.index, fontsize=9)
    for r in range(piv.shape[0]):
        for c in range(piv.shape[1]):
            val = piv.iloc[r, c]
            if np.isfinite(val):
                axes[1].text(c, r, f"{val:.1f}", ha="center", va="center", fontsize=8, color="black")
    axes[1].set_title("Validation MAE Heatmap: City Zone x Hour")
    fig.colorbar(im, ax=axes[1], shrink=0.8)

    # Forward ablation curve
    axes[2].plot(ablation_df["stage"], ablation_df["val_mae"], "o-", color="#1f77b4", lw=2)
    axes[2].fill_between(
        ablation_df["stage"],
        ablation_df["ci_low"],
        ablation_df["ci_high"],
        alpha=0.2,
        color="#1f77b4",
    )
    axes[2].set_xticks(ablation_df["stage"])
    axes[2].set_xticklabels(ablation_df["group_added"], rotation=25, ha="right", fontsize=8)
    axes[2].set_title("Phase 5: Cumulative Feature Ablation (Validation MAE)")
    axes[2].set_ylabel("Validation MAE (min)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_04_model_diagnostics_and_ablation.png", dpi=180)
    plt.close(fig)

    # 2. CQR Interval calibration plot (sorted sample of 120 validation orders)
    order_idx = np.argsort(y_pred)[:150] if len(y_pred) > 150 else np.arange(len(y_pred))
    fig, ax = plt.subplots(figsize=(12, 4.8))
    x_pos = np.arange(len(order_idx))
    lo = q_preds["pi80_low_cqr"].to_numpy()[order_idx]
    hi = q_preds["pi80_high_cqr"].to_numpy()[order_idx]
    mid = y_pred[order_idx]
    act = y_true[order_idx]
    ax.fill_between(x_pos, lo, hi, alpha=0.28, color="#4c78a8", label="CQR 80% Prediction Interval")
    ax.plot(x_pos, mid, color="#1f77b4", lw=1.4, label="Point Prediction (MAE model)")
    if "q_0.8" in q_preds.columns:
        ax.plot(x_pos, q_preds["q_0.8"].to_numpy()[order_idx], "--", color="#f58518", lw=1.2, label="Conservative Promise (tau=0.8)")
    inside = (act >= lo) & (act <= hi)
    ax.scatter(x_pos[inside], act[inside], s=14, color="#2ca02c", label="Actual (Inside PI)")
    ax.scatter(x_pos[~inside], act[~inside], s=22, color="#e45756", marker="x", label="Actual (Outside PI)")
    ax.set_title("Phase 6: CQR-Calibrated 80% Prediction Intervals (Sample of Validation Orders)")
    ax.set_xlabel("Orders sorted by predicted duration")
    ax.set_ylabel("delivery_minutes")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_05_cqr_prediction_intervals.png", dpi=180)
    plt.close(fig)
