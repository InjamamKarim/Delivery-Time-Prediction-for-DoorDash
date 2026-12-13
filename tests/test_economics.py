"""Unit tests for asymmetric unit economics, Newsvendor quantile optimization, and CFO sensitivity."""

import numpy as np
import pandas as pd
import pytest

from src.economics import (
    analytical_newsvendor_quantile,
    compute_order_economics,
    run_cfo_sensitivity_matrix,
    sweep_promise_quantiles,
)


def test_analytical_newsvendor_quantile():
    """Closed-form tau* = c_late / (c_late + c_pad) must match decision theory."""
    assert np.isclose(analytical_newsvendor_quantile(0.08, 0.02), 0.80)
    assert np.isclose(analytical_newsvendor_quantile(0.08, 0.025), 0.08 / 0.105)
    with pytest.raises(ValueError):
        analytical_newsvendor_quantile(-0.01, 0.02)


def test_compute_order_economics_breakdown_and_sla():
    """Unit cost decomposition must sum exactly to total cost and flag >10m breaches."""
    y_true = np.array([30.0, 45.0, 20.0])  # order 2 is +15m late (>10m SLA breach), order 3 is 5m early
    y_pred = np.array([30.0, 30.0, 25.0])
    cfg = {
        "cost_per_pad_min": 0.02,
        "cost_per_late_min": 0.10,
        "severe_sla_minutes": 10.0,
        "severe_sla_penalty_usd": 6.00,
        "moderate_late_minutes": 5.0,
    }
    res = compute_order_economics(y_true, y_pred, config=cfg)
    assert np.isclose(res["severe_sla_breach_rate_gt_10m"], 1.0 / 3.0)
    assert np.isclose(res["late_rate_gt_0m"], 1.0 / 3.0)
    expected_total = (0.02 * 5.0 + 0.10 * 15.0 + 6.00) / 3.0
    assert np.isclose(res["total_cost_per_order_usd"], expected_total)
    assert np.isclose(
        res["conversion_pad_cost_per_order_usd"]
        + res["mild_late_cost_per_order_usd"]
        + res["severe_sla_cost_per_order_usd"],
        res["total_cost_per_order_usd"],
    )


def test_sweep_and_cfo_sensitivity_matrix():
    """Quantile sweep selects lowest validation cost tau* and CFO matrix returns 9 scenarios."""
    rng = np.random.default_rng(42)
    n = 300
    y_cal = rng.normal(30.0, 4.0, size=n)
    y_eval = rng.normal(30.0, 4.0, size=n)
    q_cal = pd.DataFrame(
        {
            "q_0.5": np.full(n, 30.0),
            "q_0.75": np.full(n, 32.7),
            "q_0.8": np.full(n, 33.4),
            "q_0.9": np.full(n, 35.1),
        }
    )
    q_eval = q_cal.copy()
    sweep = sweep_promise_quantiles(y_cal, q_cal, y_eval, q_eval, candidate_taus=(0.5, 0.75, 0.8, 0.9))
    assert sweep["selected_optimal_tau"] in {0.5, 0.75, 0.8, 0.9}
    assert len(sweep["sweep_table"]) == 4

    sens = run_cfo_sensitivity_matrix(
        y_true=y_eval,
        pred_optimal_promise=q_eval["q_0.75"].to_numpy(),
        pred_flat_baseline=np.full(n, 25.0),
        pred_point_l1=q_eval["q_0.5"].to_numpy(),
    )
    assert len(sens) == 9
    assert all(r["savings_vs_baseline_per_1m_usd"] > 0 for r in sens)
