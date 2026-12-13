"""Unit tests for MLOps monitoring: PSI drift, subgroup calibration, and Switchback A/B power."""

import numpy as np
import pandas as pd

from src.monitoring import (
    compute_drift_report,
    compute_psi_categorical,
    compute_psi_numeric,
    compute_subgroup_calibration,
    compute_switchback_experiment_design,
)


def test_psi_numeric_and_categorical_stability():
    """Identical distributions have PSI ~ 0; shifted distributions have high PSI."""
    rng = np.random.default_rng(7)
    ref = rng.normal(10.0, 2.0, size=1000)
    same = rng.normal(10.0, 2.0, size=1000)
    shifted = rng.normal(16.0, 2.0, size=1000)

    assert compute_psi_numeric(ref, same) < 0.05
    assert compute_psi_numeric(ref, shifted) > 0.50

    s_ref = pd.Series(["clear"] * 70 + ["rain"] * 30)
    s_same = pd.Series(["clear"] * 68 + ["rain"] * 32)
    s_shift = pd.Series(["clear"] * 20 + ["rain"] * 80)
    assert compute_psi_categorical(s_ref, s_same) < 0.02
    assert compute_psi_categorical(s_ref, s_shift) > 0.50


def test_drift_report_and_subgroup_calibration():
    """Drift report and subgroup calibration produce structured summaries."""
    rng = np.random.default_rng(13)
    n = 120
    df = pd.DataFrame(
        {
            "order_placed_at": pd.date_range("2025-07-01 10:00:00", periods=n, freq="1h"),
            "distance_km": rng.uniform(1.0, 8.0, size=n),
            "restaurant_avg_prep_minutes": rng.uniform(8.0, 20.0, size=n),
            "items_count": rng.integers(1, 5, size=n),
            "order_subtotal": rng.uniform(15.0, 60.0, size=n),
            "courier_trips_completed": rng.uniform(10.0, 300.0, size=n),
            "city_zone": rng.choice(["downtown", "midtown"], size=n),
            "courier_vehicle": rng.choice(["bike", "car"], size=n),
            "weather": rng.choice(["clear", "rain"], size=n),
            "cuisine": rng.choice(["pizza", "thai"], size=n),
        }
    )
    drift = compute_drift_report(df, {"eval": df.copy()})
    assert drift["eval"]["overall_status"] == "stable"
    assert drift["eval"]["max_psi"] < 1e-6

    y_true = np.full(n, 30.0)
    y_pred = np.full(n, 30.0)
    q_df = pd.DataFrame(
        {
            "pi80_low_cqr": np.full(n, 25.0),
            "pi80_high_cqr": np.full(n, 35.0),
            "pi80_low_mondrian": np.full(n, 24.0),
            "pi80_high_mondrian": np.full(n, 36.0),
        }
    )
    sub = compute_subgroup_calibration(df, y_true, y_pred, q_df)
    assert "weather" in sub and "time_regime" in sub
    assert all(r["mondrian_cqr_coverage"] == 1.0 for r in sub["weather"])


def test_switchback_experiment_design_vif():
    """Switchback sample size must exceed naive i.i.d. size by design effect VIF = 1 + (m-1)*ICC."""
    design = compute_switchback_experiment_design(
        baseline_mae_std=4.5,
        baseline_severe_late_rate=0.12,
        mde_mae_min=0.20,
        mde_severe_late_abs=0.015,
        orders_per_city_hour=100,
        icc_cluster=0.03,
    )
    expected_vif = 1.0 + 99 * 0.03
    assert np.isclose(design["design_effect_vif"], expected_vif)
    assert design["mae_experiment"]["switchback_orders_per_arm"] > design["mae_experiment"]["iid_orders_per_arm"]
    assert design["severe_sla_experiment"]["switchback_orders_per_arm"] > design["severe_sla_experiment"]["iid_orders_per_arm"]
