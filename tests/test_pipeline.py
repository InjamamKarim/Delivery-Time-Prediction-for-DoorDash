"""Unit tests for Phase 4 & 6 sklearn Pipeline, leakage-free imputation, and baselines."""

import numpy as np
import pandas as pd

from src.pipeline import (
    ConformalQuantilePredictor,
    build_boosting_pipeline,
    build_spline_ridge_pipeline,
)


def _make_synthetic_orders(n: int = 120, seed: int = 42, trips_shift: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    prep = rng.uniform(6.0, 20.0, size=n)
    dist = rng.uniform(0.8, 10.0, size=n)
    items = rng.integers(1, 6, size=n)
    veh = rng.choice(["bike", "scooter", "car"], size=n)
    weather = rng.choice(["clear", "cloudy", "rain", "heavy_rain"], size=n)
    trips = rng.uniform(20.0, 300.0, size=n) + trips_shift
    subtotal = items * rng.uniform(8.0, 15.0, size=n)

    df = pd.DataFrame(
        {
            "order_id": np.arange(1, n + 1),
            "order_placed_at": pd.date_range("2025-03-01 10:00:00", periods=n, freq="2h"),
            "restaurant_id": rng.integers(1, 20, size=n),
            "cuisine": rng.choice(["pizza", "thai", "indian", "salads"], size=n),
            "restaurant_avg_prep_minutes": prep,
            "city_zone": rng.choice(["downtown", "midtown", "uptown"], size=n),
            "distance_km": dist,
            "items_count": items,
            "order_subtotal": subtotal,
            "courier_vehicle": veh,
            "courier_trips_completed": trips,
            "weather": weather,
        }
    )
    # Introduce missing values
    df.loc[rng.choice(n, size=max(5, n // 10), replace=False), "courier_trips_completed"] = np.nan
    df.loc[rng.choice(n, size=max(4, n // 12), replace=False), "weather"] = np.nan

    speed_map = {"bike": 12.0, "scooter": 16.0, "car": 22.0}
    v_arr = df["courier_vehicle"].map(speed_map).to_numpy()
    bad_w = df["weather"].isin(["rain", "heavy_rain"]).astype(float).to_numpy()
    y = (
        2.0
        + 1.1 * prep
        + (dist / v_arr) * 60.0
        + 0.7 * items
        + 0.5 * dist * bad_w
        + rng.normal(0.0, 1.5, size=n)
    )
    df["delivery_minutes"] = np.maximum(y, 8.0)
    return df


def test_pipeline_no_nan_after_transform():
    """ColumnTransformer output must contain no NaN after fit_transform."""
    df = _make_synthetic_orders(100, seed=7)
    X = df.drop(columns=["delivery_minutes"])
    y = df["delivery_minutes"].to_numpy()

    for pipe in [
        build_spline_ridge_pipeline(),
        build_boosting_pipeline(max_iter=30, min_samples_leaf=5),
    ]:
        pipe.named_steps["features"].fit(X, y)
        X_feat = pipe.named_steps["features"].transform(X)
        X_mat = pipe.named_steps["prep"].fit_transform(X_feat, y)
        assert not np.isnan(X_mat).any(), "Transformed matrix must contain zero NaNs."


def test_pipeline_fit_on_train_only():
    """Imputer statistics must not be influenced by validation data."""
    train_df = _make_synthetic_orders(80, seed=1, trips_shift=0.0)
    # Validation has extreme shifted courier_trips_completed (~10,000+) and missing rows
    val_df = _make_synthetic_orders(60, seed=2, trips_shift=10000.0)
    val_df.loc[:5, "courier_trips_completed"] = np.nan

    pipe = build_boosting_pipeline(max_iter=20, min_samples_leaf=5)
    X_tr = train_df.drop(columns=["delivery_minutes"])
    y_tr = train_df["delivery_minutes"].to_numpy()
    X_val = val_df.drop(columns=["delivery_minutes"])

    pipe.fit(X_tr, y_tr)

    X_val_feat = pipe.named_steps["features"].transform(X_val)
    prep = pipe.named_steps["prep"]
    X_val_trans = prep.transform(X_val_feat)
    feat_names = list(prep.get_feature_names_out())
    trips_col_idx = feat_names.index("courier_trips_completed")

    # Inverse-scale imputed values for missing validation rows back to original trips scale
    num_pipe = prep.named_transformers_["num"]
    scaler = num_pipe.named_steps["scaler"]
    # Identify index of courier_trips_completed inside numeric transformer
    num_cols = list(prep.transformers_[0][2])
    num_idx = num_cols.index("courier_trips_completed")
    imputed_scaled = X_val_trans[:6, trips_col_idx]
    imputed_orig = imputed_scaled * scaler.scale_[num_idx] + scaler.mean_[num_idx]

    train_med = train_df["courier_trips_completed"].median()
    val_med = val_df["courier_trips_completed"].median()
    assert abs(np.mean(imputed_orig) - train_med) < 500.0
    assert abs(np.mean(imputed_orig) - val_med) > 5000.0


def test_model_beats_baseline():
    """On a small synthetic dataset, model MAE < mean-baseline MAE."""
    df = _make_synthetic_orders(240, seed=11)
    tr, val = df.iloc[:160].copy(), df.iloc[160:].copy()
    X_tr, y_tr = tr.drop(columns=["delivery_minutes"]), tr["delivery_minutes"].to_numpy()
    X_val, y_val = val.drop(columns=["delivery_minutes"]), val["delivery_minutes"].to_numpy()

    baseline_mae = np.mean(np.abs(y_val - np.mean(y_tr)))

    ridge_pipe = build_spline_ridge_pipeline()
    ridge_pipe.fit(X_tr, y_tr)
    ridge_mae = np.mean(np.abs(y_val - ridge_pipe.predict(X_val)))

    boost_pipe = build_boosting_pipeline(max_iter=80, min_samples_leaf=10)
    boost_pipe.fit(X_tr, y_tr)
    boost_mae = np.mean(np.abs(y_val - boost_pipe.predict(X_val)))

    assert ridge_mae < baseline_mae
    assert boost_mae < baseline_mae


def test_cqr_quantiles_monotonic_and_calibrated():
    """Quantile predictions must be non-crossing and CQR adjustment produces valid intervals."""
    df = _make_synthetic_orders(240, seed=19)
    tr, cal, te = df.iloc[:140], df.iloc[140:190], df.iloc[190:]
    X_tr, y_tr = tr.drop(columns=["delivery_minutes"]), tr["delivery_minutes"].to_numpy()
    X_cal, y_cal = cal.drop(columns=["delivery_minutes"]), cal["delivery_minutes"].to_numpy()
    X_te = te.drop(columns=["delivery_minutes"])

    cqr = ConformalQuantilePredictor(
        quantiles=(0.1, 0.5, 0.8, 0.9),
        model_params={"max_iter": 50, "min_samples_leaf": 10},
    )
    cqr.fit(X_tr, y_tr)
    cqr.calibrate_cqr(X_cal, y_cal, alpha=0.2)
    q_df = cqr.predict_quantiles(X_te, apply_cqr=True)

    assert (q_df["q_0.1"] <= q_df["q_0.5"]).all()
    assert (q_df["q_0.5"] <= q_df["q_0.8"]).all()
    assert (q_df["q_0.8"] <= q_df["q_0.9"]).all()
    assert (q_df["pi80_low_cqr"] <= q_df["pi80_high_cqr"]).all()


def test_tiered_physics_huber_hybrid_and_mondrian_cqr():
    """Tier 1 Physics-Huber, Tier 3 Hybrid, and Linear Mondrian CQR must beat baseline and stay monotonic."""
    from src.pipeline import (
        build_hybrid_physics_gbdt_pipeline,
        build_physics_huber_pipeline,
    )

    df = _make_synthetic_orders(280, seed=29)
    tr, cal, te = df.iloc[:160], df.iloc[160:220], df.iloc[220:]
    X_tr, y_tr = tr.drop(columns=["delivery_minutes"]), tr["delivery_minutes"].to_numpy()
    X_cal, y_cal = cal.drop(columns=["delivery_minutes"]), cal["delivery_minutes"].to_numpy()
    X_te, y_te = te.drop(columns=["delivery_minutes"]), te["delivery_minutes"].to_numpy()

    base_mae = np.mean(np.abs(y_te - np.mean(y_tr)))

    huber = build_physics_huber_pipeline().fit(X_tr, y_tr)
    huber_mae = np.mean(np.abs(y_te - huber.predict(X_te)))
    assert huber_mae < base_mae

    hybrid = build_hybrid_physics_gbdt_pipeline(res_max_iter=30, res_min_samples_leaf=10).fit(X_tr, y_tr)
    hybrid_mae = np.mean(np.abs(y_te - hybrid.predict(X_te)))
    assert hybrid_mae < base_mae

    cqr = ConformalQuantilePredictor(
        quantiles=(0.1, 0.5, 0.75, 0.8, 0.9),
        backend="linear_quantile",
    )
    cqr.fit(X_tr, y_tr)
    adjs = cqr.calibrate_mondrian_cqr(X_cal, y_cal, alpha=0.2)
    assert set(adjs.keys()).issubset({"clear_or_cloudy", "adverse_or_missing"})
    q_df = cqr.predict_quantiles(X_te, apply_cqr=True)
    assert "pi80_low_mondrian" in q_df.columns and "pi80_high_mondrian" in q_df.columns
    assert (q_df["pi80_low_mondrian"] <= q_df["pi80_high_mondrian"]).all()
    assert (q_df["q_0.5"] <= q_df["q_0.75"]).all() and (q_df["q_0.75"] <= q_df["q_0.8"]).all()

