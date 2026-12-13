"""Unit tests for Phase 2 physics and cyclical feature engineering."""

import numpy as np
import pandas as pd

from src.data import detect_impossible_rows
from src.features import (
    compute_travel_time_prior,
    compute_vehicle_speed_priors,
    encode_cyclical,
    engineer_features,
)


def test_travel_time_prior_is_positive():
    """Physics prior must be strictly positive for valid distances/vehicles."""
    df = pd.DataFrame(
        {
            "distance_km": [0.5, 2.5, 7.2, 12.0],
            "courier_vehicle": ["bike", "scooter", "car", "unknown_vehicle"],
        }
    )
    speeds = {"bike": 10.5, "scooter": 13.0, "car": 17.5}
    prior = compute_travel_time_prior(df, speeds)
    assert np.isfinite(prior).all()
    assert (prior > 0).all()
    # 12 km at median speed 13.0 km/h -> ~55.38 min; 2.5 km at 13.0 km/h -> 11.54 min
    assert np.isclose(prior.iloc[1], (2.5 / 13.0) * 60.0)


def test_cyclical_encoding_range():
    """sin/cos encodings must lie in [-1, 1] and preserve midnight continuity."""
    hours = np.linspace(0.0, 24.0, 49)
    sin_h, cos_h = encode_cyclical(hours, period=24.0)
    assert np.all(sin_h >= -1.0 - 1e-12) and np.all(sin_h <= 1.0 + 1e-12)
    assert np.all(cos_h >= -1.0 - 1e-12) and np.all(cos_h <= 1.0 + 1e-12)
    assert np.allclose(sin_h**2 + cos_h**2, 1.0, atol=1e-9)

    def h(hour_val: float) -> np.ndarray:
        s, c = encode_cyclical(hour_val, period=24.0)
        return np.array([float(s), float(c)])

    assert np.allclose(h(0), h(24), atol=1e-9)  # 0 and 24 identical on unit circle


def test_impossible_row_detector():
    """A row with distance=1km, prep=5min, delivery=3min must be flagged."""
    df = pd.DataFrame(
        {
            "distance_km": [1.0, 2.0, 3.0],
            "restaurant_avg_prep_minutes": [5.0, 10.0, 12.0],
            "delivery_minutes": [3.0, 25.0, -2.0],
        }
    )
    flagged = detect_impossible_rows(df, max_speed_kmh=40.0)
    assert bool(flagged.iloc[0]) is True
    assert bool(flagged.iloc[1]) is False
    assert bool(flagged.iloc[2]) is True


def test_speed_priors_exclude_impossible_and_engineer_no_leakage():
    """Speed priors ignore impossible rows and feature engineering requires no target column."""
    df = pd.DataFrame(
        {
            "order_id": [1, 2, 3, 4],
            "order_placed_at": [
                "2025-03-01 12:00:00",
                "2025-03-01 18:30:00",
                "2025-03-02 15:00:00",
                "2025-03-02 20:00:00",
            ],
            "restaurant_id": [1, 2, 3, 4],
            "cuisine": ["pizza", "thai", "indian", "salads"],
            "restaurant_avg_prep_minutes": [10.0, 12.0, 15.0, 8.0],
            "city_zone": ["downtown", "midtown", "uptown", "downtown"],
            "distance_km": [2.0, 3.0, 4.0, 2.0],
            "items_count": [2, 3, 1, 2],
            "order_subtotal": [20.0, 35.0, 15.0, 18.0],
            "courier_vehicle": ["bike", "scooter", "car", "bike"],
            "courier_trips_completed": [100.0, np.nan, 200.0, 50.0],
            "weather": ["clear", "rain", np.nan, "heavy_rain"],
            "delivery_minutes": [22.0, 27.0, 27.0, 5.0],  # row 4 is impossible (bound=11 min)
        }
    )
    speeds = compute_vehicle_speed_priors(df, max_speed_kmh=40.0)
    # Row 4 (bike impossible) must be excluded; row 1 gives 2.0 / ((22-10)/60) = 10.0 km/h
    assert np.isclose(speeds["bike"], 10.0)

    X_only = df.drop(columns=["delivery_minutes"])
    feats = engineer_features(X_only, vehicle_speeds_kmh=speeds)
    assert "travel_time_prior" in feats.columns
    assert "prep_ratio" in feats.columns
    assert np.isnan(feats.loc[1, "courier_trips_completed"])  # preserves NaN for pipeline imputer
    assert feats.loc[1, "courier_trips_is_missing"] == 1.0
    assert feats.loc[2, "weather_is_missing"] == 1.0


def test_exact_rush_hour_boundaries_and_zone_vehicle_priors():
    """Lunch [11:00, 14:00), dinner [18:00, 21:00), MCAR weather priors, and zone x vehicle speeds."""
    from src.features import DeliveryFeatureEngineer, compute_zone_vehicle_speed_priors

    df = pd.DataFrame(
        {
            "order_id": [1, 2, 3, 4, 5, 6],
            "order_placed_at": [
                "2025-03-01 10:59:00",  # off-peak
                "2025-03-01 11:00:00",  # lunch peak start
                "2025-03-01 13:59:00",  # lunch peak end
                "2025-03-01 17:45:00",  # off-peak (pre-dinner)
                "2025-03-01 18:00:00",  # dinner peak start
                "2025-03-01 21:00:00",  # off-peak (post-dinner)
            ],
            "restaurant_id": [1, 2, 3, 4, 5, 6],
            "cuisine": ["pizza"] * 6,
            "restaurant_avg_prep_minutes": [10.0] * 6,
            "city_zone": ["downtown", "downtown", "suburbs_south", "suburbs_south", "downtown", "midtown"],
            "distance_km": [2.0, 2.0, 6.0, 6.0, 2.0, 3.0],
            "items_count": [2] * 6,
            "order_subtotal": [25.0] * 6,
            "courier_vehicle": ["car", "car", "car", "car", "scooter", "bike"],
            "courier_trips_completed": [100.0, 100.0, np.nan, 200.0, 50.0, 80.0],
            "weather": ["clear", "rain", np.nan, "heavy_rain", "clear", "clear"],
            "delivery_minutes": [24.0, 26.0, 30.0, 32.0, 22.0, 28.0],
        }
    )
    X = df.drop(columns=["delivery_minutes"])
    y = df["delivery_minutes"].to_numpy()

    zv = compute_zone_vehicle_speed_priors(df, max_speed_kmh=40.0)
    assert zv[("suburbs_south", "car")] > zv[("downtown", "car")]

    fe = DeliveryFeatureEngineer().fit(X, y)
    feats = fe.transform(X)
    assert list(feats["is_lunch_peak"]) == [0.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    assert list(feats["is_dinner_peak"]) == [0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    # Missing weather row (index 2) gets empirical train-fold prior P(rain) = 1/5 = 0.2
    assert np.isclose(feats.loc[2, "is_rain_prob"], 0.2)
    assert np.isclose(feats.loc[2, "is_heavy_rain_prob"], 0.2)
    assert np.isfinite(feats.loc[2, "log_courier_trips_imputed"])

