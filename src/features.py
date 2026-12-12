"""Physics-informed, temporal, and interaction feature engineering."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import (
    ADVERSE_WEATHER_VALUES,
    FALLBACK_VEHICLE_SPEEDS_KMH,
    MAX_URBAN_SPEED_KMH,
    TARGET_COL,
    TIMESTAMP_COL,
)
from src.data import detect_impossible_rows

FEATURE_GROUPS: Dict[str, Dict[str, List[str]]] = {
    "base": {
        "num": ["restaurant_avg_prep_minutes", "distance_km", "items_count"],
        "cat": ["courier_vehicle"],
    },
    "temporal": {
        "num": [
            "hour_sin",
            "hour_cos",
            "hour_sin_2",
            "hour_cos_2",
            "dow_sin",
            "dow_cos",
            "month_sin",
            "month_cos",
            "is_weekend",
            "is_lunch_peak",
            "is_dinner_peak",
        ],
        "cat": [],
    },
    "physics": {
        "num": [
            "travel_time_prior",
            "prep_ratio",
            "prep_x_items",
            "prep_x_dinner_peak",
        ],
        "cat": [],
    },
    "weather_interaction": {
        "num": ["is_bad_weather", "distance_x_bad_weather", "weather_is_missing"],
        "cat": ["weather"],
    },
    "courier_experience": {
        "num": [
            "courier_trips_completed",
            "log_courier_trips",
            "load_per_item",
            "items_x_log_trips",
            "courier_trips_is_missing",
        ],
        "cat": [],
    },
    "context": {
        "num": ["order_subtotal", "subtotal_per_item"],
        "cat": ["cuisine", "city_zone"],
    },
}

ABLATION_STAGE_ORDER = [
    "base",
    "temporal",
    "physics",
    "weather_interaction",
    "courier_experience",
    "context",
]


def get_feature_columns(groups: Optional[List[str]] = None) -> Tuple[List[str], List[str]]:
    """Return ordered (numeric_cols, categorical_cols) for the requested feature groups."""
    selected = groups if groups is not None else ABLATION_STAGE_ORDER
    num_cols: List[str] = []
    cat_cols: List[str] = []
    for grp in selected:
        if grp not in FEATURE_GROUPS:
            raise KeyError(f"Unknown feature group '{grp}'.")
        num_cols.extend(FEATURE_GROUPS[grp]["num"])
        cat_cols.extend(FEATURE_GROUPS[grp]["cat"])
    return num_cols, cat_cols


def encode_cyclical(
    values: pd.Series | np.ndarray | float,
    period: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Encode periodic values onto the unit circle (sin, cos) in [-1, 1]."""
    if period <= 0:
        raise ValueError("period must be strictly positive.")
    angles = 2.0 * np.pi * (np.asarray(values, dtype=float) / float(period))
    return np.sin(angles), np.cos(angles)


def compute_vehicle_speed_priors(
    df: pd.DataFrame,
    y: Optional[pd.Series | np.ndarray] = None,
    max_speed_kmh: float = MAX_URBAN_SPEED_KMH,
) -> Dict[str, float]:
    """Estimate leakage-free median travel-only speed (km/h) per courier vehicle."""
    work = df.copy()
    if y is not None:
        work[TARGET_COL] = np.asarray(y, dtype=float)
    if TARGET_COL not in work.columns:
        return dict(FALLBACK_VEHICLE_SPEEDS_KMH)

    impossible_mask = detect_impossible_rows(work, max_speed_kmh=max_speed_kmh)
    valid = work.loc[~impossible_mask].copy()
    travel_min = valid[TARGET_COL].astype(float) - valid["restaurant_avg_prep_minutes"].astype(float)
    valid = valid.loc[travel_min > 0.5].copy()
    if valid.empty:
        return dict(FALLBACK_VEHICLE_SPEEDS_KMH)

    valid_travel_hours = (
        valid[TARGET_COL].astype(float) - valid["restaurant_avg_prep_minutes"].astype(float)
    ) / 60.0
    valid["travel_speed_kmh"] = valid["distance_km"].astype(float) / valid_travel_hours
    medians = valid.groupby("courier_vehicle")["travel_speed_kmh"].median().to_dict()

    speeds = dict(FALLBACK_VEHICLE_SPEEDS_KMH)
    for vehicle, speed in medians.items():
        if np.isfinite(speed) and speed > 0:
            speeds[str(vehicle)] = float(speed)
    return speeds


def compute_travel_time_prior(
    df: pd.DataFrame,
    vehicle_speeds_kmh: Dict[str, float],
) -> pd.Series:
    """Compute physical travel time baseline (minutes) = 60 * distance_km / v_prior(vehicle)."""
    if not vehicle_speeds_kmh:
        raise ValueError("vehicle_speeds_kmh cannot be empty.")
    default_speed = float(np.median(list(vehicle_speeds_kmh.values())))
    mapped_speed = (
        df["courier_vehicle"].astype(str).map(vehicle_speeds_kmh).fillna(default_speed).astype(float)
    )
    if (mapped_speed <= 0).any():
        raise ValueError("Vehicle speed priors must be strictly positive.")
    dist = df["distance_km"].astype(float)
    if (dist <= 0).any():
        raise ValueError("distance_km must be strictly positive to compute travel_time_prior.")
    return (dist / mapped_speed) * 60.0


def engineer_features(
    df: pd.DataFrame,
    vehicle_speeds_kmh: Optional[Dict[str, float]] = None,
) -> pd.DataFrame:
    """Create physics, temporal, missingness, and interaction features from raw order columns."""
    out = df.copy()
    speeds = vehicle_speeds_kmh or dict(FALLBACK_VEHICLE_SPEEDS_KMH)

    # Temporal features (bounded cyclical encodings; no raw timestamp passed to models)
    dt = pd.to_datetime(out[TIMESTAMP_COL])
    hour_float = dt.dt.hour + dt.dt.minute / 60.0 + dt.dt.second / 3600.0
    hour_sin, hour_cos = encode_cyclical(hour_float, 24.0)
    hour_sin_2, hour_cos_2 = encode_cyclical(hour_float, 12.0)
    dow_sin, dow_cos = encode_cyclical(dt.dt.dayofweek, 7.0)
    month_sin, month_cos = encode_cyclical(dt.dt.month - 1, 12.0)

    out["hour_float"] = hour_float
    out["hour_sin"] = hour_sin
    out["hour_cos"] = hour_cos
    out["hour_sin_2"] = hour_sin_2
    out["hour_cos_2"] = hour_cos_2
    out["dow_sin"] = dow_sin
    out["dow_cos"] = dow_cos
    out["month_sin"] = month_sin
    out["month_cos"] = month_cos
    out["is_weekend"] = (dt.dt.dayofweek >= 5).astype(float)
    out["is_lunch_peak"] = ((hour_float >= 11.5) & (hour_float <= 13.5)).astype(float)
    out["is_dinner_peak"] = ((hour_float >= 17.5) & (hour_float <= 20.5)).astype(float)

    # Physics features
    travel_prior = compute_travel_time_prior(out, speeds)
    prep = out["restaurant_avg_prep_minutes"].astype(float)
    items = out["items_count"].astype(float)
    dist = out["distance_km"].astype(float)

    out["travel_time_prior"] = travel_prior
    out["prep_ratio"] = prep / (prep + travel_prior)
    out["prep_x_items"] = prep * items
    out["prep_x_dinner_peak"] = prep * out["is_dinner_peak"]

    # Weather & missingness (leave missing weather NaN in bad-weather indicator for train-only imputation)
    weather_raw = out["weather"]
    out["weather_is_missing"] = weather_raw.isna().astype(float)
    is_bad = np.where(
        weather_raw.isna(),
        np.nan,
        weather_raw.astype(str).isin(ADVERSE_WEATHER_VALUES).astype(float),
    )
    out["is_bad_weather"] = is_bad
    out["distance_x_bad_weather"] = dist * out["is_bad_weather"]

    # Courier experience (preserve NaN so IterativeImputer fits strictly on training folds)
    trips = out["courier_trips_completed"].astype(float)
    out["courier_trips_is_missing"] = trips.isna().astype(float)
    log_trips = np.where(trips.isna(), np.nan, np.log1p(np.maximum(trips, 0.0)))
    out["log_courier_trips"] = log_trips
    out["load_per_item"] = np.where(trips.isna(), np.nan, items / np.log1p(np.maximum(trips, 0.0) + 1.0))
    out["items_x_log_trips"] = np.where(trips.isna(), np.nan, items * log_trips)

    # Context features
    out["subtotal_per_item"] = out["order_subtotal"].astype(float) / np.maximum(items, 1.0)
    return out


class DeliveryFeatureEngineer(BaseEstimator, TransformerMixin):
    """Leakage-free scikit-learn transformer that fits vehicle speed priors on training folds only."""

    def __init__(
        self,
        max_speed_kmh: float = MAX_URBAN_SPEED_KMH,
        vehicle_speeds: Optional[Dict[str, float]] = None,
    ) -> None:
        self.max_speed_kmh = max_speed_kmh
        self.vehicle_speeds = vehicle_speeds

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series | np.ndarray] = None) -> "DeliveryFeatureEngineer":
        if self.vehicle_speeds is not None:
            self.vehicle_speeds_ = dict(self.vehicle_speeds)
        elif y is not None:
            self.vehicle_speeds_ = compute_vehicle_speed_priors(
                X, y=y, max_speed_kmh=self.max_speed_kmh
            )
        else:
            self.vehicle_speeds_ = dict(FALLBACK_VEHICLE_SPEEDS_KMH)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        speeds = getattr(self, "vehicle_speeds_", self.vehicle_speeds or FALLBACK_VEHICLE_SPEEDS_KMH)
        return engineer_features(X, vehicle_speeds_kmh=speeds)
