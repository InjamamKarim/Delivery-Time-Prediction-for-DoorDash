"""Physics-informed, spatial-modal, temporal, and interaction feature engineering."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import (
    ADVERSE_WEATHER_VALUES,
    CITY_ZONES,
    COURIER_VEHICLES,
    DINNER_PEAK_END_HOUR,
    DINNER_PEAK_START_HOUR,
    FALLBACK_VEHICLE_SPEEDS_KMH,
    LUNCH_PEAK_END_HOUR,
    LUNCH_PEAK_START_HOUR,
    MAX_URBAN_SPEED_KMH,
    TARGET_COL,
    TIMESTAMP_COL,
)
from src.data import detect_impossible_rows

ZONE_VEHICLE_DISTANCE_COLS: List[str] = [
    f"dist_{zone}_{veh}" for zone in CITY_ZONES for veh in COURIER_VEHICLES
]

# Parsimonious, mathematically identifiable physics basis for Tier 1 Robust Linear & Quantile models
PHYSICS_STRUCTURED_COLS: List[str] = [
    "restaurant_avg_prep_minutes",
    "prep_x_peak",
    "items_count",
    "is_bike",
    "is_car",
    *ZONE_VEHICLE_DISTANCE_COLS,
    "is_rain_prob",
    "is_heavy_rain_prob",
    "dist_x_rain",
    "dist_x_heavy_rain",
    "is_lunch_peak",
    "is_dinner_peak",
    "is_weekend",
    "peak_x_downtown",
    "log_courier_trips_imputed",
]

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
            "is_peak",
            "peak_x_downtown",
        ],
        "cat": [],
    },
    "physics": {
        "num": [
            "travel_time_prior",
            "travel_time_prior_zv",
            "prep_ratio",
            "prep_x_items",
            "prep_x_peak",
            "prep_x_dinner_peak",
        ],
        "cat": [],
    },
    "weather_interaction": {
        "num": [
            "is_bad_weather",
            "distance_x_bad_weather",
            "is_rain_prob",
            "is_heavy_rain_prob",
            "dist_x_rain",
            "dist_x_heavy_rain",
            "weather_is_missing",
        ],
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


def compute_zone_vehicle_speed_priors(
    df: pd.DataFrame,
    y: Optional[pd.Series | np.ndarray] = None,
    max_speed_kmh: float = MAX_URBAN_SPEED_KMH,
    min_cell_count: int = 10,
) -> Dict[Tuple[str, str], float]:
    """Estimate leakage-free median travel speed (km/h) per (city_zone, courier_vehicle) cell.

    Uses empirical Bayes shrinkage toward the vehicle-level speed prior for sparse cells.
    """
    veh_speeds = compute_vehicle_speed_priors(df, y=y, max_speed_kmh=max_speed_kmh)
    work = df.copy()
    if y is not None:
        work[TARGET_COL] = np.asarray(y, dtype=float)
    if TARGET_COL not in work.columns or "city_zone" not in work.columns:
        return {
            (z, v): veh_speeds.get(v, FALLBACK_VEHICLE_SPEEDS_KMH[v])
            for z in CITY_ZONES
            for v in COURIER_VEHICLES
        }

    impossible_mask = detect_impossible_rows(work, max_speed_kmh=max_speed_kmh)
    valid = work.loc[~impossible_mask].copy()
    travel_min = valid[TARGET_COL].astype(float) - valid["restaurant_avg_prep_minutes"].astype(float)
    valid = valid.loc[travel_min > 0.5].copy()
    if valid.empty:
        return {
            (z, v): veh_speeds.get(v, FALLBACK_VEHICLE_SPEEDS_KMH[v])
            for z in CITY_ZONES
            for v in COURIER_VEHICLES
        }

    valid["travel_speed_kmh"] = valid["distance_km"].astype(float) / (
        (valid[TARGET_COL].astype(float) - valid["restaurant_avg_prep_minutes"].astype(float)) / 60.0
    )

    zv_speeds: Dict[Tuple[str, str], float] = {}
    grouped = valid.groupby(["city_zone", "courier_vehicle"])["travel_speed_kmh"]
    for (zone, veh), series in grouped:
        n_cell = len(series)
        med = float(series.median())
        prior = veh_speeds.get(str(veh), float(np.median(list(veh_speeds.values()))))
        if np.isfinite(med) and med > 0:
            # Smooth shrinkage weight n / (n + min_cell_count) toward vehicle prior
            w = n_cell / (n_cell + float(min_cell_count))
            zv_speeds[(str(zone), str(veh))] = float(w * med + (1.0 - w) * prior)
        else:
            zv_speeds[(str(zone), str(veh))] = float(prior)
    return zv_speeds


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


def compute_zone_vehicle_travel_time_prior(
    df: pd.DataFrame,
    zone_vehicle_speeds_kmh: Dict[Tuple[str, str], float],
    vehicle_speeds_kmh: Dict[str, float],
) -> pd.Series:
    """Compute spatial-modal physical travel time prior = 60 * distance_km / v(zone, vehicle)."""
    default_speed = float(np.median(list(vehicle_speeds_kmh.values())))
    zones = df["city_zone"].astype(str).to_numpy()
    vehs = df["courier_vehicle"].astype(str).to_numpy()
    speeds = np.array(
        [
            zone_vehicle_speeds_kmh.get((z, v), vehicle_speeds_kmh.get(v, default_speed))
            for z, v in zip(zones, vehs)
        ],
        dtype=float,
    )
    if (speeds <= 0).any():
        raise ValueError("Zone-vehicle speed priors must be strictly positive.")
    dist = df["distance_km"].astype(float).to_numpy()
    if (dist <= 0).any():
        raise ValueError("distance_km must be strictly positive.")
    return pd.Series((dist / speeds) * 60.0, index=df.index, name="travel_time_prior_zv")


def engineer_features(
    df: pd.DataFrame,
    vehicle_speeds_kmh: Optional[Dict[str, float]] = None,
    zone_vehicle_speeds_kmh: Optional[Dict[Tuple[str, str], float]] = None,
    weather_priors: Optional[Dict[str, float]] = None,
    median_log_trips: Optional[float] = None,
) -> pd.DataFrame:
    """Create physics, spatial-modal, temporal, missingness, and interaction features."""
    out = df.copy()
    speeds = vehicle_speeds_kmh or dict(FALLBACK_VEHICLE_SPEEDS_KMH)
    zv_speeds = zone_vehicle_speeds_kmh or {}
    w_priors = weather_priors or {"rain": 0.13, "heavy_rain": 0.05}

    # Temporal features (exact step-boundary peak flags + bounded cyclical harmonics)
    dt = pd.to_datetime(out[TIMESTAMP_COL])
    hour_int = dt.dt.hour
    hour_float = hour_int + dt.dt.minute / 60.0 + dt.dt.second / 3600.0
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

    # Exact empirical rush-hour step windows: [11:00, 14:00) and [18:00, 21:00)
    out["is_lunch_peak"] = (
        (hour_int >= LUNCH_PEAK_START_HOUR) & (hour_int < LUNCH_PEAK_END_HOUR)
    ).astype(float)
    out["is_dinner_peak"] = (
        (hour_int >= DINNER_PEAK_START_HOUR) & (hour_int < DINNER_PEAK_END_HOUR)
    ).astype(float)
    out["is_peak"] = ((out["is_lunch_peak"] == 1.0) | (out["is_dinner_peak"] == 1.0)).astype(float)
    out["peak_x_downtown"] = out["is_peak"] * (out["city_zone"].astype(str) == "downtown").astype(float)

    # Physics & spatial-modal features
    travel_prior = compute_travel_time_prior(out, speeds)
    travel_prior_zv = compute_zone_vehicle_travel_time_prior(out, zv_speeds, speeds)
    prep = out["restaurant_avg_prep_minutes"].astype(float)
    items = out["items_count"].astype(float)
    dist = out["distance_km"].astype(float)

    out["travel_time_prior"] = travel_prior
    out["travel_time_prior_zv"] = travel_prior_zv
    out["prep_ratio"] = prep / (prep + travel_prior_zv)
    out["prep_x_items"] = prep * items
    out["prep_x_peak"] = prep * out["is_peak"]
    out["prep_x_dinner_peak"] = prep * out["is_dinner_peak"]

    # Vehicle intercepts (reference = scooter) & exact zone x vehicle distance basis
    veh_str = out["courier_vehicle"].astype(str)
    zone_str = out["city_zone"].astype(str)
    out["is_bike"] = (veh_str == "bike").astype(float)
    out["is_car"] = (veh_str == "car").astype(float)
    for zone in CITY_ZONES:
        z_mask = zone_str == zone
        for veh in COURIER_VEHICLES:
            out[f"dist_{zone}_{veh}"] = dist * (z_mask & (veh_str == veh)).astype(float)

    # Graded weather-distance physics + MCAR Bayes-optimal prior imputation
    weather_raw = out["weather"]
    is_w_miss = weather_raw.isna()
    out["weather_is_missing"] = is_w_miss.astype(float)
    is_bad = np.where(
        is_w_miss,
        np.nan,
        weather_raw.astype(str).isin(ADVERSE_WEATHER_VALUES).astype(float),
    )
    out["is_bad_weather"] = is_bad
    out["distance_x_bad_weather"] = dist * out["is_bad_weather"]

    p_rain = float(w_priors.get("rain", 0.13))
    p_hr = float(w_priors.get("heavy_rain", 0.05))
    is_rain_prob = np.where(is_w_miss, p_rain, (weather_raw.astype(str) == "rain").astype(float))
    is_hr_prob = np.where(is_w_miss, p_hr, (weather_raw.astype(str) == "heavy_rain").astype(float))
    out["is_rain_prob"] = is_rain_prob
    out["is_heavy_rain_prob"] = is_hr_prob
    out["dist_x_rain"] = dist * is_rain_prob
    out["dist_x_heavy_rain"] = dist * is_hr_prob

    # Courier experience (preserve NaN in raw columns for pipeline imputer; provide train-fitted imputed log_trips)
    trips = out["courier_trips_completed"].astype(float)
    out["courier_trips_is_missing"] = trips.isna().astype(float)
    log_trips = np.where(trips.isna(), np.nan, np.log1p(np.maximum(trips, 0.0)))
    out["log_courier_trips"] = log_trips
    fallback_lt = (
        float(median_log_trips)
        if median_log_trips is not None and np.isfinite(median_log_trips)
        else (float(np.nanmedian(log_trips)) if np.isfinite(log_trips).any() else 4.8)
    )
    out["log_courier_trips_imputed"] = np.where(np.isnan(log_trips), fallback_lt, log_trips)
    out["load_per_item"] = np.where(trips.isna(), np.nan, items / np.log1p(np.maximum(trips, 0.0) + 1.0))
    out["items_x_log_trips"] = np.where(trips.isna(), np.nan, items * log_trips)

    # Context features
    out["subtotal_per_item"] = out["order_subtotal"].astype(float) / np.maximum(items, 1.0)
    return out


class DeliveryFeatureEngineer(BaseEstimator, TransformerMixin):
    """Leakage-free scikit-learn transformer fitting speeds and MCAR priors on training folds only."""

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

        if y is not None:
            self.zone_vehicle_speeds_ = compute_zone_vehicle_speed_priors(
                X, y=y, max_speed_kmh=self.max_speed_kmh
            )
        else:
            self.zone_vehicle_speeds_ = {}

        # Empirical MCAR weather priors strictly from training fold
        w_obs = X["weather"].dropna().astype(str)
        if len(w_obs) > 0:
            self.weather_priors_ = {
                "rain": float((w_obs == "rain").mean()),
                "heavy_rain": float((w_obs == "heavy_rain").mean()),
            }
        else:
            self.weather_priors_ = {"rain": 0.13, "heavy_rain": 0.05}

        # Median log1p(courier_trips_completed) strictly from training fold
        trips_obs = X["courier_trips_completed"].dropna().astype(float)
        self.median_log_trips_ = (
            float(np.median(np.log1p(np.maximum(trips_obs, 0.0))))
            if len(trips_obs) > 0
            else 4.8
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        speeds = getattr(self, "vehicle_speeds_", self.vehicle_speeds or FALLBACK_VEHICLE_SPEEDS_KMH)
        zv_speeds = getattr(self, "zone_vehicle_speeds_", {})
        w_priors = getattr(self, "weather_priors_", {"rain": 0.13, "heavy_rain": 0.05})
        med_lt = getattr(self, "median_log_trips_", 4.8)
        return engineer_features(
            X,
            vehicle_speeds_kmh=speeds,
            zone_vehicle_speeds_kmh=zv_speeds,
            weather_priors=w_priors,
            median_log_trips=med_lt,
        )
