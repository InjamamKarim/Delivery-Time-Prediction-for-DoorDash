"""Data loading, physical extreme classification, temporal splitting, and data dictionary."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from src.config import (
    CATEGORICAL_RAW_COLS,
    HOLDOUT_MONTHS,
    ID_COL,
    MAX_DELIVERY_MINUTES,
    MAX_URBAN_SPEED_KMH,
    NUMERIC_RAW_COLS,
    RESTAURANT_ID_COL,
    TARGET_COL,
    TEST_PATH,
    TIMESTAMP_COL,
    TRAIN_MONTHS,
    TRAIN_PATH,
    VAL_MONTHS,
)


def load_dataset(path: Path | str) -> pd.DataFrame:
    """Load a raw CSV file, parse order_placed_at, and sort chronologically."""
    df = pd.read_csv(path)
    df[TIMESTAMP_COL] = pd.to_datetime(df[TIMESTAMP_COL])
    df = df.sort_values([TIMESTAMP_COL, ID_COL]).reset_index(drop=True)
    return df


def load_raw_data(
    train_path: Path | str = TRAIN_PATH,
    test_path: Path | str = TEST_PATH,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load training and test CSV datasets."""
    return load_dataset(train_path), load_dataset(test_path)


def compute_physical_lower_bound(
    df: pd.DataFrame,
    max_speed_kmh: float = MAX_URBAN_SPEED_KMH,
) -> pd.Series:
    """Compute physical minimum delivery time: prep + distance / max_speed (in minutes)."""
    if max_speed_kmh <= 0:
        raise ValueError("max_speed_kmh must be strictly positive.")
    travel_min = (df["distance_km"].astype(float) / float(max_speed_kmh)) * 60.0
    return df["restaurant_avg_prep_minutes"].astype(float) + travel_min


def detect_impossible_rows(
    df: pd.DataFrame,
    max_speed_kmh: float = MAX_URBAN_SPEED_KMH,
    max_delivery_minutes: float = MAX_DELIVERY_MINUTES,
) -> pd.Series:
    """Flag rows that are physically impossible or invalid target recordings."""
    if TARGET_COL not in df.columns:
        raise KeyError(f"Column '{TARGET_COL}' is required to detect impossible rows.")
    target = df[TARGET_COL].astype(float)
    lower_bound = compute_physical_lower_bound(df, max_speed_kmh=max_speed_kmh)
    is_data_error = target.isna() | (target <= 0.0) | (target > max_delivery_minutes)
    is_impossible = target < lower_bound
    return is_data_error | is_impossible


def classify_delivery_extremes(
    df: pd.DataFrame,
    max_speed_kmh: float = MAX_URBAN_SPEED_KMH,
    max_delivery_minutes: float = MAX_DELIVERY_MINUTES,
) -> pd.DataFrame:
    """Classify rows into normal, operational_extreme, impossible, or data_error buckets."""
    out = df.copy()
    target = out[TARGET_COL].astype(float)
    lower_bound = compute_physical_lower_bound(out, max_speed_kmh=max_speed_kmh)

    q1, median, q3 = np.nanpercentile(target, [25.0, 50.0, 75.0])
    iqr = float(q3 - q1)
    mad = float(np.nanmedian(np.abs(target - median)))
    mad_scale = 1.4826 * mad if mad > 0 else np.nan

    is_data_error = target.isna() | (target <= 0.0) | (target > max_delivery_minutes)
    is_impossible = (~is_data_error) & (target < lower_bound)
    is_operational_extreme = (
        (~is_data_error) & (~is_impossible) & (target > (q3 + 3.0 * iqr))
    )

    bucket = np.full(len(out), "normal", dtype=object)
    bucket[is_operational_extreme.to_numpy()] = "operational_extreme"
    bucket[is_impossible.to_numpy()] = "impossible"
    bucket[is_data_error.to_numpy()] = "data_error"

    out["physical_lower_bound"] = lower_bound
    out["iqr_outlier"] = target > (q3 + 1.5 * iqr)
    out["extreme_iqr_outlier"] = target > (q3 + 3.0 * iqr)
    out["mad_z_score"] = (
        (target - median) / mad_scale if not np.isnan(mad_scale) else np.nan
    )
    out["mad_outlier"] = (
        np.abs(out["mad_z_score"]) > 3.5 if not np.isnan(mad_scale) else False
    )
    out["extreme_bucket"] = bucket
    return out


def summarize_extremes(classified_df: pd.DataFrame) -> Dict[str, object]:
    """Return summary statistics and bucket counts from classified extreme-value rows."""
    target = classified_df[TARGET_COL].astype(float)
    q1, median, q3 = np.nanpercentile(target, [25.0, 50.0, 75.0])
    iqr = float(q3 - q1)
    mad = float(np.nanmedian(np.abs(target - median)))
    bucket_counts = classified_df["extreme_bucket"].value_counts().to_dict()
    return {
        "n_rows": int(len(classified_df)),
        "q1": float(q1),
        "median": float(median),
        "q3": float(q3),
        "iqr": float(iqr),
        "mad": float(mad),
        "iqr_1_5_upper": float(q3 + 1.5 * iqr),
        "iqr_3_0_upper": float(q3 + 3.0 * iqr),
        "n_iqr_1_5_outliers": int(classified_df["iqr_outlier"].sum()),
        "n_iqr_3_0_outliers": int(classified_df["extreme_iqr_outlier"].sum()),
        "n_mad_outliers": int(classified_df["mad_outlier"].sum()),
        "bucket_counts": {str(k): int(v) for k, v in bucket_counts.items()},
    }


def clean_training_data(
    df: pd.DataFrame,
    drop_impossible: bool = True,
    max_speed_kmh: float = MAX_URBAN_SPEED_KMH,
    max_delivery_minutes: float = MAX_DELIVERY_MINUTES,
) -> pd.DataFrame:
    """Remove data errors and optionally physically impossible rows while keeping extremes."""
    classified = classify_delivery_extremes(
        df,
        max_speed_kmh=max_speed_kmh,
        max_delivery_minutes=max_delivery_minutes,
    )
    drop_buckets = {"data_error"}
    if drop_impossible:
        drop_buckets.add("impossible")
    cleaned = df.loc[~classified["extreme_bucket"].isin(drop_buckets)].copy()
    return cleaned.reset_index(drop=True)


def temporal_split(
    df: pd.DataFrame,
    train_months: Tuple[int, ...] = TRAIN_MONTHS,
    val_months: Tuple[int, ...] = VAL_MONTHS,
    holdout_months: Tuple[int, ...] = HOLDOUT_MONTHS,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split dataset chronologically into March-June train, July val, August holdout."""
    dt = pd.to_datetime(df[TIMESTAMP_COL])
    months = dt.dt.month
    train_df = df.loc[months.isin(train_months)].copy().reset_index(drop=True)
    val_df = df.loc[months.isin(val_months)].copy().reset_index(drop=True)
    holdout_df = df.loc[months.isin(holdout_months)].copy().reset_index(drop=True)

    if len(train_df) == 0 or len(val_df) == 0 or len(holdout_df) == 0:
        raise ValueError("One or more temporal splits are empty.")
    if pd.to_datetime(train_df[TIMESTAMP_COL]).max() >= pd.to_datetime(val_df[TIMESTAMP_COL]).min():
        raise AssertionError("Temporal leakage detected between train and validation splits.")
    if pd.to_datetime(val_df[TIMESTAMP_COL]).max() >= pd.to_datetime(holdout_df[TIMESTAMP_COL]).min():
        raise AssertionError("Temporal leakage detected between validation and holdout splits.")
    return train_df, val_df, holdout_df


def build_data_dictionary(df: pd.DataFrame) -> pd.DataFrame:
    """Generate a structured data dictionary with missingness and imputation notes."""
    imputation_notes = {
        "order_id": "None required (unique identifier, excluded from model features).",
        "order_placed_at": "None required (converted to cyclical hour/dow/month encodings).",
        "restaurant_id": "None required (identifier; not used directly to prevent ID overfitting).",
        "cuisine": "Most frequent category inside training ColumnTransformer (0% missing observed).",
        "restaurant_avg_prep_minutes": "IterativeImputer inside pipeline if missing (0% missing observed).",
        "city_zone": "Most frequent category inside training ColumnTransformer (0% missing observed).",
        "distance_km": "IterativeImputer inside pipeline if missing (0% missing observed).",
        "items_count": "IterativeImputer inside pipeline if missing (0% missing observed).",
        "order_subtotal": "IterativeImputer inside pipeline if missing (0% missing observed).",
        "courier_vehicle": "Most frequent category inside training ColumnTransformer (0% missing observed).",
        "courier_trips_completed": "Missingness indicator checked + IterativeImputer on train fold only (MCAR verified).",
        "weather": "Missingness indicator checked + explicit 'missing' or most-frequent imputation on train fold only.",
        "delivery_minutes": "Target variable; data errors dropped, impossible rows flagged/dropped in train.",
    }
    placement_status = {
        "order_id": "Known at placement",
        "order_placed_at": "Known at placement",
        "restaurant_id": "Known at placement",
        "cuisine": "Known at placement",
        "restaurant_avg_prep_minutes": "Historical rolling/static average known at placement (tested for staleness)",
        "city_zone": "Known at placement",
        "distance_km": "Known at placement (route distance)",
        "items_count": "Known at placement",
        "order_subtotal": "Known at placement",
        "courier_vehicle": "Assigned at placement per problem specification",
        "courier_trips_completed": "Assigned courier tenure at placement",
        "weather": "Observed weather condition at placement",
        "delivery_minutes": "Post-delivery outcome (target)",
    }
    rows = []
    for col in df.columns:
        s = df[col]
        n_miss = int(s.isna().sum())
        miss_pct = 100.0 * n_miss / len(df)
        if pd.api.types.is_numeric_dtype(s):
            summary = f"[{s.min():.2f}, {s.max():.2f}] (med={s.median():.2f})"
        elif pd.api.types.is_datetime64_any_dtype(s):
            summary = f"{s.min()} to {s.max()}"
        else:
            n_uniq = s.nunique(dropna=True)
            top_vals = ", ".join(map(str, s.dropna().value_counts().head(4).index))
            summary = f"{n_uniq} unique ({top_vals})"
        rows.append(
            {
                "column": col,
                "dtype": str(s.dtype),
                "missing_count": n_miss,
                "missing_pct": round(miss_pct, 2),
                "summary": summary,
                "known_at_placement": placement_status.get(col, "Check"),
                "imputation_strategy": imputation_notes.get(col, "Pipeline-fitted imputation"),
            }
        )
    return pd.DataFrame(rows)
