"""Unit tests for Phase 1 & 2 data cleaning, physical bounds, and temporal splitting."""

import numpy as np
import pandas as pd

from src.data import classify_delivery_extremes, clean_training_data, temporal_split


def test_classify_delivery_extremes_buckets():
    """Verify classification into normal, operational_extreme, impossible, and data_error."""
    rows = []
    # 20 normal rows around 25-35 min so Q1~25, Q3~35, IQR~10, Q3+3*IQR~65
    for i in range(20):
        rows.append(
            {
                "order_id": i + 1,
                "restaurant_avg_prep_minutes": 10.0,
                "distance_km": 2.0,
                "delivery_minutes": 25.0 + (i % 10),
            }
        )
    # Impossible: prep=15 + 4km/40kmh*60 = 21 min bound, delivery=12 min
    rows.append(
        {"order_id": 100, "restaurant_avg_prep_minutes": 15.0, "distance_km": 4.0, "delivery_minutes": 12.0}
    )
    # Operational extreme: > Q3 + 3*IQR and physically valid
    rows.append(
        {"order_id": 101, "restaurant_avg_prep_minutes": 15.0, "distance_km": 4.0, "delivery_minutes": 110.0}
    )
    # Data errors: <= 0 and > 360 min
    rows.append(
        {"order_id": 102, "restaurant_avg_prep_minutes": 10.0, "distance_km": 2.0, "delivery_minutes": -5.0}
    )
    rows.append(
        {"order_id": 103, "restaurant_avg_prep_minutes": 10.0, "distance_km": 2.0, "delivery_minutes": 400.0}
    )
    df = pd.DataFrame(rows)
    classified = classify_delivery_extremes(df, max_speed_kmh=40.0)
    buckets = dict(zip(classified["order_id"], classified["extreme_bucket"]))
    assert buckets[1] == "normal"
    assert buckets[100] == "impossible"
    assert buckets[101] == "operational_extreme"
    assert buckets[102] == "data_error"
    assert buckets[103] == "data_error"

    cleaned = clean_training_data(df, drop_impossible=True)
    assert 100 not in set(cleaned["order_id"])
    assert 102 not in set(cleaned["order_id"])
    assert 103 not in set(cleaned["order_id"])
    assert 101 in set(cleaned["order_id"])  # operational extreme is kept


def test_temporal_split_no_leakage():
    """Temporal split must strictly preserve chronological ordering across train/val/holdout."""
    df = pd.DataFrame(
        {
            "order_id": [1, 2, 3, 4, 5, 6],
            "order_placed_at": pd.to_datetime(
                [
                    "2025-03-10 12:00:00",
                    "2025-06-30 23:59:00",
                    "2025-07-01 00:01:00",
                    "2025-07-31 23:50:00",
                    "2025-08-01 09:00:00",
                    "2025-08-25 18:00:00",
                ]
            ),
            "delivery_minutes": [30, 31, 32, 33, 34, 35],
        }
    )
    tr, val, ho = temporal_split(df)
    assert len(tr) == 2 and len(val) == 2 and len(ho) == 2
    assert tr["order_placed_at"].max() < val["order_placed_at"].min()
    assert val["order_placed_at"].max() < ho["order_placed_at"].min()
