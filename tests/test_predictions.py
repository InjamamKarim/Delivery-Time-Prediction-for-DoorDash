"""Unit tests for Phase 9 final submission predictions.csv schema and alignment."""

import pandas as pd

from src.config import ID_COL, PREDICTIONS_PATH, TEST_PATH


def test_predictions_schema():
    """predictions.csv must have exactly order_id and predicted_minutes."""
    assert PREDICTIONS_PATH.exists(), f"Missing {PREDICTIONS_PATH}; run src/train.py first."
    df = pd.read_csv(PREDICTIONS_PATH)
    test_df = pd.read_csv(TEST_PATH)

    assert set(df.columns) == {"order_id", "predicted_minutes"}
    assert len(df) == len(test_df)
    assert df["predicted_minutes"].notna().all()
    assert (df["predicted_minutes"] > 0).all()
    assert set(df[ID_COL]) == set(test_df[ID_COL])
