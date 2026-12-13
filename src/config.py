"""Project-wide configuration, paths, schemas, physical constants, and business unit economics."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "delivery-time-prediction"
TRAIN_PATH = DATA_DIR / "deliveries_train.csv"
TEST_PATH = DATA_DIR / "deliveries_test.csv"

REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
ARTIFACTS_DIR = REPORTS_DIR / "artifacts"
PREDICTIONS_PATH = ROOT_DIR / "predictions.csv"
DETAILED_TEST_PREDICTIONS_PATH = REPORTS_DIR / "test_predictions_detailed.csv"

ID_COL = "order_id"
TIMESTAMP_COL = "order_placed_at"
RESTAURANT_ID_COL = "restaurant_id"
TARGET_COL = "delivery_minutes"

NUMERIC_RAW_COLS = [
    "restaurant_avg_prep_minutes",
    "distance_km",
    "items_count",
    "order_subtotal",
    "courier_trips_completed",
]

CATEGORICAL_RAW_COLS = [
    "cuisine",
    "city_zone",
    "courier_vehicle",
    "weather",
]

CITY_ZONES = (
    "downtown",
    "midtown",
    "uptown",
    "suburbs_north",
    "suburbs_south",
)

COURIER_VEHICLES = ("bike", "scooter", "car")

ADVERSE_WEATHER_VALUES = ("rain", "heavy_rain", "snow", "storm")

# Empirical step-change rush-hour boundaries [start, end)
LUNCH_PEAK_START_HOUR = 11
LUNCH_PEAK_END_HOUR = 14
DINNER_PEAK_START_HOUR = 18
DINNER_PEAK_END_HOUR = 21

# Physical bounds (Phase 1.1)
MAX_URBAN_SPEED_KMH = 40.0
MAX_DELIVERY_MINUTES = 360.0  # 6 hours

# Fallback vehicle effective speeds (km/h) if a vehicle category is absent in a small fold
FALLBACK_VEHICLE_SPEEDS_KMH = {
    "bike": 10.5,
    "scooter": 13.0,
    "car": 17.5,
}

# Temporal split month boundaries on 2025-03 .. 2025-08
TRAIN_MONTHS = (3, 4, 5, 6)
VAL_MONTHS = (7,)
HOLDOUT_MONTHS = (8,)

RANDOM_STATE = 42
BOOTSTRAP_N = 1000
PERMUTATION_REPEATS = 30
IMPORTANCE_BOOTSTRAP_N = 100
QUANTILES = (0.1, 0.5, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9)

# Default DoorDash-style asymmetric ETA unit economics (USD per order)
# - cost_per_pad_min: checkout conversion drop (~0.38%/min) * ~$6.50 contribution margin
# - cost_per_late_min: customer dissatisfaction & mild repeat-rate erosion per minute late
# - severe_sla_minutes: threshold beyond quoted ETA triggering refunds/credits & support contact
# - severe_sla_penalty_usd: expected credit + support + churn LTV loss per severe SLA breach
DEFAULT_ECONOMICS_CONFIG = {
    "cost_per_pad_min": 0.025,
    "cost_per_late_min": 0.080,
    "severe_sla_minutes": 10.0,
    "severe_sla_penalty_usd": 4.50,
    "moderate_late_minutes": 5.0,
}
