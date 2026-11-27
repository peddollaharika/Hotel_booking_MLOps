from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_params(path: str | Path = ROOT / "params.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


TARGET = "is_canceled"

# Columns that must NEVER be used as inputs (they are only known AFTER the outcome):
#   reservation_status / reservation_status_date -> literally tell us if it was cancelled
#   assigned_room_type -> assigned at check-in
# Dropped for other reasons: company (94% missing), agent (ID, high cardinality),
#   arrival_date_year (can't generalise to future years)
LEAKY_OR_UNUSED = [
    "reservation_status", "reservation_status_date", "assigned_room_type",
    "company", "agent", "arrival_date_year",
]

NUMERIC_FEATURES = [
    "lead_time", "arrival_date_week_number", "arrival_date_day_of_month",
    "stays_in_weekend_nights", "stays_in_week_nights", "adults", "children", "babies",
    "is_repeated_guest", "previous_cancellations", "previous_bookings_not_canceled",
    "booking_changes", "days_in_waiting_list", "adr",
    "required_car_parking_spaces", "total_of_special_requests",
]
CATEGORICAL_FEATURES = [
    "hotel", "arrival_date_month", "meal", "country", "market_segment",
    "distribution_channel", "reserved_room_type", "deposit_type", "customer_type",
]
# Created inside the pipeline by src.features.add_features
ENGINEERED_NUMERIC = ["total_nights", "total_guests"]

RAW_INPUT_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
