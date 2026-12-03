"""Turns the few fields shown in the app into the full row the model expects.

The model was trained on 25 booking columns. The app only asks for the ones that matter most;
everything else is derived from those answers or set to a typical value (training-data mode/median).
"""
from datetime import date, timedelta

import pandas as pd

from src.config import RAW_INPUT_COLUMNS

# Typical value for fields the form does not ask about.
HIDDEN_DEFAULTS = {
    "babies": 0,
    "is_repeated_guest": 0,
    "previous_bookings_not_canceled": 0,
    "booking_changes": 0,
    "days_in_waiting_list": 0,
    "meal": "BB",
    "reserved_room_type": "A",
}

# Most common distribution channel for each market segment in the training data.
CHANNEL_FOR_SEGMENT = {
    "Online TA": "TA/TO", "Offline TA/TO": "TA/TO", "Groups": "TA/TO",
    "Direct": "Direct", "Complementary": "Direct",
    "Corporate": "Corporate", "Aviation": "Corporate",
    "Undefined": "Undefined",
}

RISK_LOW, RISK_HIGH = 0.30, 0.50


def split_nights(arrival: date, nights: int) -> tuple[int, int]:
    """Return (weekend_nights, week_nights). A weekend night is a Saturday or Sunday night."""
    weekend = sum((arrival + timedelta(days=i)).weekday() >= 5 for i in range(nights))
    return weekend, nights - weekend


def build_row(*, hotel, arrival: date, nights: int, lead_time, adults, children, country,
              market_segment, deposit_type, customer_type, adr, special_requests,
              parking_spaces, previous_cancellations) -> pd.DataFrame:
    weekend, week = split_nights(arrival, nights)
    row = {
        "hotel": hotel,
        "arrival_date_month": arrival.strftime("%B"),
        "arrival_date_week_number": arrival.isocalendar()[1],
        "arrival_date_day_of_month": arrival.day,
        "lead_time": lead_time,
        "stays_in_weekend_nights": weekend,
        "stays_in_week_nights": week,
        "adults": adults,
        "children": children,
        "country": country,
        "market_segment": market_segment,
        "distribution_channel": CHANNEL_FOR_SEGMENT.get(market_segment, "TA/TO"),
        "deposit_type": deposit_type,
        "customer_type": customer_type,
        "adr": adr,
        "total_of_special_requests": special_requests,
        "required_car_parking_spaces": parking_spaces,
        "previous_cancellations": previous_cancellations,
        **HIDDEN_DEFAULTS,
    }
    return pd.DataFrame([row])[RAW_INPUT_COLUMNS]


def risk_level(prob: float) -> str:
    if prob >= RISK_HIGH:
        return "high"
    if prob >= RISK_LOW:
        return "medium"
    return "low"