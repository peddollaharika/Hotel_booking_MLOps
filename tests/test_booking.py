from datetime import date

from src.booking import build_row, risk_level, split_nights
from src.config import RAW_INPUT_COLUMNS

FORM = dict(hotel="City Hotel", arrival=date(2026, 8, 14), nights=3, lead_time=60, adults=2,
            children=1, country="PRT", market_segment="Online TA", deposit_type="No Deposit",
            customer_type="Transient", adr=100.0, special_requests=1, parking_spaces=0,
            previous_cancellations=0)


def test_row_has_every_model_column_in_order():
    row = build_row(**FORM)
    assert list(row.columns) == RAW_INPUT_COLUMNS
    assert len(row) == 1 and not row.isna().any().any()


def test_dates_are_derived_from_arrival():
    row = build_row(**FORM).iloc[0]
    assert row["arrival_date_month"] == "August"
    assert row["arrival_date_day_of_month"] == 14
    assert row["arrival_date_week_number"] == date(2026, 8, 14).isocalendar()[1]


def test_split_nights_counts_saturday_and_sunday():
    # Fri 14 Aug 2026: nights are Fri, Sat, Sun -> 2 weekend + 1 week
    assert split_nights(date(2026, 8, 14), 3) == (2, 1)
    # Mon 10 Aug 2026, 4 nights Mon-Thu -> no weekend
    assert split_nights(date(2026, 8, 10), 4) == (0, 4)


def test_channel_follows_market_segment():
    assert build_row(**{**FORM, "market_segment": "Corporate"}).iloc[0]["distribution_channel"] == "Corporate"
    assert build_row(**FORM).iloc[0]["distribution_channel"] == "TA/TO"


def test_risk_levels():
    assert [risk_level(p) for p in (0.1, 0.3, 0.49, 0.5, 0.9)] == ["low", "medium", "medium", "high", "high"]