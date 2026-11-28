"""Synthetic booking data so tests run anywhere (CI has no dataset when tests start)."""
import numpy as np
import pandas as pd

from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET

CHOICES = {
    "hotel": ["City Hotel", "Resort Hotel"], "arrival_date_month": ["July", "May"],
    "meal": ["BB", "HB"], "country": ["PRT", "GBR", "FRA"],
    "market_segment": ["Online TA", "Direct"], "distribution_channel": ["TA/TO", "Direct"],
    "reserved_room_type": ["A", "D"], "deposit_type": ["No Deposit", "Non Refund"],
    "customer_type": ["Transient", "Contract"],
}


def make_df(n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.integers(0, 5, n) for c in NUMERIC_FEATURES})
    df["lead_time"] = rng.integers(0, 400, n)
    df["adr"] = rng.uniform(30, 300, n)
    df["adults"] = rng.integers(1, 4, n)
    df["children"] = rng.choice([0.0, 1.0, np.nan], n)
    for c in CATEGORICAL_FEATURES:
        df[c] = rng.choice(CHOICES[c], n)
    df[TARGET] = (df["lead_time"] + rng.normal(0, 80, n) > 200).astype(int)
    return df
