"""Fast tests that run in CI WITHOUT the real dataset (synthetic data)."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, RAW_INPUT_COLUMNS, TARGET
from src.data_prep import clean
from src.drift import detect_drift, simulate_drift
from src.features import add_features, build_preprocessor


def make_df(n=600, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.integers(0, 5, n) for c in NUMERIC_FEATURES})
    df["lead_time"] = rng.integers(0, 400, n)
    df["adr"] = rng.uniform(30, 300, n)
    df["adults"] = rng.integers(1, 4, n)
    df["children"] = rng.choice([0.0, 1.0, np.nan], n)
    choices = {"hotel": ["City Hotel", "Resort Hotel"], "arrival_date_month": ["July", "May"],
               "meal": ["BB", "HB"], "country": ["PRT", "GBR", "FRA"],
               "market_segment": ["Online TA", "Direct"], "distribution_channel": ["TA/TO", "Direct"],
               "reserved_room_type": ["A", "D"], "deposit_type": ["No Deposit", "Non Refund"],
               "customer_type": ["Transient", "Contract"]}
    for c in CATEGORICAL_FEATURES:
        df[c] = rng.choice(choices[c], n)
    df[TARGET] = (df["lead_time"] + rng.normal(0, 80, n) > 200).astype(int)
    return df


def test_add_features():
    out = add_features(make_df(10))
    assert {"total_nights", "total_guests"} <= set(out.columns)
    assert (out["total_guests"] >= out["adults"]).all()


def test_clean_removes_leakage_and_bad_rows():
    df = make_df(50)
    df["reservation_status"] = "Check-Out"
    df["assigned_room_type"] = "A"
    df.loc[0, ["adults", "children", "babies"]] = 0
    cleaned = clean(df)
    assert "reservation_status" not in cleaned.columns
    assert "assigned_room_type" not in cleaned.columns
    assert list(cleaned.columns) == RAW_INPUT_COLUMNS + [TARGET]
    assert (cleaned["adults"] + cleaned["children"] + cleaned["babies"] > 0).all()


def test_pipeline_fits_and_handles_unseen_category():
    df = make_df()
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    pipe = Pipeline([("preprocess", build_preprocessor()), ("model", LogisticRegression(max_iter=500))])
    pipe.fit(X, y)
    new = X.head(3).copy()
    new["country"] = "ZZZ"          # never seen in training
    proba = pipe.predict_proba(new)[:, 1]
    assert proba.shape == (3,) and ((proba >= 0) & (proba <= 1)).all()


def test_drift_detects_shift_but_not_same_distribution():
    ref, same = make_df(2000, seed=1), make_df(2000, seed=2)
    assert not detect_drift(ref, same)["dataset_drift"]
    drifted = detect_drift(ref, simulate_drift(same))
    assert drifted["features"]["lead_time"]["drifted"]
    assert drifted["features"]["adr"]["drifted"]
