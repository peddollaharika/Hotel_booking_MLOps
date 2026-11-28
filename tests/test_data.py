import pytest

from src.config import RAW_INPUT_COLUMNS, TARGET
from src.data_ingestion import LEAKY_COLUMNS, validate
from src.data_preprocessing import clean, split
from src.feature_engineering import split_xy
from tests.helpers import make_df


def with_leaky(n=50):
    df = make_df(n)
    for c in LEAKY_COLUMNS:
        df[c] = "x"
    return df


def test_validate_accepts_good_data():
    assert len(validate(with_leaky())) == 50


def test_validate_rejects_missing_column():
    with pytest.raises(ValueError):
        validate(with_leaky().drop(columns=["lead_time"]))


def test_validate_rejects_bad_target():
    df = with_leaky()
    df.loc[0, TARGET] = 7
    with pytest.raises(ValueError):
        validate(df)


def test_clean_removes_leakage_and_bad_rows():
    df = with_leaky()
    df.loc[0, ["adults", "children", "babies"]] = 0     # zero guests
    df.loc[1, "adr"] = -5                               # negative price
    cleaned = clean(df)
    for c in LEAKY_COLUMNS:
        assert c not in cleaned.columns
    assert list(cleaned.columns) == RAW_INPUT_COLUMNS + [TARGET]
    assert (cleaned["adults"] + cleaned["children"] + cleaned["babies"] > 0).all()
    assert (cleaned["adr"] >= 0).all()
    assert cleaned["children"].notna().all()


def test_split_is_stratified_and_disjoint():
    df = clean(with_leaky(400))
    train, test = split(df, 0.2, 42)
    assert len(train) + len(test) == len(df)
    assert abs(train[TARGET].mean() - test[TARGET].mean()) < 0.05


def test_split_xy_separates_target():
    X, y = split_xy(clean(with_leaky(50)))
    assert TARGET not in X.columns
    assert list(y.columns) == [TARGET]
