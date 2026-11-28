import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import TARGET
from src.features import add_features, build_preprocessor
from src.quality_gate import check
from src.selection import select_champion
from tests.helpers import make_df

WEIGHTS = {"size": 0.4, "train_time": 0.3, "latency": 0.3}


def fitted_pipeline():
    df = make_df()
    pipe = Pipeline([("preprocess", build_preprocessor()), ("model", LogisticRegression(max_iter=500))])
    return pipe.fit(df.drop(columns=[TARGET]), df[TARGET]), df.drop(columns=[TARGET])


def test_add_features():
    out = add_features(make_df(10))
    assert {"total_nights", "total_guests"} <= set(out.columns)
    assert (out["total_guests"] >= out["adults"]).all()


def test_predict_proba_valid():
    pipe, X = fitted_pipeline()
    proba = pipe.predict_proba(X)
    assert proba.shape == (len(X), 2)
    assert np.allclose(proba.sum(axis=1), 1)


def test_prediction_is_deterministic():
    pipe, X = fitted_pipeline()
    assert np.array_equal(pipe.predict_proba(X.head(20)), pipe.predict_proba(X.head(20)))


def test_unseen_category_does_not_crash():
    pipe, X = fitted_pipeline()
    new = X.head(3).copy()
    new["country"] = "ZZZ"
    assert pipe.predict_proba(new).shape == (3, 2)


def candidates():
    return pd.DataFrame([
        # model, cv, train, gap, size, time, latency
        ("overfit", 0.90, 1.00, 0.10, 1.0, 1.0, 1.0),
        ("big", 0.88, 0.90, 0.02, 50.0, 30.0, 40.0),
        ("small", 0.875, 0.89, 0.015, 0.2, 2.0, 3.0),
        ("weak", 0.70, 0.71, 0.01, 0.01, 0.1, 0.1),
    ], columns=["model", "cv_score", "train_score", "gap", "size_mb", "train_time_s", "latency_ms"])


def test_selection_filters_overfit_and_prefers_cheap_finalist():
    r = select_champion(candidates(), max_gap=0.08, tolerance=0.01, weights=WEIGHTS)
    assert "overfit" in r["rejected_for_overfitting"]
    assert r["champion"] == "small"          # within tolerance of "big" but far cheaper
    assert "weak" not in [f["model"] for f in r["finalists"]]


def test_selection_fallback_when_everything_overfits():
    r = select_champion(candidates(), max_gap=0.001, tolerance=0.01, weights=WEIGHTS)
    assert r["champion"] == "weak" and r["note"]


def test_quality_gate():
    ok = {"test_roc_auc": 0.89, "overfit_gap": 0.05}
    assert check(ok, 0.8, 0.08) == []
    assert len(check({"test_roc_auc": 0.7, "overfit_gap": 0.2}, 0.8, 0.08)) == 2
