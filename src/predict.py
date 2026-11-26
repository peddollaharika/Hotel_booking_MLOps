"""Load the trained pipeline once and score raw booking rows."""
from functools import lru_cache

import joblib
import pandas as pd

from src.config import RAW_INPUT_COLUMNS, ROOT, load_params


@lru_cache(maxsize=1)
def load_model():
    return joblib.load(ROOT / load_params()["train"]["model_path"])


def predict(df: pd.DataFrame) -> pd.DataFrame:
    model = load_model()
    X = df[RAW_INPUT_COLUMNS]
    proba = model.predict_proba(X)[:, 1]
    return pd.DataFrame({"cancel_probability": proba, "prediction": (proba >= 0.5).astype(int)},
                        index=df.index)
