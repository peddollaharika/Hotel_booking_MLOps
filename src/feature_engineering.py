"""DVC stage 3: separate features from target.

Scaling / encoding / feature creation are NOT done here: they live inside the sklearn Pipeline
(src/features.py) so they are fitted on training folds only (no leakage) and ship with the model.
The test files written here are quarantined: only src/model_evaluation.py reads them.
"""
import pandas as pd

from src.config import RAW_INPUT_COLUMNS, ROOT, TARGET, load_params


def split_xy(df: pd.DataFrame):
    return df[RAW_INPUT_COLUMNS], df[[TARGET]]


def main():
    p = load_params()["data"]
    for part in ("train", "test"):
        df = pd.read_csv(ROOT / p[f"{part}_path"])
        X, y = split_xy(df)
        X.to_csv(ROOT / p[f"X_{part}_path"], index=False)
        y.to_csv(ROOT / p[f"y_{part}_path"], index=False)
        print(f"{part}: X {X.shape}, y {y.shape}")


if __name__ == "__main__":
    main()
