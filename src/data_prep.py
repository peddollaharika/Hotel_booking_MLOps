"""DVC stage 1: raw CSV -> cleaned, stratified train/test CSVs."""
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import LEAKY_OR_UNUSED, RAW_INPUT_COLUMNS, ROOT, TARGET, load_params


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates()                       # ~32k exact duplicate rows in this dataset
    df = df.drop(columns=[c for c in LEAKY_OR_UNUSED if c in df.columns])
    df["children"] = df["children"].fillna(0)
    df = df[(df["adults"] + df["children"] + df["babies"]) > 0]   # bookings with 0 guests
    df = df[(df["adr"] >= 0) & (df["adr"] < 1000)]  # negative price + one 5400 outlier
    return df[RAW_INPUT_COLUMNS + [TARGET]].reset_index(drop=True)


def main():
    p = load_params()["data"]
    df = clean(pd.read_csv(ROOT / p["raw_path"]))
    train, test = train_test_split(
        df, test_size=p["test_size"], random_state=p["random_state"], stratify=df[TARGET]
    )
    for frame, key in [(train, "train_path"), (test, "test_path")]:
        out = ROOT / p[key]
        out.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(out, index=False)
    print(f"Cleaned rows: {len(df)} | train: {len(train)} | test: {len(test)} "
          f"| cancel rate: {df[TARGET].mean():.3f}")


if __name__ == "__main__":
    main()
