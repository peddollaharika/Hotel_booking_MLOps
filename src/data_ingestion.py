"""DVC stage 1: read the raw CSV, validate the schema, save it to data/ingested."""
import pandas as pd

from src.config import RAW_INPUT_COLUMNS, ROOT, TARGET, load_params

LEAKY_COLUMNS = ["reservation_status", "reservation_status_date", "assigned_room_type"]


def validate(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in RAW_INPUT_COLUMNS + [TARGET] + LEAKY_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Raw data is missing required columns: {missing}")
    if df.empty:
        raise ValueError("Raw data is empty")
    if not set(df[TARGET].dropna().unique()) <= {0, 1}:
        raise ValueError(f"{TARGET} must contain only 0/1")
    return df


def main():
    p = load_params()["data"]
    df = validate(pd.read_csv(ROOT / p["raw_path"]))
    out = ROOT / p["ingested_path"]
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Ingested {len(df)} rows x {df.shape[1]} columns -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
