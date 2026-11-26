"""Data drift detection: compare current data against the training (reference) data.

  numeric     -> Kolmogorov-Smirnov test + PSI
  categorical -> Chi-square test + PSI
A feature is 'drifted' if p-value < alpha  OR  PSI > psi_threshold.
Dataset drift = share of drifted features > max_drifted_share.

CLI:
  python -m src.drift --current data/processed/test.csv          # should be NO drift
  python -m src.drift --simulate                                 # shifted data -> drift
Exit code 1 when drift is detected (use it in CI / a scheduled job to trigger retraining).
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd
from scipy import stats

from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, ROOT, load_params


def psi(ref: pd.Series, cur: pd.Series, bins: int = 10) -> float:
    """Population Stability Index. <0.1 stable, 0.1-0.2 moderate, >0.2 significant."""
    eps = 1e-4
    if pd.api.types.is_numeric_dtype(ref):
        edges = np.unique(np.quantile(ref.dropna(), np.linspace(0, 1, bins + 1)))
        if len(edges) < 3:
            return 0.0
        edges[0], edges[-1] = -np.inf, np.inf
        r = np.histogram(ref.dropna(), edges)[0] / ref.notna().sum()
        c = np.histogram(cur.dropna(), edges)[0] / max(cur.notna().sum(), 1)
    else:
        cats = sorted(set(ref.dropna()) | set(cur.dropna()))
        r = ref.value_counts(normalize=True).reindex(cats, fill_value=0).values
        c = cur.value_counts(normalize=True).reindex(cats, fill_value=0).values
    r, c = np.clip(r, eps, None), np.clip(c, eps, None)
    return float(np.sum((c - r) * np.log(c / r)))


def detect_drift(reference: pd.DataFrame, current: pd.DataFrame, alpha=0.05,
                 psi_threshold=0.2, max_drifted_share=0.3) -> dict:
    features = {}
    for col in NUMERIC_FEATURES + CATEGORICAL_FEATURES:
        if col not in current.columns:
            continue
        if col in NUMERIC_FEATURES:
            test, p = "ks", stats.ks_2samp(reference[col].dropna(), current[col].dropna()).pvalue
        else:
            cats = sorted(set(reference[col].dropna()) | set(current[col].dropna()))
            table = np.array([
                reference[col].value_counts().reindex(cats, fill_value=0).values,
                current[col].value_counts().reindex(cats, fill_value=0).values])
            table = table[:, table.sum(axis=0) > 0]
            test, p = "chi2", stats.chi2_contingency(table)[1] if table.shape[1] > 1 else 1.0
        score = psi(reference[col], current[col])
        features[col] = {"test": test, "p_value": float(p), "psi": score,
                         "drifted": bool(p < alpha or score > psi_threshold)}
    n_drift = sum(f["drifted"] for f in features.values())
    share = n_drift / max(len(features), 1)
    return {"n_features": len(features), "n_drifted": n_drift, "drifted_share": share,
            "dataset_drift": bool(share > max_drifted_share),
            "n_reference_rows": len(reference), "n_current_rows": len(current),
            "features": features}


def simulate_drift(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Fake 'new world': longer lead times, pricier rooms, more online bookings, new season."""
    rng = np.random.default_rng(seed)
    d = df.copy()
    d["lead_time"] = (d["lead_time"] * 1.8 + rng.integers(0, 40, len(d))).astype(int)
    d["adr"] = d["adr"] * 1.4
    d["market_segment"] = rng.choice(["Online TA", "Groups", "Direct"], len(d), p=[0.75, 0.15, 0.10])
    d["arrival_date_month"] = rng.choice(["July", "August"], len(d))
    d["deposit_type"] = rng.choice(["No Deposit", "Non Refund"], len(d), p=[0.6, 0.4])
    d["total_of_special_requests"] = 0
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--current", help="CSV with the new data (same columns as train.csv)")
    ap.add_argument("--simulate", action="store_true", help="use artificially drifted test data")
    a = ap.parse_args()

    p = load_params()
    ref = pd.read_csv(ROOT / p["data"]["train_path"])
    if a.simulate:
        cur = simulate_drift(pd.read_csv(ROOT / p["data"]["test_path"]))
    elif a.current:
        cur = pd.read_csv(a.current)
    else:
        sys.exit("Provide --current <csv> or --simulate")

    dp = p["drift"]
    report = detect_drift(ref, cur, dp["alpha"], dp["psi_threshold"], dp["max_drifted_share"])
    out = ROOT / dp["report_path"]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))

    print(f"Drifted features: {report['n_drifted']}/{report['n_features']} "
          f"({report['drifted_share']:.0%}) -> DATASET DRIFT: {report['dataset_drift']}")
    for k, v in sorted(report["features"].items(), key=lambda kv: -kv[1]["psi"])[:8]:
        print(f"  {k:32s} psi={v['psi']:.3f} p={v['p_value']:.4f} {'DRIFT' if v['drifted'] else ''}")
    sys.exit(1 if report["dataset_drift"] else 0)


if __name__ == "__main__":
    main()
