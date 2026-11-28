"""Production monitoring: inference logging + data-drift detection.

  numeric     -> Kolmogorov-Smirnov test + PSI
  categorical -> chi-square test + PSI  (rare categories are grouped into 'OTHER' first)
A feature is 'drifted' if p-value < alpha OR PSI > psi_threshold.
Dataset drift = share of drifted features > max_drifted_share.

CLI (run from the project root):
  python -m src.monitor_drift --generate-sample-data   # normal traffic  -> should be NO drift
  python -m src.monitor_drift --simulate-drift         # shifted traffic -> drift + alert
  python -m src.monitor_drift                          # analyse the real logs written by the app
Writes reports/drift_report.json / .html and (when drift is found) reports/drift_alert.md.
Exit code 1 when dataset drift is detected.
"""
import argparse
import html
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, RAW_INPUT_COLUMNS, ROOT, load_params

LOG_COLUMNS = ["timestamp", *RAW_INPUT_COLUMNS, "prediction", "cancel_probability"]


# ------------------------------------------------------------------ inference logging
def log_path() -> Path:
    return ROOT / load_params()["monitoring"]["log_path"]


def log_predictions(inputs: pd.DataFrame, preds: pd.DataFrame | None = None, path=None) -> int:
    """Append served requests to the log (canonical schema = LOG_COLUMNS)."""
    path = Path(path) if path else log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = inputs[RAW_INPUT_COLUMNS].copy().reset_index(drop=True)
    rows.insert(0, "timestamp", datetime.now(timezone.utc).isoformat(timespec="seconds"))
    rows["prediction"] = preds["prediction"].to_numpy() if preds is not None else np.nan
    rows["cancel_probability"] = preds["cancel_probability"].to_numpy() if preds is not None else np.nan
    rows[LOG_COLUMNS].to_csv(path, mode="a", header=not path.exists(), index=False)
    return len(rows)


def load_logs(path=None) -> pd.DataFrame:
    path = Path(path) if path else log_path()
    return pd.read_csv(path) if path.exists() else pd.DataFrame(columns=LOG_COLUMNS)


# ------------------------------------------------------------------ drift statistics
def _group_rare(ref: pd.Series, cur: pd.Series, min_share: float = 0.01):
    keep = set(ref.value_counts(normalize=True).loc[lambda s: s >= min_share].index)
    return ref.where(ref.isin(keep), "OTHER"), cur.where(cur.isin(keep), "OTHER")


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
        r = ref.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
        c = cur.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    r, c = np.clip(r, eps, None), np.clip(c, eps, None)
    return float(np.sum((c - r) * np.log(c / r)))


def detect_drift(reference: pd.DataFrame, current: pd.DataFrame, alpha=0.05,
                 psi_threshold=0.2, max_drifted_share=0.2) -> dict:
    features = {}
    for col in NUMERIC_FEATURES + CATEGORICAL_FEATURES:
        if col not in current.columns:
            continue
        ref, cur = reference[col], current[col]
        if col in NUMERIC_FEATURES:
            test, p = "ks", stats.ks_2samp(ref.dropna(), cur.dropna()).pvalue
        else:
            ref, cur = _group_rare(ref, cur)
            cats = sorted(set(ref.dropna()) | set(cur.dropna()))
            table = np.array([ref.value_counts().reindex(cats, fill_value=0).to_numpy(),
                              cur.value_counts().reindex(cats, fill_value=0).to_numpy()])
            table = table[:, table.sum(axis=0) > 0]
            test = "chi2"
            p = stats.chi2_contingency(table)[1] if table.shape[1] > 1 else 1.0
        score = psi(ref, cur)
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


# ------------------------------------------------------------------ reports
def render_html(report: dict) -> str:
    rows = []
    for name, f in sorted(report["features"].items(), key=lambda kv: -kv[1]["psi"]):
        colour = "#fde2e2" if f["drifted"] else "#e6f4ea"
        rows.append(f"<tr style='background:{colour}'><td>{html.escape(name)}</td><td>{f['test']}</td>"
                    f"<td>{f['p_value']:.4g}</td><td>{f['psi']:.3f}</td>"
                    f"<td>{'DRIFT' if f['drifted'] else 'ok'}</td></tr>")
    verdict = "DATASET DRIFT DETECTED" if report["dataset_drift"] else "Distribution healthy"
    return (
        "<html><head><meta charset='utf-8'><title>Drift report</title></head>"
        "<body style='font-family:sans-serif;margin:2em'>"
        f"<h1>Data drift report</h1><h2>{verdict}</h2>"
        f"<p>{report['n_drifted']}/{report['n_features']} features drifted "
        f"({report['drifted_share']:.0%}). Reference rows: {report['n_reference_rows']}, "
        f"current rows: {report['n_current_rows']}.</p>"
        "<table border='1' cellpadding='6' style='border-collapse:collapse'>"
        "<tr><th>Feature</th><th>Test</th><th>p-value</th><th>PSI</th><th>Status</th></tr>"
        + "".join(rows) + "</table></body></html>")


def render_alert(report: dict) -> str:
    drifted = sorted(((k, v) for k, v in report["features"].items() if v["drifted"]),
                     key=lambda kv: -kv[1]["psi"])
    lines = [f"# Data drift alert ({datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC)", "",
             f"**{report['n_drifted']} of {report['n_features']} features drifted "
             f"({report['drifted_share']:.0%}).** Retraining is recommended.", "",
             "| Feature | Test | p-value | PSI |", "|---|---|---|---|"]
    lines += [f"| {k} | {v['test']} | {v['p_value']:.4g} | {v['psi']:.3f} |" for k, v in drifted]
    return "\n".join(lines) + "\n"


def write_reports(report: dict) -> None:
    m = load_params()["monitoring"]
    for key in ("report_json", "report_html", "alert_md"):
        (ROOT / m[key]).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / m["report_json"]).write_text(json.dumps(report, indent=2))
    (ROOT / m["report_html"]).write_text(render_html(report))
    alert = ROOT / m["alert_md"]
    if report["dataset_drift"]:
        alert.write_text(render_alert(report))
    elif alert.exists():
        alert.unlink()      # no stale alert from an earlier run


def analyse(current: pd.DataFrame) -> dict:
    p = load_params()
    m = p["monitoring"]
    reference = pd.read_csv(ROOT / p["data"]["train_path"])
    report = detect_drift(reference, current, m["alpha"], m["psi_threshold"], m["max_drifted_share"])
    write_reports(report)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generate-sample-data", action="store_true",
                    help="write normal sample traffic (from the test set) to the inference log")
    ap.add_argument("--simulate-drift", action="store_true",
                    help="write artificially shifted traffic to the inference log")
    ap.add_argument("--n-rows", type=int, default=500)
    a = ap.parse_args()

    p = load_params()
    if a.generate_sample_data or a.simulate_drift:
        sample = pd.read_csv(ROOT / p["data"]["test_path"]).sample(a.n_rows, random_state=1)
        if a.simulate_drift:
            sample = simulate_drift(sample)
        log_path().unlink(missing_ok=True)
        log_predictions(sample)
        print(f"Wrote {a.n_rows} {'drifted' if a.simulate_drift else 'normal'} rows to "
              f"{log_path().relative_to(ROOT)}")

    logs = load_logs()
    if len(logs) < p["monitoring"]["min_rows"]:
        print(f"Only {len(logs)} logged requests (need {p['monitoring']['min_rows']}). "
              "Use the app, or run with --generate-sample-data.")
        return

    report = analyse(logs)
    print(f"Drifted features: {report['n_drifted']}/{report['n_features']} "
          f"({report['drifted_share']:.0%}) -> DATASET DRIFT: {report['dataset_drift']}")
    for k, v in sorted(report["features"].items(), key=lambda kv: -kv[1]["psi"])[:8]:
        print(f"  {k:32s} psi={v['psi']:.3f} p={v['p_value']:.4f} {'DRIFT' if v['drifted'] else ''}")
    sys.exit(1 if report["dataset_drift"] else 0)


if __name__ == "__main__":
    main()
