"""Champion selection (pure pandas, easy to unit-test).

1. Hard filter   : overfit gap (train score - CV score) must be < max_gap
2. Tolerance     : models within `tolerance` of the best CV score become finalists
3. Normalised cost = w_size*size + w_time*train_time + w_latency*latency   (lower wins)
"""
import pandas as pd


def _norm(s: pd.Series) -> pd.Series:
    span = s.max() - s.min()
    return (s - s.min()) / span if span > 0 else s * 0.0


def select_champion(df: pd.DataFrame, max_gap: float, tolerance: float, weights: dict):
    """df columns: model, cv_score, train_score, gap, size_mb, train_time_s, latency_ms"""
    note = ""
    eligible = df[df["gap"] < max_gap]
    if eligible.empty:
        eligible = df.nsmallest(1, "gap")
        note = "No model passed the overfitting filter; picked the smallest gap."

    best = eligible["cv_score"].max()
    finalists = eligible[eligible["cv_score"] >= best - tolerance].copy()
    finalists["cost"] = (weights["size"] * _norm(finalists["size_mb"])
                         + weights["train_time"] * _norm(finalists["train_time_s"])
                         + weights["latency"] * _norm(finalists["latency_ms"]))
    ranked = finalists.sort_values(["cost", "cv_score"], ascending=[True, False])
    champion = ranked.iloc[0]["model"]
    return {
        "champion": champion,
        "eligible": eligible["model"].tolist(),
        "rejected_for_overfitting": df.loc[~df["model"].isin(eligible["model"]), "model"].tolist(),
        "finalists": ranked[["model", "cv_score", "cost"]].round(4).to_dict("records"),
        "note": note,
    }
