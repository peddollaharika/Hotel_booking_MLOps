"""DVC stage 4: Optuna search over several models using TRAIN data only (the test set is never
read here), then multi-criteria champion selection.

MLflow layout
  experiment HOTEL_CANCELLATION
    parent run  = "<ModelName>"   best params, train/CV scores, overfit gap, size, timings, model
      child run = "trial_<n>"     params + CV score of each Optuna trial
"""
import json
import os
import tempfile
import time

import joblib
import mlflow
import mlflow.sklearn
import optuna
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import ROOT, load_params
from src.features import build_preprocessor
from src.selection import select_champion

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
optuna.logging.set_verbosity(optuna.logging.WARNING)
SEED = 42


# ---------- one function per model: Optuna trial -> (scaler, estimator) ----------
def space_logreg(t):
    est = LogisticRegression(C=t.suggest_float("C", 1e-3, 1e2, log=True),
                             max_iter=1000, random_state=SEED)
    return t.suggest_categorical("scaler", ["standard", "minmax"]), est


def space_dt(t):
    est = DecisionTreeClassifier(
        criterion=t.suggest_categorical("criterion", ["gini", "entropy"]),
        max_depth=t.suggest_int("max_depth", 3, 25),
        min_samples_split=t.suggest_int("min_samples_split", 2, 50),
        min_samples_leaf=t.suggest_int("min_samples_leaf", 1, 30),
        random_state=SEED)
    return t.suggest_categorical("scaler", ["standard", "minmax"]), est


def space_rf(t):
    est = RandomForestClassifier(
        n_estimators=t.suggest_int("n_estimators", 100, 300, step=50),
        max_depth=t.suggest_int("max_depth", 5, 25),
        min_samples_split=t.suggest_int("min_samples_split", 2, 30),
        min_samples_leaf=t.suggest_int("min_samples_leaf", 2, 20),   # >=2 keeps the file small
        max_features=t.suggest_categorical("max_features", ["sqrt", "log2"]),
        n_jobs=-1, random_state=SEED)
    return "standard", est   # trees don't need scaling


def space_hgb(t):
    est = HistGradientBoostingClassifier(
        learning_rate=t.suggest_float("learning_rate", 0.03, 0.3, log=True),
        max_iter=t.suggest_int("max_iter", 100, 400, step=50),
        max_depth=t.suggest_int("max_depth", 3, 12),
        min_samples_leaf=t.suggest_int("min_samples_leaf", 10, 80),
        l2_regularization=t.suggest_float("l2_regularization", 1e-4, 10, log=True),
        random_state=SEED)
    return "standard", est


SEARCH_SPACES = {
    "LogisticRegression": space_logreg,
    "DecisionTree": space_dt,
    "RandomForest": space_rf,
    "HistGradientBoosting": space_hgb,
}


class FixedTrial:
    """Replays the best Optuna params through the same search-space functions."""

    def __init__(self, params):
        self.params = params

    def suggest_float(self, name, *args, **kwargs):
        return self.params[name]

    suggest_int = suggest_categorical = suggest_float


def make_pipeline(scaler, est):
    return Pipeline([("preprocess", build_preprocessor(scaler)), ("model", est)])


def file_size_mb(pipe) -> float:
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "m.joblib")
        joblib.dump(pipe, path, compress=3)
        return os.path.getsize(path) / 1e6


def latency_ms_per_1k(pipe, X) -> float:
    sample = X.head(1000)
    best = float("inf")
    for _ in range(3):
        t0 = time.perf_counter()
        pipe.predict_proba(sample)
        best = min(best, time.perf_counter() - t0)
    return best * 1000


def to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)


def main():
    params = load_params()
    d, tp, sel, rep = params["data"], params["train"], params["selection"], params["reports"]
    X_train = pd.read_csv(ROOT / d["X_train_path"])
    y_train = pd.read_csv(ROOT / d["y_train_path"]).iloc[:, 0]

    # smaller sample => fast tuning; each winner is refit on ALL training data
    n = min(tp["tune_sample_size"], len(X_train))
    idx = X_train.sample(n=n, random_state=SEED).index
    X_tune, y_tune = X_train.loc[idx], y_train.loc[idx]
    cv = StratifiedKFold(n_splits=tp["cv_folds"], shuffle=True, random_state=SEED)

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}"))
    mlflow.set_experiment(tp["experiment_name"])

    rows, fitted = [], {}
    for name in tp["models"]:
        space = SEARCH_SPACES[name]
        print(f"\n--- Optimizing {name} ---")

        with mlflow.start_run(run_name=name):
            def objective(trial, space=space):
                with mlflow.start_run(run_name=f"trial_{trial.number}", nested=True):
                    scaler, est = space(trial)
                    mlflow.log_params(trial.params)
                    score = cross_val_score(make_pipeline(scaler, est), X_tune, y_tune,
                                            scoring=tp["cv_metric"], cv=cv, n_jobs=1).mean()
                    mlflow.log_metric(f"cv_{tp['cv_metric']}", score)
                    return score

            study = optuna.create_study(direction="maximize",
                                        sampler=optuna.samplers.TPESampler(seed=SEED))
            study.optimize(objective, n_trials=tp["n_trials"])
            best = study.best_trial

            scaler, est = space(FixedTrial(best.params))
            pipe = make_pipeline(scaler, est)
            t0 = time.perf_counter()
            pipe.fit(X_train, y_train)
            train_time = time.perf_counter() - t0

            train_auc = roc_auc_score(y_train, pipe.predict_proba(X_train)[:, 1])
            train_acc = accuracy_score(y_train, pipe.predict(X_train))
            row = {"model": name, "cv_score": best.value, "train_score": train_auc,
                   "gap": train_auc - best.value, "train_accuracy": train_acc,
                   "size_mb": file_size_mb(pipe), "train_time_s": train_time,
                   "latency_ms": latency_ms_per_1k(pipe, X_train)}

            mlflow.log_params({f"best_{k}": v for k, v in best.params.items()})
            mlflow.log_metrics({k: float(v) for k, v in row.items() if k != "model"})
            mlflow.sklearn.log_model(pipe, name=f"{name}_hotel_model",
                                     serialization_format="cloudpickle")
            print(f"{name}: CV {tp['cv_metric']}={best.value:.4f} | train={train_auc:.4f} "
                  f"| gap={row['gap']:.4f} | size={row['size_mb']:.2f}MB | fit={train_time:.1f}s")
            rows.append(row)
            fitted[name] = pipe

    table = pd.DataFrame(rows)
    decision = select_champion(table, sel["max_overfit_gap"], sel["tolerance"], sel["weights"])
    champion = decision["champion"]
    print(f"\nChampion: {champion}  (rejected for overfitting: {decision['rejected_for_overfitting']})")

    model_path = ROOT / tp["model_path"]
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted[champion], model_path, compress=3)

    # reports (kept in Git, shown in the CI summary)
    (ROOT / rep["comparison_csv"]).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(ROOT / rep["comparison_csv"], index=False)
    (ROOT / rep["comparison_md"]).write_text(
        f"## Model comparison (train / cross-validation only)\n\n{to_markdown(table)}\n\n"
        f"**Champion: {champion}**\n")
    (ROOT / rep["selection_json"]).write_text(json.dumps({
        **decision,
        "criteria": {"cv_metric": tp["cv_metric"], **sel},
        "champion_row": {k: (float(v) if k != "model" else v)
                         for k, v in table[table["model"] == champion].iloc[0].items()},
    }, indent=2))

    # registry: needs a DB-backed tracking store, so never fail the pipeline because of it
    try:
        with mlflow.start_run(run_name=f"CHAMPION_{champion}"):
            mlflow.set_tag("is_champion", "true")
            mlflow.log_params({"champion": champion})
            info = mlflow.sklearn.log_model(fitted[champion], name="champion_model",
                                            serialization_format="cloudpickle")
            mlflow.register_model(info.model_uri, "hotel_cancellation_model")
    except Exception as e:
        print("Model registry skipped:", e)


if __name__ == "__main__":
    main()
