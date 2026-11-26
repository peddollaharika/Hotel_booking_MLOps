"""DVC stage 2: tune several models with Optuna, track everything in MLflow,
pick the best by CV score, save it for deployment.

MLflow layout
  experiment HOTEL_CANCELLATION
    parent run  = "<ModelName>"           (best params, final train/test metrics, model)
      child run = "trial_<n>"             (params + cv score of every Optuna trial)
"""
import json
import os
import time

import joblib
import mlflow
import mlflow.sklearn
import optuna
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import ROOT, TARGET, load_params
from src.features import build_preprocessor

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


def evaluate(pipe, X, y):
    pred = pipe.predict(X)
    proba = pipe.predict_proba(X)[:, 1]
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, proba),
    }


def main():
    params = load_params()
    d, tp = params["data"], params["train"]
    train = pd.read_csv(ROOT / d["train_path"])
    test = pd.read_csv(ROOT / d["test_path"])
    X_train, y_train = train.drop(columns=[TARGET]), train[TARGET]
    X_test, y_test = test.drop(columns=[TARGET]), test[TARGET]

    # smaller stratified sample => fast tuning; the winner is refit on ALL training data
    n = min(tp["tune_sample_size"], len(X_train))
    idx = X_train.sample(n=n, random_state=SEED).index
    X_tune, y_tune = X_train.loc[idx], y_train.loc[idx]
    cv = StratifiedKFold(n_splits=tp["cv_folds"], shuffle=True, random_state=SEED)

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}"))
    mlflow.set_experiment(tp["experiment_name"])

    results, fitted = {}, {}
    for name in tp["models"]:
        space = SEARCH_SPACES[name]
        print(f"\n--- Optimizing {name} ---")

        with mlflow.start_run(run_name=name) as parent:
            def objective(trial):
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
            print(f"Best CV {tp['cv_metric']}: {best.value:.4f}")

            # refit best config on the full training set
            scaler, est = space(FixedTrial(best.params))
            pipe = make_pipeline(scaler, est)

            t0 = time.time()
            pipe.fit(X_train, y_train)
            fit_time = time.time() - t0
            t0 = time.time()
            test_m = evaluate(pipe, X_test, y_test)
            test_time = time.time() - t0
            train_m = evaluate(pipe, X_train, y_train)

            mlflow.log_params({f"best_{k}": v for k, v in best.params.items()})
            mlflow.log_metric(f"best_cv_{tp['cv_metric']}", best.value)
            mlflow.log_metrics({f"train_{k}": v for k, v in train_m.items()})
            mlflow.log_metrics({f"test_{k}": v for k, v in test_m.items()})
            mlflow.log_metrics({"fit_time_s": fit_time, "test_time_s": test_time})
            mlflow.sklearn.log_model(
                pipe,
                name=f"{name}_hotel_model",
                serialization_format="cloudpickle",
            )

            print(f"{name}: train AUC={train_m['roc_auc']:.3f} | test AUC={test_m['roc_auc']:.3f} "
                  f"| test F1={test_m['f1']:.3f} | fit {fit_time:.1f}s")
            results[name] = {"best_params": best.params, "cv_score": best.value,
                             "train": train_m, "test": test_m, "run_id": parent.info.run_id}
            fitted[name] = pipe

    # ---- pick the winner by CV score (NOT test score -> avoids selecting on the test set) ----
    winner = max(results, key=lambda m: results[m]["cv_score"])
    print(f"\nBest model: {winner}")
    model_path = ROOT / tp["model_path"]
    model_path.parent.mkdir(exist_ok=True, parents=True)
    joblib.dump(fitted[winner], model_path, compress=3)

    # register the winner in the MLflow Model Registry
    with mlflow.start_run(run_id=results[winner]["run_id"]):
        mlflow.set_tag("is_best_model", "true")
    try:
        mlflow.register_model(f"runs:/{results[winner]['run_id']}/{winner}_hotel_model",
                              "hotel_cancellation_model")
    except Exception as e:  # registry needs a DB-backed tracking store; don't fail the pipeline
        print("Model registry skipped:", e)

    metrics_path = ROOT / tp["metrics_path"]
    metrics_path.parent.mkdir(exist_ok=True, parents=True)
    summary = {"best_model": winner, **{f"test_{k}": float(v) for k, v in results[winner]["test"].items()},
               "cv_score": float(results[winner]["cv_score"]),
               "all_models": {m: {k: float(v) for k, v in r["test"].items()} for m, r in results.items()}}
    metrics_path.write_text(json.dumps(summary, indent=2))

    print("\n--- Summary (test set) ---")
    for m, r in results.items():
        print(f"{m:22s} CV={r['cv_score']:.4f}  AUC={r['test']['roc_auc']:.4f}  "
              f"F1={r['test']['f1']:.4f}  Acc={r['test']['accuracy']:.4f}")


if __name__ == "__main__":
    main()
