"""DVC stage 5: evaluate the champion ONCE on the quarantined test set."""
import json

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import ROOT, load_params


def main():
    params = load_params()
    d, ev = params["data"], params["evaluation"]
    X_test = pd.read_csv(ROOT / d["X_test_path"])
    y_test = pd.read_csv(ROOT / d["y_test_path"]).iloc[:, 0]
    model = joblib.load(ROOT / params["train"]["model_path"])
    selection = json.loads((ROOT / params["reports"]["selection_json"]).read_text())
    champ = selection["champion_row"]

    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    test_auc = float(roc_auc_score(y_test, proba))

    metrics = {
        "champion": selection["champion"],
        "test_accuracy": float(accuracy_score(y_test, pred)),
        "test_precision": float(precision_score(y_test, pred)),
        "test_recall": float(recall_score(y_test, pred)),
        "test_f1": float(f1_score(y_test, pred)),
        "test_roc_auc": test_auc,
        "train_roc_auc": float(champ["train_score"]),
        "cv_roc_auc": float(champ["cv_score"]),
        "overfit_gap": float(champ["gap"]),             # train - CV  (used by the quality gate)
        "generalisation_gap": float(champ["train_score"]) - test_auc,   # train - test
    }
    (ROOT / ev["metrics_path"]).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / ev["metrics_path"]).write_text(json.dumps(metrics, indent=2))
    (ROOT / ev["details_path"]).write_text(json.dumps({
        "classification_report": classification_report(y_test, pred, output_dict=True),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
        "n_test_rows": int(len(y_test)),
    }, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
