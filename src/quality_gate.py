"""CI quality gate: exit 1 if the freshly trained champion is not good enough."""
import json
import sys

from src.config import ROOT, load_params


def check(metrics: dict, min_auc: float, max_gap: float) -> list[str]:
    problems = []
    if metrics["test_roc_auc"] < min_auc:
        problems.append(f"test ROC-AUC {metrics['test_roc_auc']:.4f} < {min_auc}")
    if metrics["overfit_gap"] >= max_gap:
        problems.append(f"overfit gap {metrics['overfit_gap']:.4f} >= {max_gap}")
    return problems


def main():
    p = load_params()
    metrics = json.loads((ROOT / p["evaluation"]["metrics_path"]).read_text())
    problems = check(metrics, p["evaluation"]["min_test_roc_auc"], p["selection"]["max_overfit_gap"])
    print(f"Champion: {metrics['champion']} | test ROC-AUC {metrics['test_roc_auc']:.4f} "
          f"| overfit gap {metrics['overfit_gap']:.4f}")
    if problems:
        print("QUALITY GATE FAILED:\n - " + "\n - ".join(problems))
        sys.exit(1)
    print("QUALITY GATE PASSED")


if __name__ == "__main__":
    main()
