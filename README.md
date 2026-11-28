# 🏨 Hotel Booking Cancellation – End-to-End MLOps

Predicts whether a hotel booking will be cancelled (`is_canceled`). The project covers the full ML
lifecycle: **data & pipeline versioning (DVC), Bayesian hyperparameter search (Optuna), experiment
tracking (MLflow), multi-criteria champion selection, test-set quarantine, CI/CD quality gates,
containerised serving (Docker + Streamlit), and production data-drift monitoring with
scheduled alerting and retraining.**

## Architecture

```
data/raw/hotel_bookings.csv
   │  data_ingestion        validate schema
   ▼
data/ingested/…
   │  data_preprocessing    dedup · drop leaky columns · remove bad rows · stratified split
   ▼
data/processed/train.csv, test.csv
   │  feature_engineering   X / y files   (test files are QUARANTINED)
   ▼
X_train, y_train                                   X_test, y_test
   │  model_building (Optuna + MLflow)                    │
   │  4 models → overfit filter → tolerance → cost        │
   ▼                                                      ▼
models/model.joblib (champion) ──────────────► model_evaluation → reports/metrics.json
   │
   ├──► app.py (Streamlit) ──logs requests──► data/monitoring/inference_logs.csv
   │                                                   │
   │                                     src/monitor_drift.py (KS / chi² / PSI)
   │                                                   ▼
   │                                   reports/drift_report.html · .json · drift_alert.md
   ▼
GitHub Actions
  main.yaml                       lint → pytest → dvc repro → quality gate → Docker build
                                  → container smoke test → push to Docker Hub
  scheduled_drift_retrain.yaml    weekly drift check → GitHub issue + webhook → dvc repro (CT)
```

## Repository structure

```
.github/workflows/main.yaml                  CI/CD
.github/workflows/scheduled_drift_retrain.yaml   drift alert + continuous training
data/raw/hotel_bookings.csv                  raw data (committed: 16 MB)
src/data_ingestion.py                        stage 1
src/data_preprocessing.py                    stage 2
src/feature_engineering.py                   stage 3
src/model_building.py                        stage 4: Optuna + MLflow + champion selection
src/model_evaluation.py                      stage 5: one-time evaluation on the test set
src/selection.py                             champion-selection rules (unit-tested)
src/quality_gate.py                          CI gate
src/monitor_drift.py                         inference logging + drift detection + alerts
src/features.py, config.py, predict.py       shared code
tests/                                       19 tests (data, model, monitoring)
app.py                                       Streamlit app (4 tabs)
Dockerfile, .dockerignore                    non-root production image
params.yaml, dvc.yaml, dvc.lock              configuration and pipeline
requirements-dvc.txt                         training / CI dependencies
requirements.txt                             slim serving dependencies (Docker)
```

## Key design decisions

| Decision | Why |
|---|---|
| Dropped `reservation_status`, `reservation_status_date`, `assigned_room_type` | **Target leakage**: only known after the outcome |
| Dropped `company`, `agent`, `arrival_date_year` | 94% missing / high-cardinality ID / cannot generalise to future years |
| Removed ~32k duplicate rows | Duplicates leak between train and test (cancel rate 37% → 27.5%) |
| ROC-AUC for tuning, F1/recall reported | Imbalanced classes make accuracy misleading |
| Preprocessing inside the sklearn `Pipeline` | No leakage in CV; the app sends raw columns |
| Test set quarantined | `model_building` never reads it; only `model_evaluation` does, once |
| Champion ≠ best score | Overfit gap < 0.08 (hard filter) → models within 0.01 of the best → lowest cost = 0.4·size + 0.3·train time + 0.3·latency |
| Quality gate | CI fails if test ROC-AUC < 0.80 or overfit gap ≥ 0.08 |
| Drift = KS (numeric), chi² (categorical), PSI | Rare categories are grouped first, so small samples don't cause false alarms |

## Quickstart (Windows)

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dvc.txt

dvc repro                 # runs all 5 stages (several minutes)
dvc metrics show
mlflow ui --backend-store-uri sqlite:///mlflow.db     # http://127.0.0.1:5000

python -m pytest tests/ -v
ruff check .

streamlit run app.py      # http://localhost:8501
```

### Drift monitoring
```bash
python -m src.monitor_drift --generate-sample-data   # normal traffic  -> no drift
python -m src.monitor_drift --simulate-drift         # shifted traffic -> drift, writes reports/drift_alert.md
python -m src.monitor_drift                          # analyse the real logs written by the app
```
Open `reports/drift_report.html` for the visual report.

### Docker
```bash
docker build -t hotel-booking-mlops .
docker run -p 8501:8501 hotel-booking-mlops
```
The image needs `models/model.joblib` and `reports/`, which `dvc repro` creates.

## CI/CD

Every push / pull request to `main` runs `.github/workflows/main.yaml`:
1. `ruff` lint and `pytest` (19 tests, synthetic data)
2. `dvc repro`: retrains the whole pipeline on GitHub (5 trials per model to keep it short)
3. **Quality gate**
4. Model comparison table published to the run summary
5. Docker build + container health smoke test
6. Push to Docker Hub (only on `main`, only if the secrets below exist)

Optional secrets (Settings → Secrets and variables → Actions):
`DOCKERHUB_USERNAME`, `DOCKERHUB_TOKEN` (Docker Hub → Account settings → Personal access tokens),
`ALERT_WEBHOOK_URL` (Slack/Discord).

### Scheduled drift check and retraining
`scheduled_drift_retrain.yaml` runs every Monday (or manually: Actions → Run workflow, tick
"simulate drift" to demo it). If dataset drift is found it opens a GitHub issue, sends the webhook,
retrains with `dvc repro`, applies the quality gate and commits the refreshed reports.

## Notes / limitations
- No DVC remote is used: the raw CSV is small enough to live in Git, and CI retrains from it.
  For larger data, add a remote (`dvc remote add -d storage s3://…`) and `dvc push`/`dvc pull`.
- The retrained model from the scheduled job is uploaded as a workflow artifact; it is not stored
  in Git.
- Candidate models other than the champion are tracked in MLflow, not saved as separate files.
