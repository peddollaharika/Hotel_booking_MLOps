# Hotel Booking Cancellation – End-to-End MLOps

Predict `is_canceled` for hotel bookings.
**MLflow** (tracking + registry) · **Optuna** (tuning) · **DVC** (data/model versioning + pipeline) ·
**Drift detection** (KS / chi-square / PSI) · **Streamlit** (app) · **Docker + GitHub Actions** (CI/CD) · **AWS** (S3, ECR, EC2)

```
 hotel_bookings.csv ──dvc──► prepare ──► train (Optuna+MLflow) ──► models/model.joblib
        │ (S3 remote)           │                  │                      │
        ▼                       ▼                  ▼                      ▼
   data versioning      train/test CSV      mlflow.db / UI        Streamlit app (Docker)
                              │                                            ▲
                              └──► drift.py (new data vs train data)       │
 git push ──► GitHub Actions: lint + tests ──► dvc pull ──► docker build ──► ECR ──► EC2 ┘
```

## Project layout
```
params.yaml            all settings (trials, thresholds, paths) – tracked by DVC
dvc.yaml               pipeline: prepare -> train
src/config.py          columns, leakage list
src/features.py        feature engineering + preprocessing (INSIDE the sklearn pipeline)
src/data_prep.py       cleaning + stratified split
src/train.py           Optuna + MLflow, 4 models, picks best, saves model + metrics
src/drift.py           data-drift report (CLI exits 1 on drift)
src/predict.py         model loading / scoring
app/streamlit_app.py   Predict | Batch CSV | Drift monitor | Model info
tests/                 unit tests that run on synthetic data (used by CI)
Dockerfile, requirements*.txt, .github/workflows/{ci-cd,retrain}.yml
```

## 1. Local setup
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# put hotel_bookings.csv in data/raw/
git init && dvc init
```

## 2. Version the data with DVC (S3 remote)
```bash
dvc add data/raw/hotel_bookings.csv
git add data/raw/hotel_bookings.csv.dvc data/raw/.gitignore .dvc .dvcignore
git commit -m "track raw data with dvc"

dvc remote add -d s3remote s3://<your-bucket>/dvc-store
dvc remote modify s3remote region <your-region>
aws configure                                           # IAM user with S3 access
dvc push
```

## 3. Run the pipeline + MLflow
```bash
dvc repro                       # prepare -> train (several minutes)
mlflow ui --backend-store-uri sqlite:///mlflow.db       # http://127.0.0.1:5000
dvc metrics show                # best model's test metrics
dvc push && git add dvc.lock dvc.yaml params.yaml metrics/metrics.json && git commit -m "first model"
```
In MLflow you'll see one parent run per model with a nested child run per Optuna trial.
Change `n_trials` in `params.yaml`, run `dvc repro` again, then `dvc metrics diff` to compare experiments.

## 4. Data drift
```bash
python -m src.drift --current data/processed/test.csv   # same distribution -> no drift (exit 0)
python -m src.drift --simulate                          # shifted data -> drift (exit 1)
```
Report goes to `reports/drift_report.json`. The Streamlit "Data drift monitor" tab does the same interactively.
Drift detected → run the **Retrain** workflow (or `dvc repro` locally) and compare in MLflow.

## 5. Streamlit
```bash
streamlit run app/streamlit_app.py
```

## 6. Docker (test locally first)
```bash
docker build -t hotel-app . && docker run -p 8501:8501 hotel-app
```
> Pin `scikit-learn`, `pandas`, `numpy` in `requirements-deploy.txt` to the **exact** versions you trained with
> (`pip freeze`). A model pickled with one sklearn version can break on another.

## 7. AWS setup (one time)
1. **S3 bucket** – DVC remote (step 2).
2. **ECR repository** – e.g. `hotel-app`.
3. **EC2** (Ubuntu, t3.small+) – install Docker + AWS CLI (`sudo apt install -y docker.io awscli`,
   `sudo usermod -aG docker ubuntu`). Attach an **IAM role** with `AmazonEC2ContainerRegistryReadOnly`.
   Security group: inbound **22** (SSH) and **80** (HTTP).
4. **GitHub → Settings → Secrets → Actions**:
   `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION`, `ECR_REPOSITORY` (name only),
   `EC2_HOST` (public IP/DNS), `EC2_USER` (`ubuntu`), `EC2_SSH_KEY` (contents of the .pem file).
   The IAM user for the secrets needs S3 (DVC) + ECR push permissions.

## 8. CI/CD
`git push origin main` →
1. **test**: `ruff` + `pytest` (no data needed)
2. **build-and-push**: `dvc pull` model → build image → push to ECR
3. **deploy**: SSH to EC2 → pull image → restart container → open `http://<EC2_HOST>`

Pull requests only run step 1. The model file must be `dvc push`ed **before** you push the commit,
otherwise `dvc pull` in CI can't find it.

## Design decisions (good for your viva)
| Decision | Why |
|---|---|
| Dropped `reservation_status`, `reservation_status_date`, `assigned_room_type` | **Target leakage** – known only after the outcome. Keeping them gives ~100% fake accuracy. |
| Dropped `company`, `agent`, `arrival_date_year` | 94% missing / ID with huge cardinality / can't generalise to future years |
| Removed 32k duplicate rows | Duplicates leak between train and test. Cancel rate changes 37% → 27.5% after this. |
| Metric = ROC-AUC (CV) + F1/recall | Classes are imbalanced; accuracy alone is misleading |
| Preprocessing inside `Pipeline` | CV has no leakage; the Streamlit app sends raw columns |
| New pipeline built per trial | The Iris code mutates one global pipeline with `set_params` – works, but is fragile |
| Tune on a 25k sample, refit best on full train | Dataset is ~87k rows; keeps tuning fast |
| Best model chosen on **CV score**, not test | Choosing on test data would make the test score optimistic |
| Dropped KNN/GaussianNB | KNN is slow at inference on 87k rows; NB is weak here. Add them back in `train.py` if required. |
