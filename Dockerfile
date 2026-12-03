FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

# serving dependencies only (no mlflow / optuna / dvc)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# code + config + the model and reports produced by `dvc repro`
COPY params.yaml app.py ./
COPY src ./src
COPY models/model.joblib ./models/model.joblib
COPY reports ./reports
COPY data/processed/train.csv data/processed/test.csv ./data/processed/

# fail the build early if the model can't be loaded with these library versions
RUN python -c "from src.predict import load_model; load_model()"

# run as an unprivileged user; the app writes inference logs to data/monitoring
RUN useradd --create-home appuser && mkdir -p data/monitoring && chown -R appuser:appuser /app
USER appuser

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
COPY params.yaml app.py ./
COPY .streamlit ./.streamlit