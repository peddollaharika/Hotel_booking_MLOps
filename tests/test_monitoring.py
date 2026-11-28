from src.config import RAW_INPUT_COLUMNS
from src.monitor_drift import (
    LOG_COLUMNS,
    detect_drift,
    load_logs,
    log_predictions,
    psi,
    render_alert,
    render_html,
    simulate_drift,
)
from tests.helpers import make_df


def test_log_schema_and_append(tmp_path):
    path = tmp_path / "logs.csv"
    df = make_df(5)
    log_predictions(df, path=path)
    log_predictions(df, path=path)
    logs = load_logs(path)
    assert list(logs.columns) == LOG_COLUMNS
    assert len(logs) == 10
    assert set(RAW_INPUT_COLUMNS) <= set(logs.columns)


def test_load_logs_missing_file(tmp_path):
    assert load_logs(tmp_path / "none.csv").empty


def test_no_drift_on_same_distribution():
    report = detect_drift(make_df(2000, seed=1), make_df(2000, seed=2))
    assert not report["dataset_drift"]


def test_drift_detected_on_shifted_data():
    ref = make_df(2000, seed=1)
    report = detect_drift(ref, simulate_drift(make_df(2000, seed=2)))
    assert report["dataset_drift"]
    assert report["features"]["lead_time"]["drifted"]
    assert report["features"]["adr"]["drifted"]


def test_psi_identical_is_zero():
    df = make_df(1000)
    assert psi(df["adr"], df["adr"]) < 1e-6


def test_reports_render():
    ref = make_df(1000, seed=1)
    report = detect_drift(ref, simulate_drift(make_df(1000, seed=2)))
    assert "DATASET DRIFT DETECTED" in render_html(report)
    assert "lead_time" in render_alert(report)
