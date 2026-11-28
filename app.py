import json

import pandas as pd
import streamlit as st

from src.config import RAW_INPUT_COLUMNS, ROOT, load_params
from src.monitor_drift import analyse, load_logs, log_path, log_predictions, simulate_drift
from src.predict import predict

st.set_page_config(page_title="Hotel Cancellation Predictor", page_icon="🏨", layout="wide")
st.title("🏨 Hotel Booking Cancellation Predictor")
tab_live, tab_batch, tab_lineage, tab_drift = st.tabs(
    ["🏨 Live inference", "📄 Batch (CSV)", "📊 Model lineage", "🛡️ Data drift"])

PARAMS = load_params()
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
COUNTRIES = ["PRT", "GBR", "FRA", "ESP", "DEU", "ITA", "IRL", "BEL", "BRA", "USA", "NLD", "CHE",
             "AUT", "SWE", "POL", "RUS", "NOR", "ROU", "FIN", "ISR", "DNK", "AUS", "AGO", "CHN", "IND"]


def show_result(prob: float):
    c1, c2 = st.columns(2)
    c1.metric("Cancellation probability", f"{prob:.1%}")
    if prob >= 0.5:
        c2.error("⚠️ High risk of cancellation")
    elif prob >= 0.3:
        c2.warning("Medium risk")
    else:
        c2.success("✅ Low risk")


# ---------------------------------------------------------------- live inference
with tab_live:
    with st.form("booking"):
        a, b, c = st.columns(3)
        hotel = a.selectbox("Hotel", ["City Hotel", "Resort Hotel"])
        lead_time = a.number_input("Lead time (days)", 0, 750, 60)
        month = a.selectbox("Arrival month", MONTHS, index=6)
        week = a.number_input("Arrival week number", 1, 53, 27)
        day = a.number_input("Arrival day of month", 1, 31, 15)
        wend = a.number_input("Weekend nights", 0, 20, 1)
        wnight = a.number_input("Week nights", 0, 50, 2)

        adults = b.number_input("Adults", 0, 10, 2)
        children = b.number_input("Children", 0, 10, 0)
        babies = b.number_input("Babies", 0, 10, 0)
        meal = b.selectbox("Meal", ["BB", "HB", "FB", "SC", "Undefined"])
        country = b.selectbox("Country", COUNTRIES)
        market = b.selectbox("Market segment", ["Online TA", "Offline TA/TO", "Direct", "Groups",
                                                "Corporate", "Complementary", "Aviation", "Undefined"])
        channel = b.selectbox("Distribution channel", ["TA/TO", "Direct", "Corporate", "GDS", "Undefined"])

        room = c.selectbox("Reserved room type", list("ABCDEFGHL"))
        deposit = c.selectbox("Deposit type", ["No Deposit", "Non Refund", "Refundable"])
        cust = c.selectbox("Customer type", ["Transient", "Transient-Party", "Contract", "Group"])
        adr = c.number_input("Average daily rate (ADR)", 0.0, 1000.0, 100.0)
        repeated = c.selectbox("Repeated guest?", [0, 1])
        prev_c = c.number_input("Previous cancellations", 0, 30, 0)
        prev_nc = c.number_input("Previous bookings not cancelled", 0, 80, 0)
        changes = c.number_input("Booking changes", 0, 20, 0)
        waiting = c.number_input("Days in waiting list", 0, 400, 0)
        parking = c.number_input("Parking spaces required", 0, 8, 0)
        requests = c.number_input("Special requests", 0, 5, 0)
        go = st.form_submit_button("Predict", type="primary")

    if go:
        row = pd.DataFrame([{
            "lead_time": lead_time, "arrival_date_week_number": week, "arrival_date_day_of_month": day,
            "stays_in_weekend_nights": wend, "stays_in_week_nights": wnight, "adults": adults,
            "children": children, "babies": babies, "is_repeated_guest": repeated,
            "previous_cancellations": prev_c, "previous_bookings_not_canceled": prev_nc,
            "booking_changes": changes, "days_in_waiting_list": waiting, "adr": adr,
            "required_car_parking_spaces": parking, "total_of_special_requests": requests,
            "hotel": hotel, "arrival_date_month": month, "meal": meal, "country": country,
            "market_segment": market, "distribution_channel": channel, "reserved_room_type": room,
            "deposit_type": deposit, "customer_type": cust}])
        try:
            result = predict(row)
            show_result(float(result["cancel_probability"].iloc[0]))
            log_predictions(row, result)          # every request is logged for drift monitoring
        except FileNotFoundError:
            st.error("models/model.joblib not found. Run `dvc repro` first.")

# ---------------------------------------------------------------- batch
with tab_batch:
    st.write("Upload a CSV with the columns the model expects (extra columns are ignored).")
    up = st.file_uploader("CSV file", type="csv", key="batch")
    if up:
        df = pd.read_csv(up)
        missing = [c for c in RAW_INPUT_COLUMNS if c not in df.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            result = predict(df)
            out = pd.concat([df, result], axis=1)
            st.metric("Predicted cancellation rate", f"{out['prediction'].mean():.1%}")
            st.dataframe(out.head(200))
            st.download_button("Download predictions", out.to_csv(index=False), "predictions.csv")
            if st.button("Add these requests to the monitoring log"):
                st.success(f"Logged {log_predictions(df, result)} rows")

# ---------------------------------------------------------------- model lineage
with tab_lineage:
    metrics_file = ROOT / PARAMS["evaluation"]["metrics_path"]
    comparison_file = ROOT / PARAMS["reports"]["comparison_csv"]
    selection_file = ROOT / PARAMS["reports"]["selection_json"]
    if metrics_file.exists():
        m = json.loads(metrics_file.read_text())
        st.subheader(f"Champion: {m['champion']}")
        cols = st.columns(5)
        for col, k in zip(cols, ["accuracy", "precision", "recall", "f1", "roc_auc"]):
            col.metric(k, f"{m['test_' + k]:.3f}")
        st.caption(f"Overfit gap (train - CV ROC-AUC): {m['overfit_gap']:.3f}")
    if comparison_file.exists():
        st.write("All candidate models (train / cross-validation only)")
        st.dataframe(pd.read_csv(comparison_file))
    if selection_file.exists():
        sel = json.loads(selection_file.read_text())
        st.write(f"Rejected for overfitting: {sel['rejected_for_overfitting'] or 'none'}")
        st.write("Finalists ranked by cost (size, train time, latency):")
        st.dataframe(pd.DataFrame(sel["finalists"]))
    if not (metrics_file.exists() or comparison_file.exists()):
        st.info("No reports found. Run `dvc repro` first.")

# ---------------------------------------------------------------- data drift
with tab_drift:
    min_rows = PARAMS["monitoring"]["min_rows"]
    logs = load_logs()
    st.write(f"Logged production requests: **{len(logs)}** (need at least {min_rows} to analyse)")
    train_file = ROOT / PARAMS["data"]["train_path"]
    if not train_file.exists():
        st.info("Baseline data (data/processed/train.csv) not found.")
    else:
        d1, d2, d3 = st.columns(3)
        if d1.button("Generate normal sample traffic (demo)"):
            sample = pd.read_csv(ROOT / PARAMS["data"]["test_path"]).sample(500, random_state=1)
            log_path().unlink(missing_ok=True)
            log_predictions(sample)
            st.rerun()
        if d2.button("Generate drifted traffic (demo)"):
            sample = pd.read_csv(ROOT / PARAMS["data"]["test_path"]).sample(500, random_state=1)
            log_path().unlink(missing_ok=True)
            log_predictions(simulate_drift(sample))
            st.rerun()
        if d3.button("Clear logs"):
            log_path().unlink(missing_ok=True)
            st.rerun()

        if len(logs) >= min_rows and st.button("Run drift detection", type="primary"):
            rep = analyse(logs)
            (st.error if rep["dataset_drift"] else st.success)(
                f"{rep['n_drifted']}/{rep['n_features']} features drifted "
                f"({rep['drifted_share']:.0%}) → dataset drift: {rep['dataset_drift']}")
            tbl = pd.DataFrame(rep["features"]).T.sort_values("psi", ascending=False)
            st.dataframe(tbl)
            st.bar_chart(tbl["psi"].astype(float))
            if rep["dataset_drift"]:
                st.warning("Recommended action: retrain on recent data (`dvc repro`) "
                           "and compare in MLflow.")
