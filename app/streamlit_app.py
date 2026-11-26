import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # so `import src` works

import pandas as pd
import streamlit as st

from src.config import RAW_INPUT_COLUMNS, ROOT, load_params
from src.drift import detect_drift, simulate_drift
from src.predict import predict

st.set_page_config(page_title="Hotel Cancellation Predictor", page_icon="🏨", layout="wide")
st.title("🏨 Hotel Booking Cancellation Predictor")
tab_single, tab_batch, tab_drift, tab_model = st.tabs(
    ["Single booking", "Batch (CSV)", "Data drift monitor", "Model info"])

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


# ---------------------------------------------------------------- single booking
with tab_single:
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
            show_result(float(predict(row)["cancel_probability"].iloc[0]))
        except FileNotFoundError:
            st.error("models/model.joblib not found. Run `dvc repro` (or `dvc pull`) first.")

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
            out = pd.concat([df, predict(df)], axis=1)
            st.metric("Predicted cancellation rate", f"{out['prediction'].mean():.1%}")
            st.dataframe(out.head(200))
            st.download_button("Download predictions", out.to_csv(index=False), "predictions.csv")

# ---------------------------------------------------------------- drift
with tab_drift:
    st.write("Compare new bookings against the **training data** distribution.")
    dp = load_params()["drift"]
    train_path = ROOT / load_params()["data"]["train_path"]
    if not train_path.exists():
        st.info("Reference data (data/processed/train.csv) not found in this deployment. "
                "Run `dvc pull` or mount the data to enable drift monitoring.")
    else:
        use_sim = st.checkbox("Use simulated drifted data (demo)")
        up2 = st.file_uploader("…or upload new bookings CSV", type="csv", key="drift")
        current = None
        if use_sim:
            current = simulate_drift(pd.read_csv(ROOT / load_params()["data"]["test_path"]))
        elif up2:
            current = pd.read_csv(up2)
        if current is not None:
            rep = detect_drift(pd.read_csv(train_path), current, dp["alpha"],
                               dp["psi_threshold"], dp["max_drifted_share"])
            (st.error if rep["dataset_drift"] else st.success)(
                f"{rep['n_drifted']}/{rep['n_features']} features drifted "
                f"({rep['drifted_share']:.0%}) → dataset drift: {rep['dataset_drift']}")
            tbl = pd.DataFrame(rep["features"]).T.sort_values("psi", ascending=False)
            st.dataframe(tbl)
            st.bar_chart(tbl["psi"])
            if rep["dataset_drift"]:
                st.warning("Recommended action: retrain on recent data (`dvc repro`) and compare in MLflow.")

# ---------------------------------------------------------------- model info
with tab_model:
    m = ROOT / load_params()["train"]["metrics_path"]
    if m.exists():
        data = json.loads(m.read_text())
        st.subheader(f"Deployed model: {data['best_model']}")
        cols = st.columns(5)
        for col, k in zip(cols, ["accuracy", "precision", "recall", "f1", "roc_auc"]):
            col.metric(k, f"{data['test_' + k]:.3f}")
        st.write("All candidate models (test set)")
        st.dataframe(pd.DataFrame(data["all_models"]).T)
    else:
        st.info("metrics/metrics.json not found.")
