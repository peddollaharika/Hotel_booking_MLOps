import json
from datetime import date, timedelta

import pandas as pd
import streamlit as st

from src.booking import build_row, risk_level
from src.config import ROOT, load_params
from src.monitor_drift import analyse, load_logs, log_path, log_predictions, simulate_drift
from src.predict import predict

st.set_page_config(page_title="Hotel Cancellation Predictor", page_icon="🏨", layout="wide")

PARAMS = load_params()
COUNTRY_NAMES = {
    "PRT": "Portugal", "GBR": "United Kingdom", "FRA": "France", "ESP": "Spain", "DEU": "Germany",
    "ITA": "Italy", "IRL": "Ireland", "BEL": "Belgium", "BRA": "Brazil", "USA": "United States",
    "NLD": "Netherlands", "CHE": "Switzerland", "AUT": "Austria", "SWE": "Sweden", "POL": "Poland",
    "RUS": "Russia", "NOR": "Norway", "ROU": "Romania", "FIN": "Finland", "ISR": "Israel",
    "DNK": "Denmark", "AUS": "Australia", "AGO": "Angola", "CHN": "China", "IND": "India",
}
RISK = {
    "low": {"color": "#16A34A", "bg": "#DCFCE7", "label": "Low risk", "icon": "✅",
            "tip": "Booking looks safe. No action needed."},
    "medium": {"color": "#D97706", "bg": "#FEF3C7", "label": "Medium risk", "icon": "⚠️",
               "tip": "Send a reminder or confirmation before arrival."},
    "high": {"color": "#DC2626", "bg": "#FEE2E2", "label": "High risk", "icon": "🚨",
             "tip": "Consider requesting a deposit or confirming directly with the guest."},
}

st.markdown("""
<style>
#MainMenu, footer {visibility: hidden;}
.block-container {padding-top: 1.5rem; max-width: 1200px;}
.hero {background: linear-gradient(120deg, #0E7490 0%, #1D4ED8 100%); color: white;
       padding: 1.6rem 2rem; border-radius: 16px; margin-bottom: 1.2rem;
       box-shadow: 0 6px 18px rgba(14,116,144,.25);}
.hero h1 {color: white; margin: 0; font-size: 2rem; padding: 0;}
.hero p {margin: .3rem 0 0 0; opacity: .9; font-size: 1.02rem;}
.card {background: white; border-radius: 16px; padding: 1.4rem 1.4rem 1rem 1.4rem;
       box-shadow: 0 2px 10px rgba(15,23,42,.08); border: 1px solid #E2E8F0;}
.result-card {background: white; border-radius: 16px; padding: 1.2rem 1.4rem; text-align: center;
              box-shadow: 0 2px 10px rgba(15,23,42,.08); border: 1px solid #E2E8F0;}
.badge {display: inline-block; padding: .35rem 1rem; border-radius: 999px; font-weight: 700;
        font-size: 1.05rem; margin-top: .2rem;}
.tip {margin-top: .8rem; color: #334155; font-size: .97rem;}
.chips {margin-top: .9rem;}
.chip {display: inline-block; background: #F1F5F9; color: #334155; border-radius: 999px;
       padding: .2rem .7rem; margin: .15rem .1rem; font-size: .85rem;}
.placeholder {background: #F1F5F9; border: 2px dashed #CBD5E1; border-radius: 16px;
              padding: 3rem 1.5rem; text-align: center; color: #64748B;}
.section {font-weight: 700; color: #0F172A; margin: .2rem 0 .4rem 0; font-size: 1.05rem;}
div[data-testid="stMetric"] {background: white; border: 1px solid #E2E8F0; border-radius: 12px;
                             padding: .7rem 1rem; box-shadow: 0 1px 6px rgba(15,23,42,.05);}
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="hero"><h1>🏨 Hotel Booking Cancellation Predictor</h1>'
    "<p>Enter a few booking details and get the probability that the guest cancels.</p></div>",
    unsafe_allow_html=True)


def load_metrics():
    path = ROOT / PARAMS["evaluation"]["metrics_path"]
    return json.loads(path.read_text()) if path.exists() else None


def gauge_html(prob: float, level: str, chips: list[str]) -> str:
    r = RISK[level]
    arc = "M20 100 A80 80 0 0 1 180 100"
    parts = [
        '<div class="result-card">',
        '<svg viewBox="0 0 200 115" width="100%">',
        f'<path d="{arc}" fill="none" stroke="#E2E8F0" stroke-width="16" stroke-linecap="round"/>',
        f'<path d="{arc}" fill="none" stroke="{r["color"]}" stroke-width="16" stroke-linecap="round" '
        f'stroke-dasharray="{252 * prob:.1f} 252"/>',
        f'<text x="100" y="92" text-anchor="middle" font-size="34" font-weight="700" '
        f'fill="{r["color"]}">{prob:.0%}</text>',
        '<text x="100" y="110" text-anchor="middle" font-size="9" fill="#64748B">'
        "chance of cancellation</text>",
        "</svg>",
        f'<span class="badge" style="background:{r["bg"]};color:{r["color"]}">'
        f'{r["icon"]} {r["label"]}</span>',
        f'<div class="tip">{r["tip"]}</div>',
        '<div class="chips">' + "".join(f'<span class="chip">{c}</span>' for c in chips) + "</div>",
        "</div>",
    ]
    return "".join(parts)


with st.sidebar:
    st.markdown("### 🤖 Deployed model")
    m = load_metrics()
    if m:
        st.markdown(f"**{m['champion']}**")
        st.metric("Test ROC-AUC", f"{m['test_roc_auc']:.3f}")
        st.metric("Test accuracy", f"{m['test_accuracy']:.1%}")
        st.metric("Recall (cancellations caught)", f"{m['test_recall']:.1%}")
    else:
        st.info("Run `dvc repro` to train a model.")
    st.markdown("---")
    st.caption("Trained on 87k hotel bookings. Fields not shown in the form use typical values "
               "(e.g. meal = BB, room type = A, no booking changes).")

tab_predict, tab_model, tab_drift = st.tabs(["🔮 Predict", "📊 Model", "🛡️ Data drift"])

# ---------------------------------------------------------------- predict
with tab_predict:
    left, right = st.columns([3, 2], gap="large")

    with left:
        with st.form("booking"):
            st.markdown('<div class="section">🏨 Stay</div>', unsafe_allow_html=True)
            c1, c2, c3 = st.columns(3)
            hotel = c1.selectbox("Hotel", ["City Hotel", "Resort Hotel"])
            arrival = c2.date_input("Arrival date", value=date.today() + timedelta(days=30))
            nights = c3.number_input("Nights", 1, 30, 3)
            lead_time = st.slider("Booked how many days in advance?", 0, 500, 60)

            st.markdown('<div class="section">👥 Guest</div>', unsafe_allow_html=True)
            g1, g2, g3, g4 = st.columns(4)
            adults = g1.number_input("Adults", 1, 6, 2)
            children = g2.number_input("Children", 0, 4, 0)
            country = g3.selectbox("Country", list(COUNTRY_NAMES),
                                   format_func=lambda c: f"{COUNTRY_NAMES[c]} ({c})")
            customer = g4.selectbox("Guest type", ["Transient", "Transient-Party", "Contract", "Group"])
            previous = st.slider("Previous cancellations by this guest", 0, 5, 0)

            st.markdown('<div class="section">💳 Booking</div>', unsafe_allow_html=True)
            b1, b2, b3 = st.columns(3)
            market = b1.selectbox("Booking channel", ["Online TA", "Offline TA/TO", "Direct", "Groups",
                                                      "Corporate", "Complementary", "Aviation"])
            deposit = b2.selectbox("Deposit", ["No Deposit", "Non Refund", "Refundable"])
            adr = b3.number_input("Price per night", 0.0, 1000.0, 100.0, step=5.0)
            s1, s2 = st.columns(2)
            requests = s1.slider("Special requests", 0, 5, 0)
            parking = s2.slider("Parking spaces", 0, 3, 0)

            go = st.form_submit_button("🔮 Predict cancellation risk", type="primary")

        if go:
            row = build_row(
                hotel=hotel, arrival=arrival, nights=int(nights), lead_time=lead_time,
                adults=int(adults), children=int(children), country=country, market_segment=market,
                deposit_type=deposit, customer_type=customer, adr=float(adr),
                special_requests=requests, parking_spaces=parking, previous_cancellations=previous)
            try:
                result = predict(row)
                prob = float(result["cancel_probability"].iloc[0])
                st.session_state["last"] = {
                    "prob": prob,
                    "chips": [hotel, f"{arrival:%d %b %Y}", f"{int(nights)} night(s)",
                              f"{int(adults) + int(children)} guest(s)", COUNTRY_NAMES[country],
                              f"{adr:,.0f}/night", deposit],
                }
                try:
                    log_predictions(row, result)      # every request feeds the drift monitor
                except OSError:
                    pass
            except FileNotFoundError:
                st.session_state.pop("last", None)
                st.error("models/model.joblib not found. Run `dvc repro` first.")

    with right:
        last = st.session_state.get("last")
        if last:
            st.markdown(gauge_html(last["prob"], risk_level(last["prob"]), last["chips"]),
                        unsafe_allow_html=True)
        else:
            st.markdown('<div class="placeholder"><h3>Your result appears here</h3>'
                        "<p>Fill in the booking on the left and press <b>Predict</b>.</p></div>",
                        unsafe_allow_html=True)

# ---------------------------------------------------------------- model
with tab_model:
    metrics = load_metrics()
    comparison_file = ROOT / PARAMS["reports"]["comparison_csv"]
    selection_file = ROOT / PARAMS["reports"]["selection_json"]
    if metrics:
        st.subheader(f"🏆 Champion: {metrics['champion']}")
        cols = st.columns(5)
        for col, (label, key) in zip(cols, [("Accuracy", "test_accuracy"), ("Precision", "test_precision"),
                                            ("Recall", "test_recall"), ("F1", "test_f1"),
                                            ("ROC-AUC", "test_roc_auc")]):
            col.metric(label, f"{metrics[key]:.3f}")
        st.caption(f"Overfit gap (train − cross-validation ROC-AUC): {metrics['overfit_gap']:.3f}")
    if comparison_file.exists():
        st.markdown("#### All candidate models (train / cross-validation only)")
        st.dataframe(pd.read_csv(comparison_file), hide_index=True)
    if selection_file.exists():
        sel = json.loads(selection_file.read_text())
        rejected = ", ".join(sel["rejected_for_overfitting"]) or "none"
        st.markdown(f"**Rejected for overfitting:** {rejected}")
        st.markdown("**Finalists ranked by cost** (size, training time, prediction speed):")
        st.dataframe(pd.DataFrame(sel["finalists"]), hide_index=True)
    if not (metrics or comparison_file.exists()):
        st.info("No reports found. Run `dvc repro` first.")

# ---------------------------------------------------------------- data drift
with tab_drift:
    min_rows = PARAMS["monitoring"]["min_rows"]
    logs = load_logs()
    st.markdown("#### Is today's traffic different from the training data?")
    st.metric("Logged requests", len(logs), help=f"At least {min_rows} are needed for a drift check")

    if not (ROOT / PARAMS["data"]["train_path"]).exists():
        st.info("Baseline data (data/processed/train.csv) not found.")
    else:
        d1, d2, d3 = st.columns(3)
        if d1.button("Generate normal traffic (demo)"):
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
            if rep["dataset_drift"]:
                st.error(f"🚨 Dataset drift detected: {rep['n_drifted']} of {rep['n_features']} "
                         f"features changed ({rep['drifted_share']:.0%}). Retraining is recommended.")
            else:
                st.success(f"✅ Distribution healthy: {rep['n_drifted']} of {rep['n_features']} "
                           f"features changed ({rep['drifted_share']:.0%}).")
            table = pd.DataFrame(rep["features"]).T.sort_values("psi", ascending=False)
            table["psi"] = table["psi"].astype(float)
            st.bar_chart(table["psi"])
            drifted = table[table["drifted"].astype(bool)]
            if not drifted.empty:
                st.markdown("**Drifted features**")
                st.dataframe(drifted[["test", "p_value", "psi"]])