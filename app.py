"""Streamlit app for Hotel Haven booking cancellation prediction."""
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
CATEGORICAL = ["type of meal", "room type", "market segment type"]
ALERT_THRESHOLD = 0.7


@st.cache_data
def load_data():
    data = pd.read_csv(Path(__file__).parent / "booking.csv")
    data = data.rename(columns={"P-C": "previous cancellations",
                                "P-not-C": "previous non-cancellations"})
    dates = pd.to_datetime(data["date of reservation"], format="%m/%d/%Y", errors="coerce")
    data["date of reservation"] = dates
    data = data.dropna(subset=["date of reservation"]).drop(columns="Booking_ID").reset_index(drop=True)
    data["year"] = data["date of reservation"].dt.year
    data["month"] = data["date of reservation"].dt.month
    data["canceled"] = (data["booking status"] == "Canceled").astype(int)
    return data


@st.cache_resource(show_spinner="Training the model (first visit only)...")
def train_model():
    """Same split, pipeline and tuned settings as the notebook."""
    data = load_data()
    X = data.drop(columns=["booking status", "canceled", "date of reservation"])
    y = data["canceled"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    numerical = [c for c in X.columns if c not in CATEGORICAL]
    model = Pipeline([
        ("prep", ColumnTransformer([
            ("num", StandardScaler(), numerical),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL)])),
        ("smote", SMOTE(random_state=SEED)),
        ("model", RandomForestClassifier(n_estimators=200, max_depth=20, random_state=SEED, n_jobs=-1)),
    ])
    model.fit(X_train, y_train)
    prob = model.predict_proba(X_test)[:, 1]
    return model, list(X.columns), y_test, prob


def predict_page(data, model, features):
    st.subheader("Will this booking be cancelled?")
    with st.form("booking"):
        stay, service, guest = st.columns(3)
        with stay:
            st.markdown("**Booking**")
            booked_on = st.date_input("Reservation date", date(2018, 10, 1),
                                      min_value=date(2017, 7, 1), max_value=date(2018, 12, 31),
                                      help="Limited to the period the model learned from.")
            lead = st.number_input("Lead time (days before arrival)", 0, int(data["lead time"].max()), 60)
            segment = st.selectbox("Market segment", sorted(data["market segment type"].unique()), index=4)
            weekend = st.number_input("Weekend nights", 0, int(data["number of weekend nights"].max()), 1)
            week = st.number_input("Week nights", 0, int(data["number of week nights"].max()), 2)
        with service:
            st.markdown("**Room and services**")
            room = st.selectbox("Room type", sorted(data["room type"].unique()))
            meal = st.selectbox("Meal plan", sorted(data["type of meal"].unique()))
            price = st.number_input("Average price", 0.0, float(data["average price"].max()), 100.0, step=5.0)
            requests = st.number_input("Special requests", 0, int(data["special requests"].max()), 0)
            parking = st.checkbox("Needs a parking space")
        with guest:
            st.markdown("**Guests**")
            adults = st.number_input("Adults", 0, int(data["number of adults"].max()), 2)
            children = st.number_input("Children", 0, int(data["number of children"].max()), 0)
            repeated = st.checkbox("Repeat guest")
            prev_cancel = st.number_input("Previous cancellations", 0,
                                          int(data["previous cancellations"].max()), 0)
            prev_kept = st.number_input("Previous bookings not cancelled", 0,
                                        int(data["previous non-cancellations"].max()), 0)
        submitted = st.form_submit_button("Predict", type="primary")

    if not submitted:
        return
    row = pd.DataFrame([{
        "number of adults": adults, "number of children": children,
        "number of weekend nights": weekend, "number of week nights": week,
        "type of meal": meal, "car parking space": int(parking), "room type": room,
        "lead time": lead, "market segment type": segment, "repeated": int(repeated),
        "previous cancellations": prev_cancel, "previous non-cancellations": prev_kept,
        "average price": price, "special requests": requests,
        "year": booked_on.year, "month": booked_on.month}])[features]
    risk = model.predict_proba(row)[0, 1]

    st.metric("Cancellation risk score", f"{risk:.0%}")
    st.progress(float(risk))
    if risk >= ALERT_THRESHOLD:
        st.error("High risk: follow up with this guest.")
    elif risk >= 0.5:
        st.warning("Medium risk: likely to cancel, keep an eye on it.")
    else:
        st.success("Low risk: likely to stay.")
    st.caption("The score ranks bookings by risk. It is not an exact probability.")


def insights_page(data):
    total, cancelled, rate = st.columns(3)
    total.metric("Bookings", f"{len(data):,}")
    cancelled.metric("Cancelled", f"{data['canceled'].sum():,}")
    rate.metric("Cancellation rate", f"{data['canceled'].mean():.1%}")

    st.subheader("Cancellation rate (%)")
    bands = pd.cut(data["lead time"], [-1, 7, 30, 90, 180, 1000],
                   labels=["0-7", "8-30", "31-90", "91-180", "180+"])
    options = {"Lead time (days)": bands, "Market segment": data["market segment type"],
               "Special requests": data["special requests"], "Room type": data["room type"],
               "Meal plan": data["type of meal"]}
    choice = st.selectbox("Compare by", list(options))
    grouped = data["canceled"].groupby(options[choice], observed=True)
    table = pd.DataFrame({"Cancelled (%)": (grouped.mean() * 100).round(1), "Bookings": grouped.size()})
    table.index.name = choice
    st.bar_chart(table["Cancelled (%)"], x_label=choice, y_label="Cancelled (%)", sort=False)
    st.dataframe(table)

    st.subheader("Monthly bookings")
    recent = data[data["date of reservation"] >= "2017-07-01"]
    monthly = recent.groupby(recent["date of reservation"].dt.to_period("M").dt.to_timestamp())["canceled"].agg(
        ["size", "sum"])
    monthly.columns = ["All bookings", "Cancelled"]
    st.line_chart(monthly, color=["#2a78d6", "#eb6834"])


def performance_page(y_test, prob):
    threshold = st.slider("Flag a booking when its risk score is at least", 0.1, 0.9, ALERT_THRESHOLD, 0.05)
    pred = (prob >= threshold).astype(int)
    cols = st.columns(4)
    cols[0].metric("Cancellations caught", f"{recall_score(y_test, pred):.0%}")
    cols[1].metric("Alerts that are correct", f"{precision_score(y_test, pred, zero_division=0):.0%}")
    cols[2].metric("Accuracy", f"{accuracy_score(y_test, pred):.1%}")
    cols[3].metric("ROC AUC", f"{roc_auc_score(y_test, prob):.2f}")

    st.dataframe(pd.DataFrame(confusion_matrix(y_test, pred),
                              index=["Actually stayed", "Actually cancelled"],
                              columns=["Predicted: stays", "Predicted: cancels"]))
    st.caption(f"Measured on {len(y_test):,} bookings held back from training.")
    st.info("When predicting later bookings from earlier ones, the notebook found the model "
            "catches fewer cancellations (68% at a 50% threshold), so retrain it regularly.")


def main():
    st.set_page_config(page_title="Hotel Haven Cancellations", page_icon="🏨", layout="wide")
    st.markdown(
        "<div style='background:linear-gradient(120deg,#1d6293,#1b2a5e);color:white;"
        "padding:1.4rem 1.8rem;border-radius:12px;margin-bottom:1rem'>"
        "<div style='font-size:1.9rem;font-weight:700'>🏨 Hotel Haven</div>"
        "<div>Booking cancellation prediction</div></div>", unsafe_allow_html=True)
    data = load_data()
    model, features, y_test, prob = train_model()
    predict, insights, performance = st.tabs(["Predict", "Insights", "Model performance"])
    with predict:
        predict_page(data, model, features)
    with insights:
        insights_page(data)
    with performance:
        performance_page(y_test, prob)


main()
