# =========================
# 0) IMPORTS
# =========================

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
import pandas as pd
import joblib

from src.data_cleaning import clean_data
from src.feature_engineering import add_features

# =========================
# 1) LOAD MODEL
# =========================

model = joblib.load("models/churn_model.pkl")

st.set_page_config(page_title="Customer Churn Intelligence", layout="wide")

st.title("📊 Customer Churn Intelligence System")
st.write("Predict churn risk, segment customers, and recommend actions.")

# =========================
# 2) USER INPUT
# =========================

st.sidebar.header("Customer Inputs")

tenure_mo = st.sidebar.slider("Tenure (months)", 0, 72, 12)
monthly_fee = st.sidebar.slider("Monthly Fee", 0.0, 200.0, 70.0)
total_billed = st.sidebar.slider("Total Billed", 0.0, 10000.0, 1000.0)
extra_data_fees_total = st.sidebar.slider("Extra Data Fees", 0.0, 500.0, 0.0)
refunds_total = st.sidebar.slider("Refunds Total", 0.0, 500.0, 0.0)
services_addon_count = st.sidebar.slider("Number of Add-ons", 0, 10, 2)
referrals_count = st.sidebar.slider("Referrals", 0, 10, 0)

contract_term = st.sidebar.selectbox("Contract Term", ["Month-to-month", "One year", "Two year"])
internet_tech = st.sidebar.selectbox("Internet Technology", ["Fiber optic", "DSL", "Cable"])
tech_support_std = st.sidebar.selectbox("Tech Support", ["Yes", "No"])
add_on_security = st.sidebar.selectbox("Security Add-on", ["Yes", "No"])

# =========================
# 3) PREDICTION BUTTON
# =========================

if st.button("Predict Churn"):

    # =========================
    # CREATE RAW INPUT
    # =========================

    input_df = pd.DataFrame({
        "tenure_mo": [tenure_mo],
        "monthly_fee": [monthly_fee],
        "total_billed": [total_billed],
        "extra_data_fees_total": [extra_data_fees_total],
        "refunds_total": [refunds_total],
        "services_addon_count": [services_addon_count],
        "referrals_count": [referrals_count],
        "contract_term": [contract_term],
        "internet_tech": [internet_tech],
        "tech_support_std": [tech_support_std],
        "add_on_security": [add_on_security],
        "left_flag": ["No"]  # dummy required for pipeline
    })

    # =========================
    # APPLY SAME PIPELINE
    # =========================

    input_df = clean_data(input_df)
    input_df = add_features(input_df)

    # Remove target columns if created
    input_df = input_df.drop(columns=["left_flag_num", "left_flag"], errors="ignore")

    # =========================
    # ALIGN FEATURES WITH MODEL
    # =========================

    model_features = model.feature_names_in_

    for col in model_features:
        if col not in input_df.columns:
            input_df[col] = 0

    input_df = input_df[model_features]

    # =========================
    # PREDICTION
    # =========================

    prob = model.predict_proba(input_df)[0][1]

    THRESHOLD = 0.40
    risk = "High Risk" if prob >= THRESHOLD else "Low Risk"

    # =========================
    # SEGMENTATION LOGIC
    # =========================

    if extra_data_fees_total > 100:
        segment = "Bill-Shock Risk"

    elif tenure_mo <= 12 and services_addon_count <= 1:
        segment = "New & Under-Adopted"

    elif services_addon_count >= 4:
        segment = "High-Value"

    elif refunds_total > 0:
        segment = "Service Issue"

    else:
        segment = "Stable Core"

    # =========================
    # RECOMMENDATION
    # =========================

    if segment == "Bill-Shock Risk":
        action = "Offer billing review or discount"

    elif segment == "New & Under-Adopted":
        action = "Provide onboarding and engagement"

    elif segment == "High-Value":
        action = "Offer loyalty rewards and premium support"

    elif segment == "Service Issue":
        action = "Fix service and proactive outreach"

    else:
        action = "Monitor and upsell"

    # =========================
    # DISPLAY RESULTS
    # =========================

    st.subheader("📈 Prediction Results")

    st.metric("Churn Probability", f"{prob:.2%}")
    st.metric("Risk Level", risk)

    st.subheader("🧠 Customer Segment")
    st.success(segment)

    st.subheader("💡 Recommended Action")
    st.info(action)