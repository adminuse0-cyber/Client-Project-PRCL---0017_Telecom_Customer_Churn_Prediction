import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import date

st.set_page_config(page_title="Telecom Churn Predictor", page_icon="📱", layout="centered")

@st.cache_resource
def load_bundle():
    return joblib.load("churn_model.pkl")

bundle = load_bundle()
model = bundle["model"]
reference_date = pd.to_datetime(bundle["reference_date"])
states = bundle["states"]
partners = bundle["partners"]

st.title("📱 Telecom Customer Churn Prediction")
st.write("Customer details enter karein aur churn probability, risk score, aur retention action dekhein.")

with st.form("churn_form"):
    col1, col2 = st.columns(2)

    with col1:
        telecom_partner = st.selectbox("Telecom Partner", partners)
        gender = st.selectbox("Gender", ["M", "F"])
        age = st.number_input("Age", min_value=18, max_value=100, value=35)
        state = st.selectbox("State", states)
        reg_date = st.date_input("Date of Registration", value=date(2022, 1, 1))

    with col2:
        num_dependents = st.number_input("Number of Dependents", min_value=0, max_value=10, value=2)
        estimated_salary = st.number_input("Estimated Salary (₹)", min_value=10000, max_value=500000, value=85000, step=1000)
        calls_made = st.number_input("Calls Made", min_value=0, max_value=500, value=50)
        sms_sent = st.number_input("SMS Sent", min_value=0, max_value=500, value=25)
        data_used = st.number_input("Data Used (MB)", min_value=0, max_value=50000, value=5000, step=100)

    submitted = st.form_submit_button("Predict Churn Risk")

if submitted:
    reg_dt = pd.to_datetime(reg_date)
    tenure_days = max((reference_date - reg_dt).days, 0)
    tenure_months = round(tenure_days / 30.44, 2)

    input_df = pd.DataFrame([{
        "telecom_partner": telecom_partner,
        "gender": gender,
        "age": age,
        "state": state,
        "num_dependents": num_dependents,
        "estimated_salary": estimated_salary,
        "calls_made": calls_made,
        "sms_sent": sms_sent,
        "data_used": data_used,
        "tenure_days": tenure_days,
        "tenure_months": tenure_months,
        "reg_year": reg_dt.year,
        "reg_month": reg_dt.month,
        "has_negative_usage": 0,
        "total_interactions": calls_made + sms_sent,
        "data_per_call": data_used / (calls_made + 1),
        "salary_per_dependent": estimated_salary / (num_dependents + 1),
        "calls_per_month": calls_made / (tenure_months + 1),
        "data_per_month": data_used / (tenure_months + 1),
    }])

    prob = model.predict_proba(input_df)[0][1]
    pred = model.predict(input_df)[0]
    risk_score = round(prob * 100, 2)
    churn_flag = "YES (1)" if pred == 1 else "NO (0)"

    if risk_score >= 70:
        tier = "High Risk"
        action = "Immediate Priority: Personal retention call + tailored discount/data bonus"
    elif risk_score >= 40:
        tier = "Medium Risk"
        action = "Proactive Outreach: Automated loyalty offer / plan optimization SMS"
    else:
        tier = "Low Risk"
        action = "Standard Engagement: Regular newsletter & periodic satisfaction check"

    st.subheader("Prediction Result")
    m1, m2, m3 = st.columns(3)
    m1.metric("Churn Probability", f"{prob:.2%}")
    m2.metric("Risk Score", f"{risk_score} / 100")
    m3.metric("CHURN-FLAG", churn_flag)

    if tier == "High Risk":
        st.error(f"**Risk Tier:** {tier} — {action}")
    elif tier == "Medium Risk":
        st.warning(f"**Risk Tier:** {tier} — {action}")
    else:
        st.success(f"**Risk Tier:** {tier} — {action}")