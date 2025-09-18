import streamlit as st
import pandas as pd
import requests

API_URL = "http://api:8000/predict"

st.title("Loan Approval Prediction App")
st.write("Enter applicant data:")

# Ввод пользователя только по колонкам из оригинального датасета
person_age = st.number_input("Applicant Age", min_value=0, step=1)
person_gender = st.selectbox("Gender", ["Male", "Female"])
person_education = st.selectbox("Education", ["Graduate", "Not Graduate"])
person_income = st.number_input("Applicant Income", min_value=0, step=100)
person_emp_exp = st.number_input("Employment Experience (years)", min_value=0, step=1)
person_home_ownership = st.selectbox("Home Ownership", ["RENT", "OWN", "MORTGAGE", "OTHER"])
loan_amnt = st.number_input("Loan Amount", min_value=0, step=10)
loan_intent = st.selectbox("Loan Intent", ["PERSONAL", "EDUCATION", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"])
loan_int_rate = st.number_input("Loan Interest Rate (%)", min_value=0.0, step=0.1)
loan_percent_income = st.number_input("Loan Percent of Income", min_value=0.0, step=0.1)
cb_person_cred_hist_length = st.number_input("Credit History Length", min_value=0, step=1)
credit_score = st.number_input("Credit Score", min_value=0, step=1)
previous_loan_defaults_on_file = st.selectbox("Previous Loan Defaults", ["Yes", "No"])

if st.button("Predict Loan Approval"):
    payload = {
        "person_age": person_age,
        "person_gender": person_gender,
        "person_education": person_education,
        "person_income": person_income,
        "person_emp_exp": person_emp_exp,
        "person_home_ownership": person_home_ownership,
        "loan_amnt": loan_amnt,
        "loan_intent": loan_intent,
        "loan_int_rate": loan_int_rate,
        "loan_percent_income": loan_percent_income,
        "cb_person_cred_hist_length": cb_person_cred_hist_length,
        "credit_score": credit_score,
        "previous_loan_defaults_on_file": previous_loan_defaults_on_file
    }

    try:
        response = requests.post(API_URL, json=payload)
        result = response.json()

        if result["prediction"] == 1:
            st.success("Loan Approved")
        else:
            st.error("Loan Rejected")
    except Exception as e:
        st.error(f"Error: {e}")
