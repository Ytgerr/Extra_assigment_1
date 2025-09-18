import streamlit as st
import pandas as pd
import requests

API_URL = "http://localhost:8000/predict"

st.title("Loan Approval Prediction App")
st.write("Write data:")

# Форма
gender = st.selectbox("Gender", ["Male", "Female"])
married = st.selectbox("Married", ["Yes", "No"])
dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
education = st.selectbox("Education", ["Graduate", "Not Graduate"])
self_employed = st.selectbox("Self Employed", ["Yes", "No"])
applicant_income = st.number_input("Applicant Income", min_value=0, step=100)
coapplicant_income = st.number_input("Coapplicant Income", min_value=0, step=100)
loan_amount = st.number_input("Loan Amount", min_value=0, step=10)
loan_amount_term = st.number_input("Loan Amount Term (in days)", min_value=0, step=10)
credit_history = st.selectbox("Credit History", [1.0, 0.0])
property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

# Кнопка
if st.button(" Predict Loan Approval"):
    payload = {
        "Gender": gender,
        "Married": married,
        "Dependents": dependents,
        "Education": education,
        "Self_Employed": self_employed,
        "ApplicantIncome": applicant_income,
        "CoapplicantIncome": coapplicant_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": loan_amount_term,
        "Credit_History": credit_history,
        "Property_Area": property_area,
    }

    try:
        response = requests.post(API_URL, json=payload)
        result = response.json()

        if result["prediction"] == 1:
            st.success("Loan Approved")
        else:
            st.error("Loan Rejected")
    except Exception as e:
        st.error(f"error: {e}")
