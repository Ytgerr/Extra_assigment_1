from fastapi import FastAPI
import pandas as pd
import mlflow.sklearn
from pydantic import BaseModel
import joblib

MODEL_URI = "models/loan_rf_model.pkl"
ENCODER_URL = "models/ohe_encoder.pkl"
model = joblib.load(MODEL_URI)
encoder = joblib.load(ENCODER_URL)

app = FastAPI(title="Loan Approval API")

class LoanApplication(BaseModel):
    person_age: int
    person_gender: str
    person_education: str
    person_income: float
    person_emp_exp: float
    person_home_ownership: str
    loan_amnt: float
    loan_intent: str
    loan_int_rate: float
    loan_percent_income: float
    cb_person_cred_hist_length: float
    credit_score: float
    previous_loan_defaults_on_file: str
    
def preprocess_input(application: LoanApplication):
    df = pd.DataFrame([application.dict()])
    categorical_cols = [
        "person_gender", "person_education", "person_home_ownership", 
        "loan_intent", "previous_loan_defaults_on_file"
    ]

    numeric_cols = [
        "person_age", "person_income", "person_emp_exp", 
        "loan_amnt", "loan_int_rate", "loan_percent_income",
        "cb_person_cred_hist_length", "credit_score"
    ]
  
    encoded_cats = encoder.transform(df[categorical_cols])
    encoded_col_names = encoder.get_feature_names_out(categorical_cols)
    df_encoded = pd.DataFrame(encoded_cats, columns=encoded_col_names, index=df.index)

    df_final = pd.concat([df[numeric_cols], df_encoded], axis=1)
    return df_final

@app.post("/predict")
def predict(application: LoanApplication):

    data = preprocess_input(application)
    prediction = model.predict(data)[0]

    return {"prediction": int(prediction)}
