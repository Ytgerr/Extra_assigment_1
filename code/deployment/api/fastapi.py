from fastapi import FastAPI
import pandas as pd
import mlflow.sklearn
from pydantic import BaseModel

MODEL_URI = "models:/Loan_RF_Model/Production"
model = mlflow.sklearn.load_model(MODEL_URI)

app = FastAPI(title="Loan Approval API")

class LoanApplication(BaseModel):
    Gender: str
    Married: str
    Dependents: str
    Education: str
    Self_Employed: str
    ApplicantIncome: float
    CoapplicantIncome: float
    LoanAmount: float
    Loan_Amount_Term: float
    Credit_History: float
    Property_Area: str

@app.post("/predict")
def predict(application: LoanApplication):
    data = pd.DataFrame([application.dict()])

    prediction = model.predict(data)[0]

    return {"prediction": int(prediction)}
