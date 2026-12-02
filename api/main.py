import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from preprocess import MODEL_PATH

app = FastAPI(title="Customer Churn Prediction API")
model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


class Customer(BaseModel):
    gender: str = "Female"
    SeniorCitizen: str = "No"          # "Yes" / "No"
    Partner: str = "No"
    Dependents: str = "No"
    tenure: int = 5
    PhoneService: str = "Yes"
    MultipleLines: str = "No"
    InternetService: str = "Fiber optic"
    OnlineSecurity: str = "No"
    OnlineBackup: str = "No"
    DeviceProtection: str = "No"
    TechSupport: str = "No"
    StreamingTV: str = "No"
    StreamingMovies: str = "No"
    Contract: str = "Month-to-month"
    PaperlessBilling: str = "Yes"
    PaymentMethod: str = "Electronic check"
    MonthlyCharges: float = 80.0
    TotalCharges: float = 400.0


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict")
def predict(c: Customer):
    if model is None:
        raise HTTPException(503, "Model not found. Run: python src/train.py")
    p = float(model.predict_proba(pd.DataFrame([c.model_dump()]))[0, 1])
    risk = "High" if p >= 0.7 else "Medium" if p >= 0.4 else "Low"
    return {"churn_probability": round(p, 4), "churn_prediction": p >= 0.5, "risk_level": risk}
