"""Data cleaning, feature engineering and the sklearn preprocessing pipeline."""
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "telco_churn.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
REPORTS = ROOT / "reports"

YN = ["Yes", "No"]
YNI = ["No internet service", "No", "Yes"]
OPTIONS = {  # allowed values for categorical inputs (used by the API and the app)
    "gender": ["Female", "Male"], "SeniorCitizen": ["No", "Yes"], "Partner": YN, "Dependents": YN,
    "PhoneService": YN, "MultipleLines": ["No phone service", "No", "Yes"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": YNI, "OnlineBackup": YNI, "DeviceProtection": YNI,
    "TechSupport": YNI, "StreamingTV": YNI, "StreamingMovies": YNI,
    "Contract": ["Month-to-month", "One year", "Two year"], "PaperlessBilling": YN,
    "PaymentMethod": ["Electronic check", "Mailed check",
                      "Bank transfer (automatic)", "Credit card (automatic)"],
}
SERVICES = ["PhoneService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
            "TechSupport", "StreamingTV", "StreamingMovies"]
NUM = ["tenure", "MonthlyCharges", "TotalCharges", "avg_monthly_spend", "num_services"]
CAT = list(OPTIONS) + ["tenure_group"]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.drop(columns=["customerID", "Churn"], errors="ignore")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")   # blanks -> NaN
    if pd.api.types.is_numeric_dtype(df["SeniorCitizen"]):
        df["SeniorCitizen"] = df["SeniorCitizen"].astype(int).map({0: "No", 1: "Yes"})
    for col in df.select_dtypes("object"):
        df[col] = df[col].str.strip()
    # missing TotalCharges only happens for brand new customers (tenure 0)
    df["TotalCharges"] = df["TotalCharges"].fillna(df["MonthlyCharges"] * df["tenure"])
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["num_services"] = (df[SERVICES] == "Yes").sum(axis=1)
    df["avg_monthly_spend"] = df["TotalCharges"] / df["tenure"].clip(lower=1)
    df["tenure_group"] = pd.cut(df["tenure"], [-1, 12, 24, 48, 100],
                                labels=["0-12m", "13-24m", "25-48m", "49m+"]).astype(str)
    return df


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Raw customer rows -> cleaned rows with engineered features."""
    return add_features(clean(df))


def build_preprocessor() -> ColumnTransformer:
    num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer([("num", num, NUM), ("cat", cat, CAT)])


def load_xy(path=DATA_PATH):
    df = pd.read_csv(path)
    y = (df["Churn"].str.strip() == "Yes").astype(int)
    return df.drop(columns=["Churn"]), y
