"""Creates a SYNTHETIC dataset with the same columns as the Kaggle Telco Churn data,
so you can test the pipeline immediately. For real results download the real dataset
(see README) and save it as data/telco_churn.csv."""
import numpy as np, pandas as pd
from pathlib import Path

rng = np.random.default_rng(42)
n = 7043
c = lambda opts, p=None: rng.choice(opts, n, p=p)

tenure = rng.integers(0, 73, n)
contract = c(["Month-to-month", "One year", "Two year"], [.55, .21, .24])
internet = c(["DSL", "Fiber optic", "No"], [.34, .44, .22])
phone = c(["Yes", "No"], [.9, .1])
df = pd.DataFrame({
    "customerID": [f"C{i:05d}" for i in range(n)],
    "gender": c(["Female", "Male"]), "SeniorCitizen": rng.choice([0, 1], n, p=[.84, .16]),
    "Partner": c(["Yes", "No"]), "Dependents": c(["Yes", "No"], [.3, .7]),
    "tenure": tenure, "PhoneService": phone,
})
df["MultipleLines"] = np.where(phone == "No", "No phone service", c(["Yes", "No"]))
df["InternetService"] = internet
for col in ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]:
    df[col] = np.where(internet == "No", "No internet service", c(["Yes", "No"]))
df["Contract"] = contract
df["PaperlessBilling"] = c(["Yes", "No"], [.6, .4])
df["PaymentMethod"] = c(["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"], [.34, .23, .22, .21])

monthly = 20 + np.select([internet == "DSL", internet == "Fiber optic"], [25, 50], 0)
monthly = monthly + 5 * (df[["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]] == "Yes").sum(axis=1)
df["MonthlyCharges"] = (monthly + rng.normal(0, 3, n)).round(2)
total = (df["MonthlyCharges"] * tenure * rng.uniform(.95, 1.05, n)).round(2)
df["TotalCharges"] = total.astype(str)
df.loc[tenure == 0, "TotalCharges"] = " "          # blank values exist in the real dataset

logit = (-1.0 + 1.3 * (contract == "Month-to-month") - 0.03 * tenure + 0.8 * (internet == "Fiber optic")
         + 0.5 * (df["PaymentMethod"] == "Electronic check") + 0.3 * (df["PaperlessBilling"] == "Yes")
         - 0.6 * (df["TechSupport"] == "Yes") - 0.5 * (df["OnlineSecurity"] == "Yes")
         + 0.4 * df["SeniorCitizen"] + 0.012 * (df["MonthlyCharges"] - 65))
df["Churn"] = np.where(rng.random(n) < 1 / (1 + np.exp(-logit)), "Yes", "No")

out = Path(__file__).resolve().parent.parent / "data" / "telco_churn.csv"
df.to_csv(out, index=False)
print("Saved", out, "| churn rate:", (df.Churn == "Yes").mean().round(3))
