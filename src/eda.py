"""Quick EDA plots -> reports/eda_*.png"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from preprocess import DATA_PATH, REPORTS, add_features, clean

df = pd.read_csv(DATA_PATH)
df["Churn"] = (df["Churn"].str.strip() == "Yes").astype(int)
d = add_features(clean(df)); d["Churn"] = df["Churn"]
print(d.describe(include="all").T.head(25))
print("\nChurn rate:", d["Churn"].mean().round(3))
REPORTS.mkdir(exist_ok=True)

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
d.groupby("Contract")["Churn"].mean().plot.bar(ax=ax[0], title="Churn rate by contract")
d.groupby("tenure_group")["Churn"].mean().plot.bar(ax=ax[1], title="Churn rate by tenure group")
d.groupby("InternetService")["Churn"].mean().plot.bar(ax=ax[2], title="Churn rate by internet service")
plt.tight_layout(); plt.savefig(REPORTS / "eda_churn_rates.png", dpi=130)
print("Saved reports/eda_churn_rates.png")
