# Customer Churn Prediction Intelligence Platform

End-to-end churn prediction: EDA, cleaning, feature engineering, model comparison with cross-validation, SHAP explainability, SQL insights, FastAPI endpoint and a Streamlit dashboard.

## Dataset
Download **Telco Customer Churn** from Kaggle (`WA_Fn-UseC_-Telco-Customer-Churn.csv`) and save it as `data/telco_churn.csv`.
No internet or Kaggle yet? `python scripts/make_sample_data.py` creates a *synthetic* file with the same columns so you can test the pipeline. Never report metrics from synthetic data.

## Setup
```bash
python -m venv venv
venv\Scripts\activate            # Windows (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
```

## Run
```bash
python src/eda.py        # EDA plots  -> reports/
python src/train.py      # compare LR / RF / XGBoost, save best model, write reports/metrics.md
python src/explain.py    # SHAP plots -> reports/
python src/db.py         # SQL business insights (SQLite)
streamlit run app.py     # dashboard
uvicorn api.main:app --reload   # API docs at http://127.0.0.1:8000/docs
```

## Pipeline
1. **Cleaning:** blank `TotalCharges` to numeric, missing values filled, whitespace stripped.
2. **Features:** `num_services`, `avg_monthly_spend`, `tenure_group`, one-hot encoding, scaling.
3. **Models:** Logistic Regression, Random Forest, XGBoost (tuned with RandomizedSearchCV). Best model is chosen by cross-validated ROC-AUC, then reported on a held-out 20% test set.
4. **Explainability:** SHAP summary and bar plots.
5. **Serving:** `POST /predict` and a Streamlit app.

## Results
Paste the table from `reports/metrics.md` here after running on the real dataset.

## Example API call
```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"tenure\": 3, \"Contract\": \"Month-to-month\", \"MonthlyCharges\": 85}"
```
