import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import joblib
import pandas as pd
import streamlit as st

from db import QUERIES, run
from preprocess import DATA_PATH, MODEL_PATH, OPTIONS, REPORTS

st.set_page_config(page_title="Churn Intelligence", page_icon="📉", layout="wide")
st.title("📉 Customer Churn Prediction Intelligence Platform")

tab1, tab2, tab3 = st.tabs(["Predict churn risk", "Business insights (SQL)", "Model explainability"])


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


with tab1:
    if not MODEL_PATH.exists():
        st.error("Model not found. Run `python src/train.py` first.")
    else:
        model = load_model()
        c = st.columns(3)
        row = {}
        for i, (field, opts) in enumerate(OPTIONS.items()):
            row[field] = c[i % 3].selectbox(field, opts)
        row["tenure"] = c[0].number_input("tenure (months)", 0, 100, 12)
        row["MonthlyCharges"] = c[1].number_input("MonthlyCharges", 0.0, 200.0, 70.0)
        row["TotalCharges"] = c[2].number_input("TotalCharges", 0.0, 10000.0, 840.0)
        if st.button("Predict", type="primary"):
            p = float(model.predict_proba(pd.DataFrame([row]))[0, 1])
            level = "High" if p >= 0.7 else "Medium" if p >= 0.4 else "Low"
            st.metric("Churn probability", f"{p:.1%}", level + " risk")
            st.progress(min(p, 1.0))

with tab2:
    if not DATA_PATH.exists():
        st.warning("Dataset not found in data/telco_churn.csv")
    else:
        for name in QUERIES:
            st.subheader(name)
            st.dataframe(run(name), use_container_width=True, hide_index=True)

with tab3:
    for img in ["shap_summary.png", "shap_bar.png", "eda_churn_rates.png"]:
        if (REPORTS / img).exists():
            st.image(str(REPORTS / img), caption=img)
    if (REPORTS / "metrics.md").exists():
        st.markdown((REPORTS / "metrics.md").read_text())
    else:
        st.info("Run `python src/train.py` and `python src/explain.py` to generate reports.")
