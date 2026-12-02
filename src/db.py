"""Load the CSV into SQLite and run business-insight SQL queries."""
import sqlite3

import pandas as pd

from preprocess import DATA_PATH, ROOT

DB_PATH = ROOT / "data" / "churn.db"

QUERIES = {
    "Churn rate by contract": """
        SELECT Contract, COUNT(*) AS customers,
               ROUND(100.0 * SUM(Churn = 'Yes') / COUNT(*), 1) AS churn_pct
        FROM customers GROUP BY Contract ORDER BY churn_pct DESC""",
    "Churn rate by internet service": """
        SELECT InternetService, COUNT(*) AS customers,
               ROUND(100.0 * SUM(Churn = 'Yes') / COUNT(*), 1) AS churn_pct
        FROM customers GROUP BY InternetService ORDER BY churn_pct DESC""",
    "Monthly revenue lost to churn by payment method": """
        SELECT PaymentMethod, ROUND(SUM(MonthlyCharges), 0) AS monthly_revenue_lost
        FROM customers WHERE Churn = 'Yes' GROUP BY PaymentMethod ORDER BY 2 DESC""",
}


def build_db():
    df = pd.read_csv(DATA_PATH)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    con = sqlite3.connect(DB_PATH)
    df.to_sql("customers", con, if_exists="replace", index=False)
    return con


def run(name):
    con = build_db()
    try:
        return pd.read_sql_query(QUERIES[name], con)
    finally:
        con.close()


if __name__ == "__main__":
    for name in QUERIES:
        print(f"\n== {name} ==\n{run(name).to_string(index=False)}")
