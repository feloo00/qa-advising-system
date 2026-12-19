"""Built-in example tables (no download needed) for trying the Data Lab."""
from __future__ import annotations

import numpy as np
import pandas as pd


def sklearn_sample(name: str) -> pd.DataFrame:
    from sklearn import datasets as d
    loader = {"Wine (classification)": d.load_wine, "Breast cancer (classification)": d.load_breast_cancer,
              "Iris (classification / clustering)": d.load_iris, "Diabetes (regression)": d.load_diabetes}[name]
    b = loader(as_frame=True)
    df = b.frame.copy()
    if hasattr(b, "target_names") and df["target"].dtype.kind in "iu" and name != "Diabetes (regression)":
        df["target"] = df["target"].map(dict(enumerate(b.target_names)))
    return df


def messy_demo(n: int = 700, seed: int = 7) -> pd.DataFrame:
    """Customer-churn style table with deliberate problems: missing values, duplicates, outliers,
    inconsistent categories, numbers stored as text, a constant column and an ID column."""
    rng = np.random.default_rng(seed)
    city = rng.choice(["Cairo", "Giza", "Alexandria", "Mansoura"], n, p=[0.4, 0.25, 0.25, 0.1])
    tenure = rng.integers(1, 72, n)
    plan = rng.choice(["Basic", "Standard", "Premium"], n, p=[0.45, 0.35, 0.2])
    monthly = np.round(np.where(plan == "Basic", 200, np.where(plan == "Standard", 350, 600)) + rng.normal(0, 30, n), 1)
    support = rng.poisson(2.2, n)
    usage = np.round(rng.gamma(3, 40, n), 1)
    logit = -1.0 + 0.55 * support - 0.035 * tenure + 0.002 * (monthly - 300) + (plan == "Basic") * 0.4
    churn = np.where(rng.random(n) < 1 / (1 + np.exp(-logit)), "Yes", "No")
    df = pd.DataFrame({"customer_id": np.arange(1001, 1001 + n), "city": city, "plan": plan, "tenure_months": tenure,
                       "monthly_fee": monthly, "support_calls": support, "data_usage_gb": usage,
                       "country": "Egypt", "churn": churn})
    df["city"] = [c.lower() + " " if r < 0.08 else (c.upper() if r > 0.95 else c) for c, r in zip(df["city"], rng.random(n))]
    df["monthly_fee"] = df["monthly_fee"].map(lambda v: f"{v:,.1f}")                       # numbers stored as text
    df.loc[rng.choice(n, 40, replace=False), "data_usage_gb"] = np.nan
    df.loc[rng.choice(n, 25, replace=False), "plan"] = np.nan
    df.loc[rng.choice(n, 30, replace=False), "tenure_months"] = np.nan
    df.loc[rng.choice(n, 6, replace=False), "data_usage_gb"] = [900, 1200, 850, 2000, 999, 1500]   # outliers
    df.loc[rng.choice(n, 4, replace=False), "support_calls"] = [40, 55, 35, 60]
    return pd.concat([df, df.sample(25, random_state=1)], ignore_index=True)


def qa_students(ds) -> pd.DataFrame:
    """Student-level table from the QA system data (for the Data Lab to model: status, standing...)."""
    from .. import analytics as A
    s = A.student_summary(ds)
    keep = ["cohort_year", "high_school_score", "gpa", "earned_credits", "open_failures", "terms_enrolled", "repeats",
            "standing", "status"]
    out = s[keep].copy()
    out["cohort_year"] = out["cohort_year"].astype("Int64").astype(float)
    return out
