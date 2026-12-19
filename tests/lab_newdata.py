"""Robustness check: unseen tables with different shapes/types (not used during development)."""
import io, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from qa_system.lab import profile as PF, clean as CL, ml, eda, samples as SP

rng = np.random.default_rng(3)
n = 400
# 1. house prices (regression), Excel, dates, currency text, Arabic-ish headers with spaces
d1 = pd.DataFrame({"Sale Date": pd.date_range("2022-01-01", periods=n, freq="D").strftime("%d/%m/%Y"),
                   "Area m2": rng.integers(50, 300, n), "Rooms": rng.integers(1, 7, n),
                   "District": rng.choice(["Nasr City", "nasr city ", "Maadi", "Zayed"], n),
                   "Age": rng.integers(0, 40, n).astype(float)})
d1["Price EGP"] = (d1["Area m2"] * 12000 + d1["Rooms"] * 50000 - d1["Age"] * 8000 + rng.normal(0, 150000, n)).round()
d1["Price EGP"] = d1["Price EGP"].map(lambda v: f"{v:,.0f} EGP")
d1.loc[rng.choice(n, 30, replace=False), "Age"] = np.nan
buf = io.BytesIO(); d1.to_excel(buf, index=False)
# 2. all-categorical survey, semicolon CSV, cp1256 encoding
d2 = pd.DataFrame({"gender": rng.choice(["M", "F"], n), "city": rng.choice(list("ABCD"), n),
                   "satisfied": rng.choice(["yes", "no"], n, p=[.7, .3]), "plan": rng.choice(["x", "y", "z"], n)})
csv2 = d2.to_csv(index=False, sep=";").encode("cp1256")
# 3. wide numeric with an ID and constant, multiclass
w = SP.sklearn_sample("Wine (classification)"); w["id"] = range(len(w)); w["const"] = 1
# 4. degenerate
bad = [(b"", "e.csv"), (b"a,b\n1,2\n", "tiny.csv"), (b"x", "f.pdf")]

cfg = dict(scaler="StandardScaler", encoding="onehot", impute_num="median", engineer=dict(log_skewed=True), select_k=0)
for name, raw_b, target, task in [("houses.xlsx", buf.getvalue(), "Price EGP", "regression"),
                                  ("survey.csv", csv2, "satisfied", "classification"),
                                  ("wine.csv", w.to_csv(index=False).encode(), "target", "classification")]:
    df, info = PF.load_table(raw_b, name)
    steps = CL.recommend(df); cl, log = CL.apply_steps(df, steps)
    errs = [r["error"] for r in log if r["error"]]
    q = PF.quality_report(cl)
    tt = PF.infer_kind(cl[target]); 
    out = ml.train_compare(cl, target, task, ["Logistic Regression" if task == "classification" else "Linear Regression", "Random Forest", "Gradient Boosting"], cfg, cv=3)
    out = ml.build_ensembles(out)
    print(f"{name}: {df.shape}->{cl.shape} kinds={set(PF.kinds(cl).values())} step errors={errs} issues_left={len(q)}")
    print("   best:", out["results"].iloc[0]["Model"], round(out["results"].iloc[0][out["key"]], 3), "| insights:", len(eda.auto_insights(cl, target)))
for b, nm in bad:
    try: PF.load_table(b, nm); print(nm, "NO ERROR?")
    except PF.LabError as e: print(nm, "->", e)
