"""Early-warning model: who will struggle later, judged only from the first k terms of study.

Outcome ("struggle") = the student withdrew, OR the credit-weighted GPA over all terms AFTER the first k terms is below
the probation line.  Features use only the first k terms, so nothing from the outcome period leaks in.
Scores for labelled students are out-of-fold (cross-validated) predictions; active students with unresolved outcomes are
scored by the final model.  A logistic regression is used for scoring because its drivers can be explained per student.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data_loader import Dataset

FEATURES = {
    "gpa_term1": "First-term GPA", "gpa_last_early": "GPA in the latest early term", "mean_early_gpa": "Mean early GPA",
    "gpa_trend": "GPA trend over early terms", "early_fails": "Failed courses (early)", "early_d_or_f": "D/F grades (early)",
    "early_repeats": "Repeated courses (early)", "avg_load": "Average credit load", "relative_perf": "Grade vs course average",
    "hs_score": "High-school score", "early_credits": "Credits attempted (early)",
}


def build(ds: Dataset, k: int = 2) -> pd.DataFrame:
    bl = ds.bylaws
    e = ds.enr[ds.enr["gp"].notna()].copy()
    cm = e.groupby("course_id")["gp"].mean()
    e["rel"] = e["gp"] - e["course_id"].map(cm)
    hs = ds.students.set_index("student_id")["high_school_score"]
    status = ds.students.set_index("student_id")["status"]
    rows = []
    for sid, g in e.groupby("student_id"):
        terms = sorted(g["term_order"].unique())
        if len(terms) < k:
            continue
        early_t, late_t = terms[:k], terms[k:]
        early, late = g[g["term_order"].isin(early_t)], g[g["term_order"].isin(late_t)]
        tg = early.groupby("term_order").apply(lambda x: (x["credits"] * x["gp"]).sum() / x["credits"].sum(),
                                               include_groups=False)
        st = status.get(sid, "Active")
        late_gpa = (late["credits"] * late["gp"]).sum() / late["credits"].sum() if len(late) else np.nan
        resolved = st in ("Withdrawn", "Graduated") or len(late_t) >= 2
        y = np.nan
        if resolved:
            y = float(st == "Withdrawn" or (not np.isnan(late_gpa) and late_gpa < bl.probation_gpa))
        rows.append(dict(student_id=sid, status=st, early_terms=k, outcome=y,
                         gpa_term1=tg.iloc[0], gpa_last_early=tg.iloc[-1], mean_early_gpa=tg.mean(),
                         gpa_trend=(tg.iloc[-1] - tg.iloc[0]) if k > 1 else 0.0,
                         early_fails=int((early["gp"] < bl.pass_points).sum()),
                         early_d_or_f=int((early["gp"] <= 1.0).sum()),
                         early_repeats=int((early["attempt_no"] > 1).sum()),
                         avg_load=early.groupby("term_order")["credits"].sum().mean(),
                         relative_perf=early["rel"].mean(), hs_score=hs.get(sid, np.nan),
                         early_credits=early["credits"].sum()))
    return pd.DataFrame(rows)


def run(ds: Dataset, k: int = 2, seed: int = 0) -> dict:
    d = build(ds, k)
    cols = list(FEATURES)
    lab = d[d["outcome"].notna()].reset_index(drop=True)
    y = lab["outcome"].astype(int).to_numpy()
    if len(lab) < 40 or y.sum() < 8:
        return dict(ok=False, message="Not enough resolved students to train an early-warning model.")
    lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                       LogisticRegression(C=0.7, class_weight="balanced", max_iter=1000))
    gb = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.06, max_iter=150, random_state=seed)
    # small feed-forward neural network (deep-learning comparison): 2 hidden layers, early stopping
    nn = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                       MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-2, early_stopping=True, max_iter=600, random_state=seed))
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    p_nn = cross_val_predict(nn, lab[cols], y, cv=cv, method="predict_proba")[:, 1]
    auc_nn = roc_auc_score(y, p_nn)
    p_lr = cross_val_predict(lr, lab[cols], y, cv=cv, method="predict_proba")[:, 1]
    p_gb = cross_val_predict(gb, lab[cols], y, cv=cv, method="predict_proba")[:, 1]
    auc_lr, auc_gb = roc_auc_score(y, p_lr), roc_auc_score(y, p_gb)
    fpr, tpr, _ = roc_curve(y, p_lr)
    # flagging the riskiest 20 %
    top = p_lr >= np.quantile(p_lr, 0.8)
    metrics = dict(n_labelled=len(lab), base_rate=float(y.mean()), auc=float(auc_lr), auc_gbm=float(auc_gb), auc_mlp=float(auc_nn),
                   flagged_share=0.2, precision_top20=float(y[top].mean()), recall_top20=float(y[top].sum() / y.sum()),
                   lift_top20=float(y[top].mean() / y.mean()), k=k)
    lr.fit(lab[cols], y)
    imp = pd.Series(lr[-1].coef_[0], index=[FEATURES[c] for c in cols]).sort_values()
    lab["risk"] = p_lr

    # scores for everyone: out-of-fold for labelled, final model for the rest
    rest = d[d["outcome"].isna()].copy()
    if len(rest):
        rest["risk"] = lr.predict_proba(rest[cols])[:, 1]
    allr = pd.concat([lab, rest], ignore_index=True)
    # per-student drivers from the logistic model
    Z = lr[:-1].transform(allr[cols])
    contrib = Z * lr[-1].coef_[0]
    names = [FEATURES[c] for c in cols]
    allr["main_drivers"] = [", ".join(names[j] for j in np.argsort(-row)[:3] if row[j] > 0.05) or "–" for row in contrib]
    allr["risk_band"] = pd.cut(allr["risk"], [-0.01, 0.35, 0.6, 1.01], labels=["Low", "Medium", "High"])
    return dict(ok=True, metrics=metrics, scores=allr, importance=imp, roc=(fpr, tpr), features=cols)
