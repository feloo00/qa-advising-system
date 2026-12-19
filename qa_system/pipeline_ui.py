"""'Data Pipeline' page: the full data-science process on the college data, step by step, with visuals before and after.

raw export (dirty) -> quality inspection -> cleaning (nulls, duplicates, labels, impossible values) -> exploration ->
preparation (feature engineering, scaling, encoding, selection) -> modelling (mining + ML + deep learning).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from . import analytics as A
from . import earlywarning as EW
from .lab import profile as PF

ITEMS = ["q_teaching", "q_materials", "q_assessment", "q_workload", "q_overall"]


@st.cache_data(show_spinner="Training the early-warning models…")
def _ew(_ds, key, k):
    return EW.run(_ds, k)


def _typed_raw(ds):
    """Raw tables from disk with blanks as NaN and numeric columns parsed, for inspection only."""
    out = {}
    for name, df in ds.raw.items():
        d = df.replace({"": np.nan})
        for c in ("high_school_score", "cohort_year", *ITEMS):
            if c in d:
                d[c] = pd.to_numeric(d[c], errors="coerce")
        out[name] = d
    return out


def _missing_bar(frames: dict, title: str):
    rows = [dict(table=t, column=c, missing=int(d[c].isna().sum()), pct=100 * d[c].isna().mean())
            for t, d in frames.items() for c in d.columns if d[c].isna().any()]
    if not rows:
        st.success(f"{title}: no missing values.")
        return
    r = pd.DataFrame(rows).assign(label=lambda x: x.table + "." + x.column)
    fig = px.bar(r.sort_values("pct"), x="pct", y="label", orientation="h", color="table", title=title,
                 labels={"pct": "% missing", "label": ""})
    fig.update_layout(height=60 + 30 * len(r), margin=dict(l=0, r=0, t=40, b=0))
    st.plotly_chart(fig, width="stretch")


def _distributions(students, surveys, status_col, tag, key):
    a, b, c = st.columns(3)
    fig = px.box(students, y="high_school_score", points="outliers", title=f"High-school score ({tag})")
    fig.update_layout(height=320, margin=dict(t=40, b=0))
    a.plotly_chart(fig, width="stretch", key=f"{key}_hs")
    vals = surveys["q_overall"].value_counts().sort_index().rename_axis("rating").reset_index(name="count")
    fig = px.bar(vals, x="rating", y="count", title=f"Overall rating values ({tag})")
    fig.update_xaxes(type="category")
    fig.update_layout(height=320, margin=dict(t=40, b=0))
    b.plotly_chart(fig, width="stretch", key=f"{key}_sv")
    vc = students[status_col].fillna("(missing)").value_counts().rename_axis("status").reset_index(name="count")
    fig = px.bar(vc, x="status", y="count", title=f"Student status labels ({tag})")
    fig.update_layout(height=320, margin=dict(t=40, b=0))
    c.plotly_chart(fig, width="stretch", key=f"{key}_st")


def _features(ds):
    s = A.student_summary(ds)
    keep = s[["student_id", "cohort_year", "high_school_score", "gpa", "earned_credits", "open_failures", "terms_enrolled",
              "repeats", "standing", "status"]].copy()
    keep["cohort_year"] = keep["cohort_year"].astype(float)
    keep["credits_per_term"] = keep["earned_credits"] / keep["terms_enrolled"].replace(0, np.nan)
    keep["fail_rate"] = keep["open_failures"] / keep["terms_enrolled"].replace(0, np.nan)
    keep["repeat_flag"] = (keep["repeats"] > 0).astype(int)
    return keep


def render(ds):
    st.title("🔬 Data Pipeline")
    st.caption("The whole process, in order: the raw export is **not clean** - it is inspected, cleaned, explored, prepared "
               "(feature engineering, scaling, encoding) and only then modelled. Every step shows before/after visuals.")
    raw = _typed_raw(ds)
    t = st.tabs(["1 · Raw data", "2 · Cleaning", "3 · Exploration", "4 · Preparation", "5 · Modelling"])

    # ------------------------------------------------------------------ 1 raw
    with t[0]:
        st.markdown("What the college export looks like **before** anything is fixed.")
        c = st.columns(3)
        for col, (name, d) in zip(c, raw.items()):
            dup = int(ds.raw[name].duplicated().sum())
            col.metric(name.capitalize(), f"{len(d):,} rows", f"{dup} exact duplicates", delta_color="inverse")
        _missing_bar(raw, "Missing values in the raw tables")
        _distributions(raw["students"], raw["surveys"], "status", "raw", "raw")
        st.caption("Impossible scores (0, 999, negatives), ratings outside 1-5 (0, 7, 99) and the same status written in several "
                   "ways are visible here and would corrupt averages, GPA features and models if left in.")
        st.markdown("**Automatic data-quality report - raw tables**")
        for name, d in raw.items():
            with st.expander(f"{name} ({len(d):,} rows)"):
                q = PF.quality_report(d.drop(columns=[c for c in d.columns if c in ("comment", "survey_id")], errors="ignore"))
                st.dataframe(q, width="stretch", hide_index=True) if len(q) else st.success("No issues.")

    # ------------------------------------------------------------------ 2 cleaning
    with t[1]:
        log = pd.DataFrame(ds.cleaning)
        if log.empty:
            st.success("The loaded data needed no cleaning.")
        else:
            st.markdown("**What was done to the raw data (applied automatically at load time, on any dataset)**")
            st.dataframe(log, width="stretch", hide_index=True)
            m = st.columns(4)
            raw_rows = sum(len(d) for d in raw.values())
            clean_rows = len(ds.students) + len(ds.enr) + len(ds.surveys)
            m[0].metric("Rows before → after", f"{raw_rows:,} → {clean_rows:,}")
            m[1].metric("Duplicates removed", int(log[log["issue"].str.contains("Duplicate")]["affected"].sum()))
            m[2].metric("Missing / invalid cells repaired", int(log[log["issue"].str.contains("issing|mpossible|outside")]["affected"].sum()))
            m[3].metric("Labels standardised", int(log[log["issue"].str.contains("nconsistent|different formats")]["affected"].sum()))
            st.markdown("**Why these strategies**")
            st.markdown(
                "- **Duplicates** are exact repeats of a record, so keeping them would double-count grades and ratings: dropped.\n"
                "- **Impossible values** (score 999, rating 7) are data-entry errors, not outliers to keep: turned into missing, then imputed.\n"
                "- **Numeric nulls** are imputed with the **median of the most specific group** (cohort for scores; course + term for ratings): "
                "robust to outliers and closer to the truth than the global mean.\n"
                "- **Missing instructor** is filled with the usual instructor of that course in that term; a GPA is never imputed.\n"
                "- **Labels** (case, spaces, term formats) are standardised so 'Fall 2022', 'fall-2022' and 'FALL 2022' are one category.")
        st.markdown("**After cleaning**")
        _missing_bar({"students": ds.students, "enrollments": ds.enr[["student_id", "course_id", "term", "grade", "instructor_id"]],
                      "surveys": ds.surveys[["course_id", "term", *ITEMS]]}, "Missing values after cleaning")
        _distributions(ds.students, ds.surveys, "status", "clean", "cl")

    # ------------------------------------------------------------------ 3 exploration
    with t[2]:
        enr = ds.enr[ds.enr["gp"].notna()]
        a, b = st.columns(2)
        order = enr.groupby("grade")["gp"].first().sort_values(ascending=False).index
        gd = enr["grade"].value_counts().reindex(order)
        fig = px.bar(gd.rename_axis("grade").reset_index(name="count"), x="grade", y="count", title="Distribution of grades")
        a.plotly_chart(fig.update_layout(height=330), width="stretch")
        summ = A.student_summary(ds)
        fig = px.box(summ, x="cohort_year", y="gpa", points=False, title="Cumulative GPA by entry cohort")
        b.plotly_chart(fig.update_layout(height=330), width="stretch")
        c, d = st.columns(2)
        pr = enr.groupby("level")["passed"].mean().mul(100).rename_axis("course level").reset_index(name="pass rate %")
        c.plotly_chart(px.bar(pr, x="course level", y="pass rate %", title="Pass rate by course level").update_layout(height=330), width="stretch")
        d.plotly_chart(px.scatter(summ, x="high_school_score", y="gpa", opacity=0.45, trendline="ols" if len(summ) < 5000 else None,
                                  title="High-school score vs GPA").update_layout(height=330), width="stretch")
        r = summ[["high_school_score", "gpa"]].corr().iloc[0, 1]
        st.info(f"Students with a higher high-school score tend to have a higher GPA (r = {r:.2f}). Courses at higher levels are "
                "passed less often. These relationships are what the advisor model learns from.")

    # ------------------------------------------------------------------ 4 preparation
    with t[3]:
        feats = _features(ds)
        nums = ["high_school_score", "gpa", "earned_credits", "open_failures", "terms_enrolled", "repeats", "credits_per_term", "fail_rate"]
        st.markdown("**Feature engineering** - new columns computed from the cleaned tables: "
                    "`credits_per_term` (workload speed), `fail_rate` (open failures per term), `repeat_flag` (any repeated course). "
                    "The early-warning model adds term-1 GPA, GPA trend, relative performance vs the course average, etc.")
        c1, c2 = st.columns(2)
        scaler_name = c1.selectbox("Scaling method", ["StandardScaler", "MinMaxScaler", "RobustScaler"])
        col = c2.selectbox("Feature to inspect", nums, index=2)
        sc = {"StandardScaler": StandardScaler, "MinMaxScaler": MinMaxScaler, "RobustScaler": RobustScaler}[scaler_name]()
        X = feats[nums].fillna(feats[nums].median())
        Z = pd.DataFrame(sc.fit_transform(X), columns=nums)
        a, b = st.columns(2)
        a.plotly_chart(px.histogram(X, x=col, nbins=30, title=f"{col} - before scaling").update_layout(height=300), width="stretch")
        b.plotly_chart(px.histogram(Z, x=col, nbins=30, title=f"{col} - after {scaler_name}").update_layout(height=300), width="stretch")
        st.caption({"StandardScaler": "Mean 0 and standard deviation 1: needed by logistic regression and the neural network.",
                    "MinMaxScaler": "Squeezes into 0-1; sensitive to outliers.",
                    "RobustScaler": "Uses median and IQR; best when outliers remain."}[scaler_name])
        stats = pd.DataFrame({"mean before": X.mean(), "std before": X.std(), "mean after": Z.mean(), "std after": Z.std()}).round(3)
        st.dataframe(stats, width="stretch")
        st.markdown("**Encoding categorical columns** (one-hot): `standing` and `status` become 0/1 columns")
        enc = pd.get_dummies(feats[["standing", "status"]], dtype=int)
        st.dataframe(pd.concat([feats[["standing", "status"]].head(6).reset_index(drop=True), enc.head(6).reset_index(drop=True)], axis=1),
                     width="stretch", hide_index=True)
        st.markdown("**Correlation before and after preparation** (scaling does not change correlation; "
                    "that is why we also look at feature relevance below)")
        a, b = st.columns(2)
        a.plotly_chart(px.imshow(X.corr(), zmin=-1, zmax=1, color_continuous_scale="RdBu_r", text_auto=".1f",
                                 title="Correlation - raw features").update_layout(height=420), width="stretch")
        full = pd.concat([Z, enc.reset_index(drop=True)], axis=1)
        b.plotly_chart(px.imshow(full.corr(), zmin=-1, zmax=1, color_continuous_scale="RdBu_r", title="Correlation - scaled + encoded").update_layout(height=420),
                       width="stretch")
        st.markdown("**Feature selection** - which features carry information about *who graduates / withdraws* (mutual information)")
        lab = feats[feats["status"].isin(["Graduated", "Withdrawn"])]
        if len(lab) > 30 and lab["status"].nunique() == 2:
            y = (lab["status"] == "Withdrawn").astype(int)
            Xl = lab[nums].fillna(lab[nums].median())
            mi = pd.Series(mutual_info_classif(Xl, y, random_state=0), index=nums).sort_values()
            st.plotly_chart(px.bar(mi, orientation="h", labels={"value": "mutual information", "index": ""},
                                   title="Relevance to withdrawal").update_layout(height=340, showlegend=False), width="stretch")
            st.caption("Note: GPA-derived features are strongly related to the outcome by construction; the early-warning model "
                       "therefore uses only the first terms of study to avoid leakage.")
        else:
            st.info("Not enough students with a final outcome to rank features.")
        st.markdown("**Outliers** - extreme values are kept (they are real students) but scaling with the RobustScaler reduces their influence.")

    # ------------------------------------------------------------------ 5 modelling
    with t[4]:
        st.markdown("**Which algorithm for which question** - chosen by the nature of each problem, not by habit:")
        st.dataframe(pd.DataFrame([
            ("Group students by performance profile", "Data mining (unsupervised)", "K-means (+ silhouette)"),
            ("Find risky course combinations / orders", "Data mining", "Association rules (lift, z-test), Welch t-test + FDR, Apriori"),
            ("Predict a student's grade in a course", "Machine learning (regression)", "Gradient boosting regressor vs baseline"),
            ("Choose the best set of courses", "Optimisation", "Exact 0/1 knapsack + Dinkelbach (MILP with a timetable)"),
            ("Warn about students likely to struggle", "ML + deep learning (classification)", "Logistic regression, Gradient boosting, **Neural network (MLP)**"),
            ("Understand free-text student comments", "Text mining", "Lexicon sentiment, NMF topics"),
            ("Search documents by meaning", "Text mining", "TF-IDF + LSA (SVD)"),
        ], columns=["Question", "Family", "Algorithm"]), width="stretch", hide_index=True)
        k = st.radio("Early-warning: use the first … terms", [1, 2, 3], index=1, horizontal=True, key="pipe_k")
        ew = _ew(ds, ds.key, k)
        if not ew.get("ok"):
            st.info(ew["message"])
            return
        m = ew["metrics"]
        comp = pd.DataFrame({"model": ["Logistic regression (explainable)", "Gradient boosting (ensemble)", "Neural network MLP (deep learning)"],
                             "AUC (5-fold CV)": [m["auc"], m["auc_gbm"], m["auc_mlp"]]})
        fig = px.bar(comp, x="AUC (5-fold CV)", y="model", orientation="h", title="Comparing the three model families (same features, same folds)",
                     range_x=[0.5, 1.0], text_auto=".3f")
        st.plotly_chart(fig.update_layout(height=260, yaxis=dict(autorange="reversed")), width="stretch")
        best = comp.sort_values("AUC (5-fold CV)").iloc[-1]
        st.success(f"Best: **{best['model']}** (AUC {best['AUC (5-fold CV)']:.3f}). The three families are close, so the simplest "
                   "explainable model (logistic regression) is used for scoring: advisors can see *why* a student is flagged.")
        st.caption("The neural network is a 2-hidden-layer MLP (32-16) with early stopping; with only a few hundred labelled students "
                   "it cannot beat simpler models by much, which is itself a finding.")
