"""Streamlit UI of the Data Lab: a dataset-independent analysis workbench (upload -> clean -> explore -> model -> export)."""
from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from . import clean as CL
from . import eda as EDA
from . import export as EX
from . import ml as ML
from . import prep as PR
from . import profile as PF
from . import samples as SP

MAX_ROWS_PLOT = 20000


def _s(key, default=None):
    return st.session_state.get(key, default)


def _download_fig(fig, name, key):
    st.download_button("Download chart (interactive HTML)", fig.to_html(include_plotlyjs="cdn").encode("utf-8"),
                       f"{name}.html", "text/html", key=key)


def _reset(df, name, info=None):
    for k in [k for k in st.session_state if k.startswith("lab_")]:
        del st.session_state[k]
    st.session_state.update(lab_raw=df, lab_name=name, lab_info=info or {}, lab_steps=[])


def _cleaned():
    raw = st.session_state["lab_raw"]
    key = json.dumps(_s("lab_steps", []), default=str, sort_keys=True)
    if _s("lab_key") != (key, id(raw)):
        df, log = CL.apply_steps(raw, _s("lab_steps", []))
        st.session_state.update(lab_df=df, lab_log=log, lab_key=(key, id(raw)))
        for k in ("lab_ml", "lab_ml_verdict", "lab_imp", "lab_pdf"):
            st.session_state.pop(k, None)
    return st.session_state["lab_df"], st.session_state["lab_log"]


# --------------------------------------------------------------------------- source
def _source(ds):
    st.subheader("1 · Load a dataset")
    c1, c2 = st.columns([3, 2])
    with c1:
        up = st.file_uploader("Upload a CSV or Excel file", type=["csv", "xlsx", "xls", "tsv", "txt"], key="lab_up")
        sheet = None
        if up is not None and up.name.lower().endswith((".xlsx", ".xls")):
            try:
                sheets = pd.ExcelFile(up).sheet_names
                sheet = st.selectbox("Sheet", sheets) if len(sheets) > 1 else sheets[0]
                up.seek(0)
            except Exception:
                pass
        if up is not None and st.session_state.get("lab_loaded") != (up.name, up.size, sheet):
            try:
                df, info = PF.load_table(up.getvalue(), up.name, sheet)
                _reset(df, up.name, info)
                st.session_state["lab_loaded"] = (up.name, up.size, sheet)
                st.rerun()
            except PF.LabError as e:
                st.error(str(e))
    with c2:
        opts = ["Messy demo (customer churn)", "Wine (classification)", "Breast cancer (classification)",
                "Iris (classification / clustering)", "Diabetes (regression)", "QA system: student table"]
        pick = st.selectbox("…or try a built-in example", ["-"] + opts)
        if st.button("Load example", disabled=pick == "-"):
            df = (SP.messy_demo() if pick.startswith("Messy") else SP.qa_students(ds) if pick.startswith("QA")
                  else SP.sklearn_sample(pick))
            _reset(df, pick)
            st.rerun()
    if "lab_raw" not in st.session_state:
        st.info("Upload any CSV/Excel table (nothing is hard-coded to a particular dataset) or load an example. "
                "The *Messy demo* contains deliberate problems (missing values, duplicates, outliers, text numbers) to showcase cleaning.")
        return False
    return True


# --------------------------------------------------------------------------- sections
def _dashboard(raw, df, log):
    q0, q1 = PF.quality_report(raw), PF.quality_report(df)
    s0, s1 = PF.quality_score(raw, q0), PF.quality_score(df, q1)
    ov = PF.overview(df)
    c = st.columns(6)
    c[0].metric("Rows", f"{ov['rows']:,}", f"{ov['rows'] - len(raw):+,}" if ov["rows"] != len(raw) else None)
    c[1].metric("Columns", ov["columns"])
    c[2].metric("Numeric / categorical", f"{ov['numeric']} / {ov['categorical']}")
    c[3].metric("Missing cells", f"{ov['missing_cells']:,}",
                f"{ov['missing_cells'] - PF.overview(raw)['missing_cells']:+,}" if log else None, delta_color="inverse")
    c[4].metric("Duplicates", ov["duplicates"])
    c[5].metric("Quality score", f"{s1:.0f}/100", f"{s1 - s0:+.0f} vs raw" if log else None)
    st.caption("Quality score = 100 minus weighted penalties for every detected issue (High 8, Medium 4, Low 1.5).")
    miss = df.isna().mean().mul(100).round(1)
    miss = miss[miss > 0].sort_values()
    a, b = st.columns(2)
    with a:
        if len(miss):
            fig = px.bar(miss, orientation="h", labels={"value": "% missing", "index": "column"}, title="Missing values by column")
            fig.update_layout(showlegend=False, height=320, margin=dict(l=0, r=0, t=40, b=0))
            st.plotly_chart(fig, width="stretch")
        else:
            st.success("No missing values in the current table.")
    with b:
        kinds = pd.Series(PF.kinds(df)).value_counts()
        fig = px.pie(values=kinds.values, names=kinds.index, hole=0.45, title="Column types")
        fig.update_layout(height=320, margin=dict(l=0, r=0, t=40, b=0))
        st.plotly_chart(fig, width="stretch")
    st.markdown("**Insights found automatically**")
    for t in EDA.auto_insights(df, _s("lab_target")) or ["Nothing striking detected yet."]:
        st.markdown(f"- {t}")


def _explorer(raw, df):
    which = st.radio("Show", ["Current (cleaned) table", "Original upload"], horizontal=True)
    d = df if which.startswith("Current") else raw
    info = st.session_state.get("lab_info", {})
    if info:
        st.caption(" · ".join(f"{k}: {v}" for k, v in info.items() if k != "sheets"))
    a, b = st.columns(2)
    with a:
        st.markdown("**First 10 records**")
        st.dataframe(d.head(10), width="stretch")
    with b:
        st.markdown("**Last 10 records**")
        st.dataframe(d.tail(10), width="stretch")
    st.markdown("**Columns, data types and missing values**")
    st.dataframe(PF.column_info(d), width="stretch", hide_index=True)
    sp = PF.split_columns(d)
    st.markdown("**Descriptive statistics (numeric)**")
    st.dataframe(EDA.describe_numeric(d, sp["numeric"]), width="stretch")
    cats = sp["categorical"] + sp["text"]
    if cats:
        st.markdown("**Categorical summary**")
        st.dataframe(EDA.describe_categorical(d, cats), width="stretch", hide_index=True)


def _add_step_form(df):
    k = PF.kinds(df)
    num = [c for c in df.columns if k[c] == "numeric"]
    cols_all = list(df.columns)
    op = st.selectbox("Operation", list(CL.OPS), format_func=lambda o: CL.OPS[o], key="lab_op")
    p, why = {}, ""
    if op == "drop_duplicates":
        why = "Remove exact duplicate records."
    elif op == "drop_columns":
        p["cols"] = st.multiselect("Columns to drop", cols_all)
        why = "Columns judged irrelevant (IDs, constants or unusable)."
    elif op == "drop_missing_cols":
        p["threshold"] = st.slider("Drop a column if missing share exceeds", 0.1, 0.9, 0.5, 0.05)
        why = "Too sparse to impute reliably."
    elif op == "drop_missing_rows":
        p["cols"] = st.multiselect("Only consider these columns (empty = all)", cols_all)
        why = "Rows with missing key values are removed (loses data - use only for few rows)."
    elif op == "impute":
        miss = [c for c in cols_all if df[c].isna().any()]
        p["cols"] = st.multiselect("Columns with missing values", miss, default=miss)
        p["strategy"] = st.selectbox("Strategy", ["median", "mean", "mode", "constant", "ffill", "interpolate"],
                                     help="Median is robust to outliers; mean for symmetric data; mode for categories.")
        if p["strategy"] == "constant":
            p["value"] = st.text_input("Constant value", "0")
        why = f"Fill missing values with the {p['strategy']}."
    elif op == "convert":
        p["cols"] = st.multiselect("Columns", cols_all)
        p["to"] = st.selectbox("Convert to", ["numeric", "datetime", "category", "string", "integer"])
        why = f"Convert to {p['to']} so statistics and models treat the column correctly."
    elif op == "outliers":
        p["cols"] = st.multiselect("Numeric columns", num, default=[c for c in num if PF.outlier_counts(df[c])["iqr"] > 0])
        a, b, c = st.columns(3)
        p["method"] = a.selectbox("Detection", ["iqr", "zscore"], format_func=lambda m: "IQR rule" if m == "iqr" else "Z-score")
        p["k"] = b.number_input("k (IQR multiplier or z cut-off)", 0.5, 6.0, 1.5 if p["method"] == "iqr" else 3.0, 0.5)
        p["action"] = c.selectbox("Action", ["cap", "nan", "remove"],
                                  format_func={"cap": "Cap (winsorise)", "nan": "Set to missing", "remove": "Remove rows"}.get)
        why = f"Outliers by {p['method']} are handled by '{p['action']}'."
    elif op == "standardize_text":
        cat = [c for c in cols_all if k[c] in ("categorical", "text") and not pd.api.types.is_numeric_dtype(df[c])]
        p["cols"] = st.multiselect("Text columns", cat, default=[c for c in cat if PF.category_variants(df[c])])
        p["case"] = st.selectbox("Letter case", ["title", "lower", "upper", "keep"])
        p["merge_variants"] = st.checkbox("Merge variants that differ only by case/spacing/punctuation", True)
        why = "Make category labels consistent."
    elif op == "replace":
        p["cols"] = st.multiselect("Column", cols_all, max_selections=1)
        txt = st.text_input("Mapping as JSON, e.g. {\"N/A\": null, \"yes\": \"Yes\"}", "{}")
        try:
            p["mapping"] = json.loads(txt)
        except json.JSONDecodeError:
            st.warning("Invalid JSON.")
            p["mapping"] = {}
        why = "Fix incorrect or inconsistent values."
    why = st.text_input("Justification (kept in the log and report)", why)
    if st.button("➕ Add step"):
        st.session_state["lab_steps"] = _s("lab_steps", []) + [dict(op=op, params=p, why=why)]
        st.rerun()


def _cleaning(raw, df, log):
    q = PF.quality_report(raw)
    st.markdown("**Automatic data-quality report (original upload)**")
    if len(q):
        st.dataframe(q, width="stretch", hide_index=True)
    else:
        st.success("No issues detected.")
    st.divider()
    a, b = st.columns([1, 1])
    with a:
        st.markdown("**Build the cleaning pipeline**")
        if st.button("✨ Apply the recommended recipe", type="primary"):
            st.session_state["lab_steps"] = CL.recommend(raw)
            st.rerun()
        with st.expander("Add a step manually"):
            _add_step_form(df)
        up = st.file_uploader("…or replay a saved recipe (JSON)", type=["json"], key="lab_recipe_up")
        if up is not None and st.session_state.get("lab_recipe_loaded") != (up.name, up.size):
            try:
                steps = json.loads(up.getvalue())
                assert isinstance(steps, list) and all("op" in s_ for s_ in steps)
                st.session_state.update(lab_steps=steps, lab_recipe_loaded=(up.name, up.size))
                st.rerun()
            except Exception:
                st.error("That is not a valid cleaning recipe.")
    with b:
        st.markdown("**Current recipe**")
        steps = _s("lab_steps", [])
        if not steps:
            st.caption("No steps yet. Apply the recommended recipe or add steps manually.")
        for i, s_ in enumerate(steps, 1):
            st.markdown(f"{i}. **{CL.OPS.get(s_['op'], s_['op'])}** - {CL.describe(s_)}  \n&nbsp;&nbsp;&nbsp;<small>{s_.get('why', '')}</small>",
                        unsafe_allow_html=False)
        c1, c2 = st.columns(2)
        if c1.button("↩ Remove last step", disabled=not steps):
            st.session_state["lab_steps"] = steps[:-1]
            st.rerun()
        if c2.button("🗑 Clear all", disabled=not steps):
            st.session_state["lab_steps"] = []
            st.rerun()
    if log:
        st.markdown("**Cleaning log (what each step changed)**")
        st.dataframe(pd.DataFrame(log), width="stretch", hide_index=True)
        if any(r["error"] for r in log):
            st.warning("Some steps failed and were skipped; see the 'error' column.")
        q2 = PF.quality_report(df)
        st.markdown(f"**After cleaning:** quality score {PF.quality_score(raw, q):.0f} → **{PF.quality_score(df, q2):.0f}**/100, {len(q2)} issue(s) remain.")
        if len(q2):
            st.dataframe(q2, width="stretch", hide_index=True)


def _eda(df):
    sp = PF.split_columns(df)
    nums, cats = sp["numeric"], sp["categorical"]
    t1, t2, t3, t4, t5 = st.tabs(["Univariate", "Bivariate & tests", "Correlation", "Group-by", "Multivariate"])
    with t1:
        c = st.selectbox("Column", list(df.columns), key="lab_uni")
        if c in nums:
            x = pd.to_numeric(df[c], errors="coerce")
            st.dataframe(EDA.describe_numeric(df, [c]), width="stretch")
            a, b = st.columns(2)
            a.plotly_chart(px.histogram(x.dropna(), nbins=30, marginal="box", title=f"Distribution of {c}").update_layout(showlegend=False, height=340),
                           width="stretch")
            n = EDA.normality(df, [c])
            if len(n):
                b.markdown(f"**Normality (Shapiro-Wilk):** p = {n['p_value'].iloc[0]:.3g} → {'looks normal' if n['looks_normal'].iloc[0] == 'Yes' else 'not normal'}; skew {n['skew'].iloc[0]}.")
                from scipy import stats as _st
                q = _st.probplot(x.dropna().sample(min(len(x.dropna()), 800), random_state=0), dist="norm")
                fig = go.Figure(go.Scatter(x=q[0][0], y=q[0][1], mode="markers", marker_size=4))
                fig.add_trace(go.Scatter(x=q[0][0], y=q[1][1] + q[1][0] * q[0][0], mode="lines", line_color="red"))
                fig.update_layout(title="Q-Q plot", height=300, showlegend=False)
                b.plotly_chart(fig, width="stretch")
        else:
            f = EDA.frequency(df, c)
            st.plotly_chart(px.bar(f, x=c, y="count", title=f"Frequency of {c}").update_layout(height=340), width="stretch")
            st.dataframe(f, width="stretch", hide_index=True)
    with t2:
        a, b = st.columns(2)
        ca = a.selectbox("Variable A", list(df.columns), key="lab_bi_a")
        cb = b.selectbox("Variable B", [c for c in df.columns if c != ca], key="lab_bi_b")
        r = EDA.association(df, ca, cb)
        if "p" in r:
            st.markdown(f"**{r['test']}** - statistic {r['stat']}, p = {r['p']:.3g} ({'significant' if r['p'] < 0.05 else 'not significant'} at 5%).  \n"
                        f"{r.get('extra', '')}  \n*{r['note']}*")
        else:
            st.info(r.get("note", ""))
        if ca in nums and cb in nums:
            st.plotly_chart(px.scatter(df.sample(min(len(df), MAX_ROWS_PLOT), random_state=0), x=ca, y=cb,
                                       trendline="ols" if len(df) < 5000 else None, opacity=0.6), width="stretch")
        elif (ca in nums) != (cb in nums):
            n_, c_ = (ca, cb) if ca in nums else (cb, ca)
            st.plotly_chart(px.box(df, x=c_, y=n_, points="outliers"), width="stretch")
        else:
            ct = pd.crosstab(df[ca], df[cb], normalize="index").round(3)
            st.plotly_chart(px.imshow(ct, text_auto=True, aspect="auto", color_continuous_scale="Blues", title="Row-wise proportions"),
                            width="stretch")
    with t3:
        if len(nums) < 2:
            st.info("Need at least two numeric columns.")
        else:
            m = st.radio("Method", ["pearson", "spearman", "kendall"], horizontal=True)
            sel = st.multiselect("Columns", nums, default=nums[:15])
            if len(sel) >= 2:
                cm = EDA.correlation(df, sel, m)
                st.plotly_chart(px.imshow(cm, text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale="RdBu_r", aspect="auto").update_layout(height=520),
                                width="stretch")
                st.markdown("**Strongest pairs**")
                st.dataframe(EDA.top_correlations(cm, 10), width="stretch", hide_index=True)
    with t4:
        if not nums or not (cats or sp["text"]):
            st.info("Needs a numeric and a categorical column.")
        else:
            a, b, c = st.columns(3)
            by = a.selectbox("Group by", cats + [x for x in df.columns if x not in cats], key="lab_gb")
            val = b.selectbox("Value", nums, key="lab_gv")
            ag = c.multiselect("Aggregations", ["count", "mean", "median", "std", "min", "max", "sum"], default=["count", "mean", "median"])
            if ag:
                g = EDA.groupby_agg(df, by, val, ag)
                st.dataframe(g, width="stretch", hide_index=True)
                st.plotly_chart(px.bar(g, x=by, y=ag[min(1, len(ag) - 1)]), width="stretch")
    with t5:
        if len(nums) < 3:
            st.info("Needs 3+ numeric columns.")
        else:
            sel = st.multiselect("Columns for PCA / pair plot", nums, default=nums[:5], key="lab_mv")
            color = st.selectbox("Colour by", ["-"] + cats, key="lab_mv_c")
            if len(sel) >= 3:
                from sklearn.decomposition import PCA
                from sklearn.preprocessing import StandardScaler
                x = df[sel].apply(pd.to_numeric, errors="coerce")
                x = x.fillna(x.median())
                p = PCA(random_state=0).fit(StandardScaler().fit_transform(x))
                st.plotly_chart(px.bar(x=[f"PC{i + 1}" for i in range(len(sel))], y=p.explained_variance_ratio_,
                                       labels={"x": "", "y": "explained variance"}, title="PCA explained variance"), width="stretch")
                st.plotly_chart(px.scatter_matrix(df.sample(min(len(df), 1500), random_state=0), dimensions=sel[:5],
                                                  color=None if color == "-" else color, height=620), width="stretch")


def _viz(df):
    sp = PF.split_columns(df)
    nums, cats = sp["numeric"], sp["categorical"] + sp["text"]
    c1, c2, c3 = st.columns([1.2, 1, 1])
    kind = c1.selectbox("Chart type", ["Histogram", "Bar chart (counts)", "Pie chart", "Box plot", "Violin plot", "Scatter plot",
                                       "Line chart", "Correlation heatmap", "Count plot by group"])
    filt_col = c2.selectbox("Filter column (optional)", ["-"] + list(df.columns))
    d = df
    if filt_col != "-":
        if filt_col in nums:
            lo, hi = float(df[filt_col].min()), float(df[filt_col].max())
            if lo < hi:
                r = c3.slider("Range", lo, hi, (lo, hi))
                d = df[pd.to_numeric(df[filt_col], errors="coerce").between(*r)]
        else:
            opts = sorted(df[filt_col].dropna().astype(str).unique())[:200]
            sel = c3.multiselect("Keep values", opts, default=opts)
            d = df[df[filt_col].astype(str).isin(sel)]
    st.caption(f"{len(d):,} of {len(df):,} rows shown")
    if len(d) > MAX_ROWS_PLOT:
        d = d.sample(MAX_ROWS_PLOT, random_state=0)
    fig = None
    a, b, c = st.columns(3)
    allc = list(df.columns)
    if kind == "Histogram" and nums:
        x = a.selectbox("Column", nums, key="v1")
        col = b.selectbox("Colour", ["-"] + cats, key="v1c")
        bins = c.slider("Bins", 5, 80, 30)
        fig = px.histogram(d, x=x, color=None if col == "-" else col, nbins=bins, marginal="box", barmode="overlay", opacity=0.75,
                           title=f"Distribution of {x}")
    elif kind == "Bar chart (counts)":
        x = a.selectbox("Column", allc, key="v2")
        top = b.slider("Top N", 3, 40, 15)
        fig = px.bar(EDA.frequency(d, x, top), x=x, y="count", title=f"Counts of {x}")
    elif kind == "Pie chart":
        x = a.selectbox("Column", cats or allc, key="v3")
        top = b.slider("Top N", 2, 12, 6)
        fig = px.pie(EDA.frequency(d, x, top), names=x, values="count", hole=0.35, title=f"Share of {x}")
    elif kind in ("Box plot", "Violin plot") and nums:
        y = a.selectbox("Numeric", nums, key="v4")
        g = b.selectbox("Group by", ["-"] + cats, key="v4g")
        fn = px.box if kind == "Box plot" else px.violin
        fig = fn(d, y=y, x=None if g == "-" else g, color=None if g == "-" else g, title=y + ("" if g == "-" else f" by {g}"))
    elif kind == "Scatter plot" and len(nums) >= 2:
        x = a.selectbox("X", nums, key="v5x")
        y = b.selectbox("Y", [n for n in nums if n != x], key="v5y")
        col = c.selectbox("Colour", ["-"] + cats + nums, key="v5c")
        fig = px.scatter(d, x=x, y=y, color=None if col == "-" else col, opacity=0.65,
                         trendline="ols" if len(d) < 5000 and col == "-" else None, title=f"{y} vs {x}")
    elif kind == "Line chart" and nums:
        x = a.selectbox("X (ordered)", allc, key="v6x")
        y = b.selectbox("Y", nums, key="v6y")
        agg = c.selectbox("Aggregate", ["mean", "median", "sum", "count"])
        t = d[[x, y]].assign(**{y: pd.to_numeric(d[y], errors="coerce")}).dropna().groupby(x)[y].agg(agg).reset_index()
        fig = px.line(t.sort_values(x), x=x, y=y, markers=True, title=f"{agg} of {y} by {x}")
    elif kind == "Correlation heatmap" and len(nums) >= 2:
        fig = px.imshow(EDA.correlation(d, nums[:25]), text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale="RdBu_r", aspect="auto",
                        title="Correlation heatmap")
    elif kind == "Count plot by group" and cats:
        x = a.selectbox("Category", cats, key="v8x")
        g = b.selectbox("Split by", [c_ for c_ in cats if c_ != x] or cats, key="v8g")
        fig = px.histogram(d, x=x, color=g, barmode="group", title=f"{x} split by {g}")
    if fig is None:
        st.info("This chart needs columns of a type that this table does not have.")
        return
    fig.update_layout(height=470)
    st.plotly_chart(fig, width="stretch")
    _download_fig(fig, kind.split()[0].lower(), "lab_dl_fig")


def _pre_cfg():
    ss = st.session_state
    return dict(scaler=ss.get("lab_scaler", "StandardScaler"),
                encoding="onehot" if ss.get("lab_enc", "onehot") == "onehot" else "ordinal",
                impute_num=ss.get("lab_imp_num", "median"),
                engineer=dict(log_skewed=ss.get("lab_fe_log", False), interactions=ss.get("lab_fe_int", False),
                              squares=ss.get("lab_fe_sq", False)),
                select_k=int(ss.get("lab_k", 0)))


def _prep(df):
    st.markdown("Choose the target and how features are prepared. **All transformations are fitted on the training split only**, "
                "inside the model pipeline, so nothing leaks from the test set.")
    cols = list(df.columns)
    target = st.selectbox("Target (what to predict)", cols, index=len(cols) - 1, key="lab_target")
    task_guess = PR.problem_type(df[target].dropna())
    task = st.radio("Problem type", ["classification", "regression"], index=0 if task_guess == "classification" else 1,
                    horizontal=True, key="lab_task", help=f"Detected automatically: {task_guess}. Change it if you disagree.")
    num, cat, skip = PR.usable_features(df, target)
    a, b = st.columns(2)
    a.markdown(f"**Numeric features ({len(num)}):** " + (", ".join(num) or "-"))
    b.markdown(f"**Categorical features ({len(cat)}):** " + (", ".join(cat) or "-"))
    if skip:
        st.caption("Excluded automatically - " + "; ".join(skip))
    if task == "classification":
        cb = PR.class_balance(df[target].dropna())
        c1, c2 = st.columns([1, 2])
        c1.dataframe(cb, width="stretch", hide_index=True)
        c2.plotly_chart(px.bar(cb, x="class", y="count", title="Class balance").update_layout(height=230, margin=dict(t=40, b=0)), width="stretch")
        if cb["share"].min() < 0.25 and len(cb) <= 10:
            st.warning(f"Imbalanced classes (smallest {cb['share'].min():.0%}). Consider class weights or oversampling below; "
                       "judge models by F1/AUC, not accuracy.")
    st.divider()
    c1, c2, c3 = st.columns(3)
    c1.selectbox("Feature scaling", list(PR.SCALERS), key="lab_scaler",
                 help="StandardScaler: mean 0, std 1 (best for linear/SVM/KNN). MinMax: 0-1. Robust: median/IQR, resists outliers.")
    c2.selectbox("Categorical encoding", ["onehot", "label (ordinal)"], key="lab_enc",
                 help="One-hot avoids inventing an order; label encoding is compact and fine for trees.")
    c3.selectbox("Numeric imputation (safety net)", ["median", "mean"], key="lab_imp_num",
                 help="Any value still missing after cleaning is filled inside the pipeline, using training data only.")
    d1, d2, d3, d4 = st.columns(4)
    d1.checkbox("Log-transform skewed columns", False, key="lab_fe_log")
    d2.checkbox("Pairwise products", False, key="lab_fe_int")
    d3.checkbox("Squared terms", False, key="lab_fe_sq")
    d4.number_input("Keep best K features (0 = all)", 0, 200, 0, key="lab_k", help="Univariate F-test feature selection (training data only).")
    if task == "classification":
        st.selectbox("Handle imbalance", ["none", "class_weight", "oversample"], key="lab_bal",
                     format_func={"none": "Do nothing", "class_weight": "Class weights (models that support it)",
                                  "oversample": "Random oversampling of the training split"}.get)
    if st.button("Preview transformed features"):
        sub = df.dropna(subset=[target])
        yy = sub[target].astype(str) if task == "classification" else pd.to_numeric(sub[target], errors="coerce")
        pre = PR.FullPrep(num=num, cat=cat, task=task, **_pre_cfg())
        Z = pre.fit_transform(sub[num + cat], yy)
        st.write(f"Transformed matrix: **{Z.shape[0]:,} × {Z.shape[1]}** (from {len(num) + len(cat)} raw features). Preview fits on all rows; models fit on train only.")
        names = list(pre.get_feature_names_out())
        st.dataframe(pd.DataFrame(Z[:8], columns=names).round(3), width="stretch")
        st.markdown("**Mutual information with the target (feature relevance)**")
        fs = PR.feature_scores(Z, yy, names, task).head(15)
        st.plotly_chart(px.bar(fs.iloc[::-1], x="mutual_info", y="feature", orientation="h").update_layout(height=380), width="stretch")


def _ml(df):
    target, task = _s("lab_target"), _s("lab_task")
    if not target:
        st.info("Go to the **Preprocessing** tab first and choose the target.")
        return
    menu = ML.model_menu(task)
    fam = {n: v[0] for n, v in menu.items()}
    default = [n for n in menu if n not in ("Bagging (trees)", "SVM (RBF)", "SVR (RBF)")]
    sel = st.multiselect("Models to compare", list(menu), default=default, key=f"lab_models_{task}", format_func=lambda n: f"{n}  [{fam[n]}]")
    with st.expander("Why these models?"):
        st.dataframe(pd.DataFrame([dict(model=n, family=v[0], rationale=v[2]) for n, v in menu.items()]), width="stretch", hide_index=True)
    a, b, c = st.columns(3)
    ts = a.slider("Test set share", 0.1, 0.4, 0.25, 0.05)
    cv = b.slider("Cross-validation folds", 3, 10, 5)
    ens = c.checkbox("Also build Voting + Stacking ensembles", True, help="Voting averages predictions; Stacking learns how to weigh the models.")
    if st.button("🚀 Train and compare", type="primary", disabled=len(sel) == 0):
        bar = st.progress(0.0, "Starting…")
        try:
            out = ML.train_compare(df, target, task, sel, _pre_cfg(), ts, cv, _s("lab_bal", "none") if task == "classification" else "none",
                                   progress=lambda f, m: bar.progress(min(f, 1.0), m))
            if ens:
                bar.progress(0.95, "Building ensembles…")
                out = ML.build_ensembles(out)
            bar.empty()
            st.session_state.update(lab_ml=out, lab_ml_verdict=ML.ensemble_verdict(out["results"], out["key"]))
            st.session_state.pop("lab_imp", None)
        except Exception as e:
            bar.empty()
            st.error(f"Training failed: {e}")
    out = _s("lab_ml")
    if not out:
        return
    res, key = out["results"], out["key"]
    st.success(f"Best model on the hold-out test set: **{res.iloc[0]['Model']}** ({key} = {res.iloc[0][key]:.3f})")
    if out["skipped"]:
        st.caption("Features not used: " + "; ".join(out["skipped"]))
    st.dataframe(res.style.format({c_: "{:.3f}" for c_ in res.columns if res[c_].dtype.kind == "f"}).background_gradient(subset=[key], cmap="Blues"),
                 width="stretch", hide_index=True)
    st.markdown("**Did ensemble learning help?**  \n" + _s("lab_ml_verdict", ""))
    r2 = res.dropna(subset=[key])
    fig = px.bar(r2, x=key, y="Model", color="Family", orientation="h", title=f"Model comparison ({key}, hold-out test)")
    fig.update_layout(height=80 + 34 * len(r2), yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig, width="stretch")
    st.caption("A train score far above the test score signals overfitting. CV columns show mean/std over folds on the training split.")

    name = st.selectbox("Inspect model", [n for n in out["preds"]], key="lab_inspect")
    cd = ML.curve_data(out, name)
    x1, x2 = st.columns(2)
    if task == "classification":
        x1.plotly_chart(px.imshow(cd["cm"], x=cd["labels"], y=cd["labels"], text_auto=True, color_continuous_scale="Blues",
                                  title="Confusion matrix", labels=dict(x="Predicted", y="Actual")), width="stretch")
        if "fpr" in cd:
            f2 = go.Figure(go.Scatter(x=cd["fpr"], y=cd["tpr"], mode="lines", name=name))
            f2.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="grey"), name="chance"))
            auc = res.set_index("Model").loc[name, "AUC"]
            f2.update_layout(title=f"ROC curve (AUC {auc:.3f})", xaxis_title="False positive rate", yaxis_title="True positive rate")
            x2.plotly_chart(f2, width="stretch")
        else:
            x2.caption("ROC curve is shown for binary targets.")
    else:
        f1 = px.scatter(x=cd["y"], y=cd["pred"], labels=dict(x="Actual", y="Predicted"), title="Predicted vs actual", opacity=0.6)
        lo, hi = float(min(cd["y"].min(), cd["pred"].min())), float(max(cd["y"].max(), cd["pred"].max()))
        f1.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(dash="dash", color="red"), name="perfect"))
        x1.plotly_chart(f1, width="stretch")
        x2.plotly_chart(px.histogram(x=cd["y"] - cd["pred"], nbins=30, title="Residuals").update_layout(showlegend=False), width="stretch")
    if st.button("Compute feature importance (permutation)"):
        with st.spinner("Permuting features…"):
            st.session_state["lab_imp"] = ML.importance(out, name)
            st.session_state["lab_imp_for"] = name
    if _s("lab_imp") is not None:
        imp = st.session_state["lab_imp"]
        st.plotly_chart(px.bar(imp.iloc[::-1], x="importance", y="feature", error_x="std", orientation="h",
                               title=f"Permutation importance - {_s('lab_imp_for')}").update_layout(height=380), width="stretch")
    with st.expander("Hyper-parameter tuning (grid search)"):
        tunable = [n for n in ML.GRIDS if n in out["fitted"]]
        if tunable:
            tn = st.selectbox("Model", tunable, key="lab_tune_name")
            if st.button("Tune"):
                with st.spinner("Searching…"):
                    t = ML.tune(out, tn)
                before = res.set_index("Model").loc[tn, key]
                st.write(f"Best parameters: `{t['best_params']}`  -  CV score {t['cv_score']:.3f}")
                st.write(f"Test {key}: {before:.3f} → **{t['test'][key]:.3f}** ({t['test'][key] - before:+.3f})")
                out["fitted"][f"{tn} (tuned)"] = t["model"]
        else:
            st.caption("Train Random Forest, Gradient Boosting, Decision Tree, KNN, Logistic Regression or SVM to tune them.")
    st.markdown("**Limitations & possible improvements**")
    st.markdown("- One train/test split: scores vary on other splits (see CV std).  \n- Permutation importance shows association, not causation.  \n"
                "- Try more feature engineering, tuning, or more data; collect features that explain the target better.")


def _predict(df):
    out = _s("lab_ml")
    if not out:
        st.info("Train models first (Machine learning tab).")
        return
    name = st.selectbox("Model", list(out["fitted"]), key="lab_pred_model")
    pipe = out["fitted"][name]
    X, num, cat = out["Xtr"], out["num"], out["cat"]
    st.markdown("**Single prediction**")
    vals, cols = {}, st.columns(3)
    for i, c in enumerate(num + cat):
        with cols[i % 3]:
            if c in num:
                v = pd.to_numeric(X[c], errors="coerce")
                vals[c] = st.number_input(c, value=float(v.median()) if v.notna().any() else 0.0, key=f"lab_in_{c}")
            else:
                vals[c] = st.selectbox(c, sorted(X[c].dropna().astype(str).unique()), key=f"lab_in_{c}")
    if st.button("Predict"):
        r = ML.predict_frame(pipe, pd.DataFrame([vals]), out["task"])
        st.success(f"Prediction: **{r['prediction'].iloc[0]}**" + (f" (confidence {r['confidence'].iloc[0]:.0%})" if "confidence" in r else ""))
    st.markdown("**Batch prediction on a new file** (same columns as the training data)")
    up = st.file_uploader("Upload CSV/Excel", type=["csv", "xlsx"], key="lab_batch")
    if up is not None:
        try:
            new, _ = PF.load_table(up.getvalue(), up.name)
            miss = [c for c in num + cat if c not in new.columns]
            if miss:
                st.error(f"Missing columns: {', '.join(miss)}")
            else:
                for c in num:
                    new[c] = pd.to_numeric(new[c], errors="coerce")
                r = ML.predict_frame(pipe, new[num + cat], out["task"])
                st.dataframe(r.head(200), width="stretch")
                st.download_button("Download predictions (CSV)", EX.to_csv(r), "predictions.csv", "text/csv")
        except PF.LabError as e:
            st.error(str(e))
    meta = dict(target=out["target"], task=out["task"], numeric=num, categorical=cat, classes=out["classes"], model=name)
    st.download_button("💾 Save trained model (.joblib)", ML.model_bytes(pipe, meta), f"model_{name.split()[0].lower()}.joblib", key="lab_dl_model")


def _cluster(df):
    nums = PF.split_columns(df)["numeric"]
    if len(nums) < 2:
        st.info("Clustering needs at least two numeric columns.")
        return
    cols = st.multiselect("Features", nums, default=nums[:6], key="lab_cl_cols")
    a, b, c = st.columns(3)
    method = a.selectbox("Algorithm", ["KMeans", "Hierarchical (Ward)", "DBSCAN"])
    k = b.slider("Clusters (k)", 2, 10, 3) if method != "DBSCAN" else 3
    eps = c.slider("DBSCAN eps", 0.2, 3.0, 0.8, 0.1) if method == "DBSCAN" else 0.8
    if len(cols) < 2:
        return
    if method == "KMeans" and st.checkbox("Show elbow / silhouette sweep"):
        sw = ML.k_sweep(df, cols)
        f = go.Figure(go.Scatter(x=sw.k, y=sw.inertia, name="Inertia (elbow)", mode="lines+markers"))
        f.add_trace(go.Scatter(x=sw.k, y=sw.silhouette, name="Silhouette", yaxis="y2", mode="lines+markers"))
        f.update_layout(yaxis2=dict(overlaying="y", side="right"), height=320, xaxis_title="k")
        st.plotly_chart(f, width="stretch")
    r = ML.cluster(df, cols, method, k, eps)
    m = st.columns(4)
    m[0].metric("Clusters found", r["n_clusters"])
    m[1].metric("Silhouette", f"{r['silhouette']:.3f}" if "silhouette" in r else "n/a")
    m[2].metric("Davies-Bouldin (lower = better)", f"{r['davies_bouldin']:.3f}" if "davies_bouldin" in r else "n/a")
    m[3].metric("Noise points", r["noise"])
    pc = pd.DataFrame(r["pca"], columns=["PC1", "PC2"]).assign(cluster=r["labels"].astype(str))
    st.plotly_chart(px.scatter(pc, x="PC1", y="PC2", color="cluster", opacity=0.7,
                               title=f"Clusters in PCA space ({r['explained']:.0%} of variance)"), width="stretch")
    st.markdown("**Cluster profiles (feature means)**")
    st.dataframe(r["profile"], width="stretch", hide_index=True)
    st.download_button("Download data with cluster labels (CSV)", EX.to_csv(df.assign(cluster=r["labels"])), "clustered.csv", "text/csv")


def _export(raw, df, log):
    name = (_s("lab_name", "dataset") or "dataset").rsplit(".", 1)[0]
    out = _s("lab_ml")
    xl = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    c1, c2, c3 = st.columns(3)
    c1.download_button("⬇ Cleaned dataset (CSV)", EX.to_csv(df), f"{name}_clean.csv", "text/csv")
    c2.download_button("⬇ Cleaned dataset (Excel)", EX.to_excel({"clean": df}), f"{name}_clean.xlsx", xl)
    c3.download_button("⬇ Cleaning recipe (JSON)", EX.recipe_json(_s("lab_steps", [])), f"{name}_recipe.json", "application/json")
    q0, q1 = PF.quality_report(raw), PF.quality_report(df)
    nums = PF.split_columns(df)["numeric"]
    sheets = {"Quality report": q0, "Cleaning log": pd.DataFrame(log), "Describe": EDA.describe_numeric(df, nums).reset_index(names="column"),
              "Correlation": EDA.correlation(df, nums).reset_index(names="feature") if len(nums) > 1 else None}
    if out:
        sheets["Model results"] = out["results"]
        if _s("lab_imp") is not None:
            sheets["Importance"] = st.session_state["lab_imp"]
    st.download_button("⬇ Analysis results (Excel workbook)", EX.to_excel(sheets), f"{name}_analysis.xlsx", xl)
    if out:
        st.download_button("⬇ Model evaluation results (CSV)", EX.to_csv(out["results"]), f"{name}_model_results.csv", "text/csv")
    st.divider()
    if st.button("📄 Generate analysis report (PDF)", type="primary"):
        with st.spinner("Building report…"):
            st.session_state["lab_pdf"] = EX.build_report(f"Analysis report - {name}", raw, df, q0, PF.quality_score(raw, q0),
                                                           PF.quality_score(df, q1), log, out, _s("lab_ml_verdict", ""), _s("lab_imp"))
    if _s("lab_pdf"):
        st.success("Report ready.")
        st.download_button("⬇ Download PDF report", st.session_state["lab_pdf"], f"{name}_report.pdf", "application/pdf")
    st.caption("Charts can be downloaded from the Visualization tab (interactive HTML). Trained models are saved from the Predict tab.")


# --------------------------------------------------------------------------- entry
def render(ds=None):
    st.title("🧪 Data Lab")
    st.caption("A general-purpose analysis workbench: works with any CSV/Excel table - no column names are hard-coded.")
    if not _source(ds):
        return
    raw = st.session_state["lab_raw"]
    df, log = _cleaned()
    st.success(f"**{_s('lab_name')}** - {len(raw):,} × {raw.shape[1]} loaded" + (f" → {len(df):,} × {df.shape[1]} after cleaning" if log else ""))
    tabs = st.tabs(["Dashboard", "Data explorer", "Data cleaning", "EDA", "Visualization", "Preprocessing", "Machine learning",
                    "Predict", "Clustering", "Export"])
    for t, fn in zip(tabs, (lambda: _dashboard(raw, df, log), lambda: _explorer(raw, df), lambda: _cleaning(raw, df, log),
                            lambda: _eda(df), lambda: _viz(df), lambda: _prep(df), lambda: _ml(df), lambda: _predict(df),
                            lambda: _cluster(df), lambda: _export(raw, df, log))):
        with t:
            fn()
