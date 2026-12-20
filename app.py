"""Smart Quality Assurance Automation and Academic Advising System (Streamlit)."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from qa_system import advisor as AD
from qa_system import auth
from qa_system import assistant as AS
from qa_system import comments as CM
from qa_system import earlywarning as EW
from qa_system import impact as IM
from qa_system.report import build_report
from qa_system import pipeline_ui
from qa_system import analytics as A
from qa_system import patterns as P
from qa_system import planner as PL
from qa_system import timetable as TT
from qa_system import synth
from qa_system.backtest import run_backtest
from qa_system.archive import DOC_TYPES, LEVELS, ROLES, Archive, suggest_metadata
from qa_system.config import ROOT, load_config, resolve_dir, save_config
from qa_system.data_loader import DataError, load_dataset, validate_folder

st.set_page_config(page_title="Smart QA & Academic Advising", page_icon="🎓", layout="wide")
PALETTE = ["#2563eb", "#16a34a", "#f59e0b", "#dc2626", "#7c3aed", "#0891b2", "#db2777", "#65a30d"]
TEMPLATE = "plotly_white"
st.markdown("""<style>
.block-container{padding-top:2.2rem}
[data-testid="stMetricValue"]{font-size:1.6rem}
</style>""", unsafe_allow_html=True)


def actor(role: str) -> str:
    u = st.session_state.get("user")
    return f"{u} ({role})" if u else role


@st.cache_resource
def get_throttle():
    return auth.Throttle()


def gate():
    """Returns (user, role). Shows the sign-in form and stops the script when sign-in is required."""
    try:
        sec = dict(st.secrets["users"]) if "users" in st.secrets else None
    except Exception:
        sec = None
    users = auth.load_users(sec)
    if not users:
        if os.environ.get("QA_REQUIRE_LOGIN") == "1":
            st.error("Sign-in is required but no users are configured.")
            st.code("python -m qa_system.auth add <name> qa", language="bash")
            st.stop()
        return None, None
    ses = st.session_state
    if ses.get("user") and time.time() - ses.get("login_at", 0) < auth.SESSION_HOURS * 3600:
        return ses["user"], ses["role"]
    ses.pop("user", None)
    st.title("🎓 Smart QA & Academic Advising")
    st.caption("Sign in with the account created for you by the QA unit.")
    with st.form("login"):
        name = st.text_input("User name")
        pw = st.text_input("Password", type="password")
        go_ = st.form_submit_button("Sign in", type="primary")
    if go_:
        role, msg = auth.authenticate(users, get_throttle(), name, pw)
        if role:
            ses.update(user=name.strip().lower(), role=role, login_at=time.time())
            st.rerun()
        st.error(msg)
    st.stop()


# ---------------------------------------------------------------- cached resources
@st.cache_resource(show_spinner="Loading dataset…")
def get_dataset(path: str, cfg_json: str, stamp: float):
    cfg = json.loads(cfg_json)
    p = Path(path)
    if p.name == "synthetic" and not synth.is_current(p):      # missing or built by an older version of the generator
        synth.generate(p, seed=cfg.get("seed", 42))
    elif not (p / "bylaws.json").exists():
        synth.generate(p, seed=cfg.get("seed", 42))
    return load_dataset(p, cfg)


@st.cache_resource(show_spinner="Opening archive…")
def get_archive(_ds, key: str):
    return Archive(_ds)


@st.cache_resource(show_spinner="Training the grade-prediction model…")
def get_model(_ds, key: str):
    return AD.train(_ds)


CALCS = {
    "summary": A.student_summary, "term_table": A.term_gpa_table, "course_stats": A.course_stats,
    "survey_courses": A.survey_course_stats, "instructors": A.instructor_stats, "alerts": A.qa_alerts,
    "cohorts": A.cohort_progress, "kpis": A.overview_kpis, "trend": A.course_term_trend,
    "clusters": P.cluster_students, "prereq": P.prerequisite_effects, "coenroll": P.coenrollment_risk,
    "load": P.load_effect, "order": P.order_effects, "sets": P.frequent_course_sets,
    "sequences": P.frequent_sequences, "early": EW.run, "comments": CM.analyze, "impact": IM.evaluate,
}


@st.cache_resource(show_spinner="Mining the data…")
def calc(name: str, _ds, key: str, *args):
    return CALCS[name](_ds, *args)


def pct(df: pd.DataFrame, cols: list[str]):
    out = df.copy()
    cfg = {}
    for c in cols:
        out[c] = out[c] * 100
        cfg[c] = st.column_config.NumberColumn(c.replace("_", " ").title(), format="%.1f%%")
    return out, cfg


def fig_layout(fig, h=380):
    fig.update_layout(template=TEMPLATE, height=h, margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", y=-0.2))
    return fig


# --------------------------------------------------------------------------- pages
def page_overview(ds, role):
    k = calc("kpis", ds, ds.key)
    st.title("🎓 Smart Quality Assurance & Academic Advising")
    st.caption(f"{ds.bylaws.college} · {ds.bylaws.program} · data source: `{ds.path.name}`"
               + (" (synthetic demo data)" if ds.path.name == "synthetic" else ""))
    c = st.columns(6)
    c[0].metric("Students", f"{k['students']:,}", f"{k['active']} active")
    c[1].metric("Mean cumulative GPA", f"{k['mean_gpa']:.2f}")
    c[2].metric("On probation (GPA < 2.0)", f"{k['probation']:.1%}")
    c[3].metric("Course pass rate", f"{k['pass_rate']:.1%}")
    c[4].metric("Courses at risk (≥15% fail)", k["risky_courses"])
    c[5].metric("Archived documents", f"{len(get_archive(ds, ds.key).all_docs()):,}")

    left, right = st.columns([3, 2])
    with left:
        t = calc("trend", ds, ds.key)
        fig = go.Figure()
        fig.add_bar(x=t["term"], y=t["enrollments"], name="Enrollments", marker_color="#cbd5e1", yaxis="y2")
        fig.add_scatter(x=t["term"], y=t["mean_gp"], name="Mean grade points", line=dict(color=PALETTE[0], width=3))
        fig.update_layout(title="Average grade points per term", yaxis=dict(title="Grade points", range=[0, 4]),
                          yaxis2=dict(overlaying="y", side="right", showgrid=False, title="Enrollments"))
        st.plotly_chart(fig_layout(fig), key="ov_trend")
    with right:
        st.subheader("Quality alerts")
        al = calc("alerts", ds, ds.key)
        if al.empty:
            st.success("No alerts – all courses and instructors are within thresholds.")
        else:
            st.dataframe(al, hide_index=True, height=330)

    st.divider()
    a, b, c3 = st.columns(3)
    a.markdown("#### 🗄️ Quality archive\nStore, search and audit course specs, exams, reports and minutes with "
               "role-based confidentiality and a compliance matrix.")
    b.markdown("#### 📊 Analytics & patterns\nDashboards for performance, courses and surveys, plus mined patterns: "
               "student clusters, prerequisite carry-over, risky co-enrolments, helpful course orders.")
    c3.markdown("#### 🧭 Academic advisor\nLinks the bylaws to a student's record and recommends the courses that "
                "maximise cumulative GPA for the chosen credit load, respecting prerequisites and bylaw rules.")
    for w in ds.warnings:
        st.warning(w)


# ------------------------------------------------------------------------- archive
def page_archive(ds, role):
    arc = get_archive(ds, ds.key)
    st.title("🗄️ Quality Archive")
    st.caption(f"Signed in as **{role}** – you can see: {', '.join(ROLES[role])} documents.")
    tabs = st.tabs(["🔎 Search & view", "🤖 Ask the archive", "✅ Compliance", "⬆️ Add document", "📈 Archive insights", "🛡️ Audit log"])

    with tabs[0]:
        d = arc.all_docs()
        qc = st.columns([4, 1.4])
        q = qc[0].text_input("Search", placeholder="e.g. students failing and need extra tutoring")
        mode_lbl = qc[1].selectbox("Search mode", ["Hybrid", "Semantic (LSA)", "Keyword"],
                                   help="Semantic search uses latent semantic analysis, so related wording matches even "
                                        "when the exact words differ. Keyword is classic TF-IDF.")
        mode = {"Hybrid": "hybrid", "Semantic (LSA)": "semantic", "Keyword": "keyword"}[mode_lbl]
        if q and st.session_state.get("last_q") != (q, mode):
            arc.log(actor(role), "search", detail=f"{q} [{mode}]")
            st.session_state["last_q"] = (q, mode)
        f = st.columns(4)
        types = f[0].multiselect("Document type", sorted(d["doc_type"].unique()))
        courses = f[1].multiselect("Course", sorted(c for c in d["course_id"].unique() if c))
        terms = f[2].multiselect("Term", sorted(t for t in d["term"].unique() if t))
        depts = f[3].multiselect("Department", sorted(x for x in d["department"].unique() if x))
        res = arc.search(q, role, types, courses, terms, depts, mode=mode)
        st.caption(f"{len(res)} result(s)" + (" (top 50)" if len(res) == 50 else ""))
        show = [c for c in ["doc_id", "title", "doc_type", "course_id", "term", "confidentiality", "author",
                            "score", "snippet"] if c in res.columns]
        ev = st.dataframe(res[show], hide_index=True, on_select="rerun", selection_mode="single-row",
                          height=320, key="arc_results",
                          column_config={"score": st.column_config.NumberColumn("relevance", format="%.3f")})
        sel = ev.selection.rows
        if sel:
            doc = arc.get(res.iloc[sel[0]]["doc_id"])
            if st.session_state.get("last_view") != doc["doc_id"]:
                arc.log(actor(role), "view", doc["doc_id"])
                st.session_state["last_view"] = doc["doc_id"]
            st.subheader(doc["title"])
            m = st.columns(5)
            m[0].write(f"**Type**\n\n{doc['doc_type']}")
            m[1].write(f"**Course / term**\n\n{doc['course_id'] or '–'} / {doc['term'] or '–'}")
            m[2].write(f"**Confidentiality**\n\n{doc['confidentiality']}")
            m[3].write(f"**Author**\n\n{doc['author'] or '–'}")
            m[4].write(f"**Source**\n\n{doc['source']} · {doc['added_at'][:10]}")
            st.text_area("Content", doc["text"], height=240, key=f"txt_{doc['doc_id']}")
            fpath = ds.path / (doc["filename"] or "")
            data = fpath.read_bytes() if doc["filename"] and fpath.exists() else doc["text"].encode("utf-8")
            name = Path(doc["filename"]).name if doc["filename"] else f"{doc['doc_id']}.txt"
            b1, b2 = st.columns([1, 5])
            b1.download_button("Download file", data, file_name=name, key=f"dl_{doc['doc_id']}",
                               on_click=lambda: arc.log(actor(role), "download", doc["doc_id"]))
            sim = arc.similar(doc["doc_id"], role)
            if not sim.empty:
                st.markdown("**Similar documents**")
                st.dataframe(sim, hide_index=True, column_config={
                    "similarity": st.column_config.ProgressColumn("similarity", min_value=0, max_value=1, format="%.2f")})
            if role.startswith("QA Officer"):
                if b2.button("🗑️ Remove from archive", key=f"del_{doc['doc_id']}"):
                    arc.log(actor(role), "delete", doc["doc_id"])
                    arc.delete_document(doc["doc_id"])
                    st.rerun()

    with tabs[2]:
        n = st.slider("Terms to audit", 1, 8, 6)
        mat, miss = arc.compliance(n)
        req = ds.bylaws.qa_requirements
        st.write(f"Required per course: **once** – {', '.join(req['per_course_once'])}; **every term** – "
                 f"{', '.join(req['per_course_term'])}.")
        if mat.empty:
            st.info("No enrollment data to audit.")
        else:
            overall = np.nanmean(mat.to_numpy())
            c = st.columns(3)
            c[0].metric("Overall archive completeness", f"{overall:.1%}")
            c[1].metric("Missing documents", len(miss))
            c[2].metric("Courses with a gap", miss["course_id"].nunique())
            fig = px.imshow(mat, color_continuous_scale="RdYlGn", zmin=0, zmax=1, aspect="auto",
                            labels=dict(color="coverage"), title="Coverage of required term documents (green = complete)")
            st.plotly_chart(fig_layout(fig, 760), key="cmp_heat")
            st.dataframe(miss.sort_values(["course_id", "term"]), hide_index=True, height=300)
            st.download_button("Download missing-documents list (CSV)", miss.to_csv(index=False).encode(),
                               "missing_documents.csv")

    with tabs[3]:
        st.write("Upload a PDF, DOCX or text file. Text is extracted and indexed for search immediately.")
        up = st.file_uploader("File", type=["pdf", "docx", "txt", "md", "csv"], key="up_file")
        if up is not None:
            sig = f"{up.name}:{up.size}"
            sug = suggest_metadata(up.name, up.getvalue(), ds.bylaws)
            st.success("Auto-detected: " + ", ".join(f"{k.replace('_', ' ')} = {v}" for k, v in sug.items()
                                                      if k in ("doc_type", "course_id", "term", "author") and v) or "nothing")
            with st.form("upload"):
                c = st.columns(3)
                title = c[0].text_input("Title", value=sug["title"], key=f"t_{sig}")
                dtype = c[1].selectbox("Document type", DOC_TYPES, index=DOC_TYPES.index(sug["doc_type"]), key=f"d_{sig}")
                conf = c[2].selectbox("Confidentiality", LEVELS, index=LEVELS.index(sug["confidentiality"]), key=f"c_{sig}")
                c = st.columns(4)
                courses_l = [""] + list(ds.bylaws.courses.index)
                terms_l = [""] + ds.terms[::-1]
                course = c[0].selectbox("Course", courses_l, index=courses_l.index(sug["course_id"]) if sug["course_id"] in courses_l else 0, key=f"co_{sig}")
                term = c[1].selectbox("Term", terms_l, index=terms_l.index(sug["term"]) if sug["term"] in terms_l else 0, key=f"te_{sig}")
                dept = c[2].text_input("Department", value=sug["department"] or "QA", key=f"de_{sig}")
                author = c[3].text_input("Author", value=sug["author"], key=f"au_{sig}")
                tags = st.text_input("Tags (comma separated)", key=f"tg_{sig}")
                ok = st.form_submit_button("Add to archive", type="primary")
            if ok:
                year = int(term.split()[-1]) if term else pd.Timestamp.today().year
                did = arc.add_document(title=title or up.name, doc_type=dtype, course_id=course, term=term, year=year,
                                       department=dept, confidentiality=conf, author=author, tags=tags,
                                       filename=up.name, data=up.getvalue())
                arc.log(actor(role), "upload", did)
                st.success(f"Added as {did}. It is now searchable.")
        else:
            st.caption("Type, course, term, author and confidentiality are detected from the file and can be corrected.")

    with tabs[4]:
        d = arc.all_docs()
        c = st.columns(2)
        g = d.groupby(["year", "doc_type"]).size().reset_index(name="documents")
        c[0].plotly_chart(fig_layout(px.bar(g, x="year", y="documents", color="doc_type",
                                            title="Documents by year and type", color_discrete_sequence=PALETTE)),
                          key="arc_year")
        g2 = d.groupby("confidentiality").size().reset_index(name="documents")
        c[1].plotly_chart(fig_layout(px.pie(g2, names="confidentiality", values="documents", hole=0.5,
                                            title="Confidentiality levels", color_discrete_sequence=PALETTE)),
                          key="arc_conf")
        st.markdown("**Most characteristic terms** (mean TF-IDF) – a quick view of what a document type talks about")
        dt = st.selectbox("Document type", ["(all)"] + sorted(d["doc_type"].unique()), key="tt_type")
        tt = arc.top_terms(None if dt == "(all)" else dt)
        st.plotly_chart(fig_layout(px.bar(tt.iloc[::-1], x="weight", y="term", orientation="h",
                                          color_discrete_sequence=[PALETTE[0]]), 420), key="arc_terms")

    with tabs[1]:
        st.write("Ask in plain English (or Arabic). Answers are computed from the real tables; the interpretation is shown "
                 "so you can check what was asked. Nothing leaves this computer.")
        ex = st.columns(2)
        pick = ex[0].selectbox("Examples", [""] + AS.EXAMPLES)
        question = st.text_input("Your question", value=pick, key=f"q_{pick}",
                                 placeholder="Show courses with high failure rate and no improvement plan")
        if question:
            ans = AS.answer(ds, arc, role, question)
            arc.log(actor(role), "assistant", detail=f"{ans.intent}: {question}")
            st.caption(f"Interpreted as: {ans.interpretation}")
            st.markdown(ans.text)
            if ans.table is not None and len(ans.table):
                show = ans.table.copy()
                for col in ("fail_rate", "pass_rate", "negative_share"):
                    if col in show:
                        show[col] = show[col] * 100
                st.dataframe(show, hide_index=True, column_config={
                    c2: st.column_config.NumberColumn(format="%.1f%%") for c2 in ("fail_rate", "pass_rate") if c2 in show})
                st.download_button("Download table (CSV)", ans.table.to_csv(index=False).encode(), "answer.csv")

    with tabs[5]:
        if not role.startswith("QA Officer"):
            st.warning("The audit log is visible to the QA Officer role only.")
        else:
            au = arc.audit_df()
            st.write("Every search, document view, download, upload, deletion and assistant question is recorded with the "
                     "signed-in role. (Roles in this demo are chosen in the sidebar; connect your single sign-on to record "
                     "real user names.)")
            if au.empty:
                st.info("No activity recorded yet.")
            else:
                c = st.columns(3)
                conf_only = c[0].checkbox("Confidential documents only", value=False)
                acts = c[1].multiselect("Action", sorted(au["action"].unique()))
                roles = c[2].multiselect("Role", sorted(au["role"].unique()))
                v = au
                if conf_only:
                    v = v[v["confidentiality"] == "Confidential"]
                if acts:
                    v = v[v["action"].isin(acts)]
                if roles:
                    v = v[v["role"].isin(roles)]
                m = st.columns(3)
                m[0].metric("Events", len(v))
                m[1].metric("Confidential accesses", int(((au["confidentiality"] == "Confidential") & au["action"].isin(["view", "download"])).sum()))
                m[2].metric("Downloads", int((au["action"] == "download").sum()))
                st.dataframe(v, hide_index=True, height=360)
                st.download_button("Download audit log (CSV)", v.to_csv(index=False).encode(), "audit_log.csv")


# ------------------------------------------------------------------------ dashboard
def page_dashboard(ds, role):
    st.title("📊 Analytics Dashboard")
    tabs = st.tabs(["Student performance", "Courses", "Student surveys", "Cohorts & progression", "💬 Survey comments", "📌 Do quality actions work?"])
    summary = calc("summary", ds, ds.key)

    with tabs[0]:
        tt = calc("term_table", ds, ds.key)
        c = st.columns(2)
        g = tt.groupby(["cohort_year", "term_order", "term"])["term_gpa"].mean().reset_index()
        g["cohort_year"] = g["cohort_year"].astype(str)
        c[0].plotly_chart(fig_layout(px.line(g.sort_values("term_order"), x="term", y="term_gpa", color="cohort_year",
                                             markers=True, title="Mean term GPA by cohort",
                                             color_discrete_sequence=PALETTE)), key="pf_cohort")
        c[1].plotly_chart(fig_layout(px.histogram(summary.dropna(subset=["gpa"]), x="gpa", nbins=30,
                                                  title="Distribution of cumulative GPA",
                                                  color_discrete_sequence=[PALETTE[0]]).add_vline(
            x=ds.bylaws.probation_gpa, line_dash="dash", line_color="#dc2626",
            annotation_text="probation line")), key="pf_hist")
        c = st.columns(2)
        st_ = summary["standing"].value_counts().reset_index()
        c[0].plotly_chart(fig_layout(px.bar(st_, x="standing", y="count", title="Academic standing",
                                            color_discrete_sequence=[PALETTE[1]])), key="pf_standing")
        ld = calc("load", ds, ds.key)
        fig = go.Figure(go.Bar(x=ld["load_band"].astype(str), y=ld["mean_term_gpa"], marker_color=PALETTE[2],
                               text=[f"{x:.0%} had a fail" for x in ld["share_with_fail"]]))
        fig.update_layout(title="Term GPA by credit load (hours registered)", yaxis_title="mean term GPA")
        c[1].plotly_chart(fig_layout(fig), key="pf_load")
        st.markdown("**Early-warning list** – active students under probation or with a falling GPA")
        warn = summary[(summary["status"] == "Active") & (summary["gpa"] < ds.bylaws.probation_gpa)]
        st.dataframe(warn[["student_id", "cohort_year", "gpa", "earned_credits", "open_failures", "standing"]]
                     .sort_values("gpa"), hide_index=True, height=260,
                     column_config={"gpa": st.column_config.NumberColumn("cum. GPA", format="%.2f")})

    with tabs[1]:
        cs = calc("course_stats", ds, ds.key)
        c = st.columns(2)
        top = cs.head(15).iloc[::-1]
        c[0].plotly_chart(fig_layout(px.bar(top, x=top["fail_rate"] * 100, y="course_id", orientation="h",
                                            hover_data=["name", "enrollments"], title="Highest failure rates (%)",
                                            color_discrete_sequence=[PALETTE[3]]).update_xaxes(title="% failed"), 460),
                          key="cr_fail")
        c[1].plotly_chart(fig_layout(px.scatter(cs, x="mean_gp", y=cs["fail_rate"] * 100, size="enrollments",
                                                color="dept", hover_name="course_id", hover_data=["name"],
                                                title="Difficulty map: mean grade vs failure rate",
                                                color_discrete_sequence=PALETTE).update_yaxes(title="% failed"), 460),
                          key="cr_scatter")
        c = st.columns(2)
        hm = cs.assign(level=cs["level"].astype(str)).groupby(["dept", "level"])["fail_rate"].mean().reset_index()
        hm = hm.pivot(index="dept", columns="level", values="fail_rate") * 100
        c[0].plotly_chart(fig_layout(px.imshow(hm, color_continuous_scale="Reds", aspect="auto", text_auto=".1f",
                                               title="Mean failure rate (%) by department and level")), key="cr_heat")
        sel = c[1].selectbox("Grade distribution for", ["All courses"] + list(cs["course_id"]), key="cr_sel")
        gd = A.grade_distribution(ds, None if sel == "All courses" else sel)
        c[1].plotly_chart(fig_layout(px.bar(gd, x="grade", y="count", color_discrete_sequence=[PALETTE[0]],
                                            title=f"Grades – {sel}"), 330), key="cr_gd")
        show, cfgc = pct(cs, ["pass_rate", "fail_rate", "dfw_rate", "repeat_share"])
        st.dataframe(show, hide_index=True, height=300, column_config=cfgc)

    with tabs[2]:
        sc = calc("survey_courses", ds, ds.key)
        if sc.empty:
            st.info("No survey data in this dataset.")
        else:
            items = [c for c in ["q_teaching", "q_materials", "q_assessment", "q_workload", "q_overall"] if c in sc]
            c = st.columns(2)
            means = ds.surveys[items].mean().rename(lambda x: x.replace("q_", "").title()).reset_index()
            means.columns = ["item", "mean rating"]
            c[0].plotly_chart(fig_layout(px.bar(means, x="item", y="mean rating", range_y=[1, 5],
                                                title="Average rating per survey item (1-5)",
                                                color_discrete_sequence=[PALETTE[4]])), key="sv_items")
            fig = px.scatter(sc, x="q_overall", y=sc["pass_rate"] * 100, size="responses", color="dept" if "dept" in sc else None,
                             hover_name="course_id", hover_data=["name"],
                             title="Student rating vs pass rate (per course)", color_discrete_sequence=PALETTE)
            fig.update_yaxes(title="% passed")
            c[1].plotly_chart(fig_layout(fig), key="sv_scatter")
            r = sc[["q_overall", "pass_rate"]].corr().iloc[0, 1]
            st.caption(f"Correlation between course rating and pass rate: **{r:.2f}**.")
            worst = sc.sort_values("q_overall").head(8)[["course_id", "name", "responses"] + items]
            st.markdown("**Lowest-rated courses**")
            st.dataframe(worst, hide_index=True, column_config={i: st.column_config.NumberColumn(format="%.2f") for i in items})
            ins = calc("instructors", ds, ds.key)
            if not ins.empty:
                st.markdown("**Instructor comparison** (anonymised IDs)")
                st.dataframe(ins, hide_index=True, height=300, column_config={
                    "overall": st.column_config.NumberColumn(format="%.2f"),
                    "teaching": st.column_config.NumberColumn(format="%.2f"),
                    "mean_gp": st.column_config.NumberColumn("mean grade pts", format="%.2f"),
                    "fail_rate": st.column_config.NumberColumn("fail rate", format="percent")})

    with tabs[3]:
        co = calc("cohorts", ds, ds.key)
        co["cohort_year"] = co["cohort_year"].astype(str)
        long = co.melt(id_vars="cohort_year", value_vars=["graduated", "withdrawn", "probation"], var_name="outcome")
        long["value"] = long["value"] * 100
        st.plotly_chart(fig_layout(px.bar(long, x="cohort_year", y="value", color="outcome", barmode="group",
                                          title="Cohort outcomes (% of cohort)", color_discrete_sequence=PALETTE)),
                        key="co_out")
        show, cfgc = pct(co, ["graduated", "withdrawn", "probation"])
        st.dataframe(show, hide_index=True, column_config={**cfgc, "mean_gpa": st.column_config.NumberColumn(format="%.2f"),
                                                          "avg_earned": st.column_config.NumberColumn("avg earned credits", format="%.1f")})
        st.plotly_chart(fig_layout(px.scatter(summary, x="earned_credits", y="gpa", color="status", opacity=0.6,
                                              title="Credits earned vs cumulative GPA",
                                              color_discrete_sequence=PALETTE)), key="co_scatter")

    with tabs[4]:
        cm = calc("comments", ds, ds.key)
        if not cm.get("ok"):
            st.info(cm["message"])
        else:
            d = cm["comments"]
            v = cm["validation"]
            k = st.columns(4)
            k[0].metric("Comments analysed", f"{len(d):,}")
            k[1].metric("Negative", f"{(d['label'] == 'Negative').mean():.0%}")
            k[2].metric("Positive", f"{(d['label'] == 'Positive').mean():.0%}")
            k[3].metric("Sentiment vs stars (Spearman)", f"{v['spearman']:.2f}",
                        help="Validation: the sentiment score should rise with the star rating given in the same survey.")
            c = st.columns(2)
            c[0].plotly_chart(fig_layout(px.bar(v["by_star"], x="q_overall", y="sentiment", title="Validation: mean sentiment by star rating",
                                                color_discrete_sequence=[PALETTE[4]]).update_xaxes(title="overall rating (1-5)")), key="cm_val")
            th = cm["themes"].assign(negative_share=lambda x: x["negative_share"] * 100)
            c[1].plotly_chart(fig_layout(px.bar(th, x="theme", y="negative_share", text="comments",
                                                title="Share of negative comments by theme (n = comments)",
                                                color_discrete_sequence=[PALETTE[3]]).update_yaxes(title="% negative")), key="cm_theme")
            st.markdown("**Courses ranked by share of negative comments**")
            cc = cm["courses"].assign(negative_share=lambda x: x["negative_share"] * 100)
            st.dataframe(cc.head(15), hide_index=True, height=320, column_config={
                "negative_share": st.column_config.NumberColumn("% negative", format="%.0f%%"),
                "mean_sentiment": st.column_config.NumberColumn(format="%.2f"),
                "example": st.column_config.TextColumn(width="large")})
            st.markdown("**Topics discovered without any labels** (NMF on TF-IDF)")
            st.dataframe(cm["topics"], hide_index=True)
            f = st.columns(2)
            course = f[0].selectbox("Read comments for course", ["(all)"] + sorted(d["course_id"].unique()), key="cm_course")
            lab = f[1].selectbox("Sentiment", ["(all)", "Negative", "Neutral", "Positive"], key="cm_label")
            r = d if course == "(all)" else d[d["course_id"] == course]
            r = r if lab == "(all)" else r[r["label"] == lab]
            st.dataframe(r[["course_id", "term", "q_overall", "label", "sentiment", "comment"]].head(200), hide_index=True, height=260)
            st.caption("Lexicon-based sentiment (English plus a few Arabic words) with negation handling; extend the lexicon in "
                       "qa_system/comments.py for other wording. Comments are anonymous.")

    with tabs[5]:
        im = calc("impact", ds, ds.key)
        if not im.get("ok"):
            st.info(im["message"])
        else:
            st.write(f"{im['plans']} documented improvement plans. For courses that triggered a concern (low rating or high "
                     "failure), we compare the change in the **next term** with and without a plan. Both groups start from a "
                     "low baseline, which controls for regression to the mean.")
            sm = im["summary"]
            for _, r in sm.iterrows():
                c = st.columns([2, 1, 1, 1, 2])
                c[0].markdown(f"**{r['outcome']}** - trigger: {r['trigger']}")
                c[1].metric("With plan", f"{r['change_with_plan']:+.2f}", f"n={int(r['n_with_plan'])}", delta_color="off")
                c[2].metric("Without plan", f"{r['change_without_plan']:+.2f}", f"n={int(r['n_without_plan'])}", delta_color="off")
                c[3].metric("Difference", "n/a" if pd.isna(r["difference"]) else f"{r['difference']:+.2f}",
                            "" if pd.isna(r["p_value"]) else f"p={r['p_value']:.3g}", delta_color="off")
                (c[4].success if r["verdict"].startswith("Plans") else c[4].info)(
                    r["verdict"] + ("" if pd.isna(r["ci_low"]) else f" (95% CI {r['ci_low']:+.2f} to {r['ci_high']:+.2f})"))
            ok = sm.dropna(subset=["difference"])
            if len(ok):
                fig = go.Figure(go.Bar(x=ok["outcome"], y=ok["difference"], marker_color=PALETTE[0],
                                       error_y=dict(type="data", symmetric=False, array=ok["ci_high"] - ok["difference"],
                                                    arrayminus=ok["difference"] - ok["ci_low"])))
                fig.add_hline(y=0, line_dash="dash")
                fig.update_layout(title="Extra next-term change associated with an improvement plan (95% CI)")
                st.plotly_chart(fig_layout(fig, 320), key="im_bar")
            with st.expander("Case list"):
                name = st.selectbox("Outcome", list(im["cases"]), key="im_case")
                cs_ = im["cases"][name]
                st.dataframe(cs_[["course_id", "term", "action", "delta"]].rename(columns={"action": "has plan", "delta": "next-term change"}),
                             hide_index=True, height=260)
            st.caption("Observational evidence, not proof: courses may get a plan for reasons that also affect their future. "
                       "A failed-to-detect result means the data cannot show an effect, not that none exists.")


# ------------------------------------------------------------------------- patterns
def page_patterns(ds, role):
    st.title("🧩 Performance & Course-Sequence Patterns")
    st.caption("Data-mining results: clustering, association rules, sequential patterns and hypothesis tests.")
    tabs = st.tabs(["Student patterns", "Prerequisite carry-over", "Risky co-enrolments", "Does course order matter?",
                    "Frequent course paths", "🚨 Early warning"])

    with tabs[0]:
        k = st.slider("Number of student patterns (k-means)", 3, 6, 4)
        feats, prof = calc("clusters", ds, ds.key, k)
        c = st.columns([3, 2])
        c[0].plotly_chart(fig_layout(px.scatter(feats, x="pc1", y="pc2", color="pattern", opacity=0.7,
                                                hover_data=["student_id", "mean_term_gpa", "failures"],
                                                title="Students projected on the first two principal components",
                                                color_discrete_sequence=PALETTE), 440), key="pt_clu")
        c[1].markdown("**Pattern profiles** (cluster averages)")
        c[1].dataframe(prof.round(2).set_index("pattern").T, height=330)
        st.markdown("""- **High achievers** – strong from term one and stable.
- **At-risk** – low GPA, many failures: candidates for early intervention.
- **Improvers / Declining / Steady** – defined by the slope of term GPA over time.""")
        line = calc("term_table", ds, ds.key).merge(feats[["student_id", "pattern"]], on="student_id")
        line["idx"] = line.groupby("student_id").cumcount() + 1
        tr = line.groupby(["pattern", "idx"])["term_gpa"].mean().reset_index()
        st.plotly_chart(fig_layout(px.line(tr[tr["idx"] <= 8], x="idx", y="term_gpa", color="pattern", markers=True,
                                           title="Average GPA trajectory by pattern (n-th term of study)",
                                           color_discrete_sequence=PALETTE).update_xaxes(title="term of study")),
                        key="pt_traj")

    with tabs[1]:
        pr = calc("prereq", ds, ds.key)
        if pr.empty:
            st.info("Not enough prerequisite pairs with sufficient data.")
        else:
            st.write("How much does the grade earned in a prerequisite carry over to the follow-on course? "
                     "A large gap means weak prerequisite performance is a strong warning sign.")
            top = pr.head(15)
            fig = go.Figure()
            fig.add_bar(x=top["prerequisite"] + " → " + top["course"], y=top["gp_if_prereq_high"],
                        name="prereq grade ≥ B", marker_color=PALETTE[1])
            fig.add_bar(x=top["prerequisite"] + " → " + top["course"], y=top["gp_if_prereq_low"],
                        name="prereq grade < C", marker_color=PALETTE[3])
            fig.update_layout(barmode="group", title="Mean grade points in the follow-on course", yaxis_title="grade points")
            st.plotly_chart(fig_layout(fig), key="pr_bar")
            show, cfgc = pct(pr, ["fail_if_prereq_low", "fail_if_prereq_high"])
            st.dataframe(show, hide_index=True, height=300, column_config={
                **cfgc, **{c: st.column_config.NumberColumn(format="%.2f") for c in
                           ["correlation", "gp_if_prereq_high", "gp_if_prereq_low", "gap"]}})

    with tabs[2]:
        rk = calc("coenroll", ds, ds.key, 30)
        st.write("Association rules **{A in the same term} → {B is failed}**. *Lift* > 1 means B fails more often "
                 "than usual when A is registered together with it.")
        c = st.columns(3)
        min_lift = c[0].slider("Minimum lift", 1.0, 3.0, 1.3, 0.1)
        sig = c[1].checkbox("Only statistically significant (p < 0.05)", value=True)
        min_n = c[2].slider("Minimum co-enrolments", 30, 150, 30, 10)
        r = rk[(rk["lift"] >= min_lift) & (rk["co_enrolments"] >= min_n)]
        if sig:
            r = r[r["p_value"] < 0.05]
        show, cfgc = pct(r, ["support", "confidence", "baseline_fail", "fail_without"])
        st.dataframe(show, hide_index=True, height=340, column_config={
            **cfgc, "lift": st.column_config.NumberColumn(format="%.2f"),
            "p_value": st.column_config.NumberColumn("p-value", format="%.4f"),
            "excess": None})
        ld = calc("load", ds, ds.key)
        st.markdown("**Overload effect** – term GPA and share of student-terms with at least one failed course")
        ld2 = ld.assign(share_with_fail=ld["share_with_fail"] * 100)
        st.dataframe(ld2, hide_index=True, column_config={
            "mean_term_gpa": st.column_config.NumberColumn(format="%.2f"),
            "share_with_fail": st.column_config.NumberColumn("% with a fail", format="%.1f%%")})

    with tabs[3]:
        od = calc("order", ds, ds.key, 25)
        st.write("Is the grade in course **B** different when course **A** was taken in an earlier term? Compared "
                 "after adjusting for each student's general level (grade in B minus the student's mean grade in "
                 "their other courses). *q-value* controls for the many pairs tested (Benjamini–Hochberg).")
        qmax = st.slider("Maximum q-value", 0.01, 0.5, 0.1, 0.01)
        r = od[od["q_value"] <= qmax] if not od.empty else od
        if r.empty:
            st.info("No significant course-order effects at this threshold.")
        else:
            st.dataframe(r, hide_index=True, height=360, column_config={
                "adjusted_effect": st.column_config.NumberColumn("adj. effect (grade pts)", format="%+.2f"),
                "mean_gp_before": st.column_config.NumberColumn(format="%.2f"),
                "mean_gp_not_before": st.column_config.NumberColumn(format="%.2f"),
                "p_value": st.column_config.NumberColumn(format="%.4f"),
                "q_value": st.column_config.NumberColumn(format="%.4f")})
            st.caption("This is observational data: a positive effect suggests – but does not prove – that the "
                       "order helps. Use it to propose pilot changes to the study plan.")

    with tabs[4]:
        c = st.columns(2)
        sup = c[0].slider("Minimum support", 0.02, 0.2, 0.05, 0.01)
        sets = calc("sets", ds, ds.key, sup, 3)
        c[0].markdown("**Courses often registered in the same term** (Apriori)")
        if not sets.empty:
            s2, cf = pct(sets.head(40), ["support"])
            c[0].dataframe(s2, hide_index=True, height=360, column_config={
                **cf, "mean_term_gpa": st.column_config.NumberColumn("mean term GPA", format="%.2f")})
        seq = calc("sequences", ds, ds.key, 0.04)
        c[1].markdown("**Sequential patterns**: course A in one term → course B in the next enrolled term")
        if not seq.empty:
            s3, cf = pct(seq.head(40), ["support", "confidence"])
            c[1].dataframe(s3, hide_index=True, height=360, column_config={
                **cf, "lift": st.column_config.NumberColumn(format="%.2f")})

    with tabs[5]:
        kk = st.radio("Use the first … terms of study", [1, 2, 3], index=1, horizontal=True)
        ew = calc("early", ds, ds.key, kk)
        if not ew.get("ok"):
            st.info(ew["message"])
        else:
            m = ew["metrics"]
            c = st.columns(5)
            c[0].metric("Predictive power (AUC)", f"{m['auc']:.2f}", f"GBM {m['auc_gbm']:.2f} · MLP {m['auc_mlp']:.2f}", delta_color="off",
                        help="Cross-validated. 0.5 = chance, 1.0 = perfect.")
            c[1].metric("Students who later struggled", f"{m['base_rate']:.0%}", f"of {m['n_labelled']} resolved", delta_color="off")
            c[2].metric("Precision in riskiest 20%", f"{m['precision_top20']:.0%}")
            c[3].metric("Share of strugglers caught", f"{m['recall_top20']:.0%}")
            c[4].metric("Lift over random", f"{m['lift_top20']:.1f}x")
            st.caption("Struggle = withdrew, or GPA after the first terms below the probation line. Features use only the first "
                       f"{kk} term(s); scores for labelled students are out-of-fold, so they are honest estimates.")
            c = st.columns(2)
            fpr, tpr = ew["roc"]
            fig = go.Figure(go.Scatter(x=fpr, y=tpr, mode="lines", name="model", line=dict(color=PALETTE[0], width=3)))
            fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="#94a3b8"), name="chance")
            fig.update_layout(title="ROC curve (cross-validated)", xaxis_title="false positive rate", yaxis_title="true positive rate")
            c[0].plotly_chart(fig_layout(fig, 340), key="ew_roc")
            imp = ew["importance"].reset_index()
            imp.columns = ["feature", "effect on risk (log-odds per SD)"]
            c[1].plotly_chart(fig_layout(px.bar(imp, x="effect on risk (log-odds per SD)", y="feature", orientation="h",
                                                title="What raises or lowers the risk",
                                                color_discrete_sequence=[PALETTE[3]]), 340), key="ew_imp")
            sc = ew["scores"]
            act = sc[sc["status"] == "Active"].sort_values("risk", ascending=False)
            band = st.multiselect("Risk band", ["High", "Medium", "Low"], default=["High"])
            show = act[act["risk_band"].isin(band)][["student_id", "risk", "risk_band", "mean_early_gpa", "early_fails",
                                                     "early_repeats", "main_drivers"]]
            st.markdown(f"**Active students to contact ({len(show)})**")
            st.dataframe(show, hide_index=True, height=320, column_config={
                "risk": st.column_config.ProgressColumn("risk", min_value=0, max_value=1, format="%.2f"),
                "mean_early_gpa": st.column_config.NumberColumn("early GPA", format="%.2f")})
            st.download_button("Download list (CSV)", show.to_csv(index=False).encode(), "early_warning.csv")


# -------------------------------------------------------------------------- advisor
def page_advisor(ds, role):
    bl = ds.bylaws
    st.title("🧭 Academic Advisor")
    summary = calc("summary", ds, ds.key)
    model = get_model(ds, ds.key)
    risk = calc("coenroll", ds, ds.key, 30)

    pool = summary[summary["status"].isin(["Active", ""]) & (summary["earned_credits"] < bl.total_credits)]
    pool = pool.sort_values("student_id")
    labels = {f"{r.student_id} · cohort {r.cohort_year} · GPA {r.gpa:.2f} · {int(r.earned_credits)} cr": r.student_id
              for r in pool.dropna(subset=["gpa"]).itertuples()}
    if not labels:
        st.info("No active students with a transcript.")
        return
    choice = st.selectbox("Student (type to search)", list(labels), index=min(10, len(labels) - 1))
    sid = labels[choice]
    srow = summary[summary["student_id"] == sid].iloc[0]
    remaining = int(srow["credits_to_graduate"])
    cap = bl.max_credits(srow["gpa"], remaining)
    c = st.columns(5)
    c[0].metric("Cumulative GPA", f"{srow['gpa']:.2f}")
    c[1].metric("Standing", srow["standing"])
    c[2].metric("Credits earned", f"{int(srow['earned_credits'])} / {bl.total_credits}")
    c[3].metric("Max load (bylaws)", f"{cap} cr")
    c[4].metric("Open failures", int(srow["open_failures"]))

    has_tt = len(ds.timetable) > 0
    with st.expander("🗓️ Lecture timetable & time preferences", expanded=False):
        if not has_tt:
            st.info("No timetable.csv in this dataset – plans are not checked for lecture clashes.")
        tc = st.columns(3)
        use_tt = tc[0].checkbox("Avoid lecture clashes (pick one section per course)", value=has_tt, disabled=not has_tt)
        blocked = set(tc[1].multiselect("Days I cannot attend", TT.DAY_ORDER[:6], disabled=not has_tt))
        early_lbl = tc[2].selectbox("Earliest start time", ["Any", "09:00", "10:00", "11:00", "12:00"], disabled=not has_tt)
        earliest = None if early_lbl == "Any" else int(early_lbl[:2]) * 60
        tt_kw = dict(use_timetable=use_tt, blocked_days=blocked or None, earliest=earliest)
    tabs = st.tabs(["Recommendation", "Scenarios", "Transcript & progress", "How it works", "🎓 Degree plan to graduation"])
    default_season = AD.next_season(ds)

    with tabs[0]:
        c = st.columns(4)
        seasons = ["Fall", "Spring"] + (["Summer"] if bl.summer_enabled else [])
        season = c[2].selectbox("Semester", seasons, index=seasons.index(default_season))
        cap_s = bl.max_credits(srow["gpa"], remaining, season)
        lo = min(bl.min_load, cap_s)
        target = c[0].slider("Credit hours to register", lo if lo < cap_s else 1, cap_s, cap_s,
                             help="Summer load is limited by the bylaws." if season == "Summer" else None)
        weight = c[1].slider("GPA focus ↔ degree progress", 0.0, 2.0, 0.5, 0.1,
                             help="0 = purely maximise cumulative GPA. Higher values favour required courses that "
                                  "unlock many later courses.")
        elig, _ = AD.candidates(ds, model, sid, season, target, set())
        opts = {f"{e.course_id} – {e.name}": e.course_id for e in elig}
        forced = c[3].multiselect("Must include", list(opts))
        excluded = st.multiselect("Exclude these courses (e.g. student preference)", list(opts))
        plan = AD.recommend(ds, model, sid, target, weight, season, {opts[f] for f in forced},
                            {opts[x] for x in excluded}, **tt_kw)
        if plan.selected:
            m = st.columns(4)
            m[0].metric("Projected cumulative GPA", f"{plan.projected_gpa:.2f}",
                        f"{plan.projected_gpa - plan.gpa_now:+.2f}")
            m[1].metric("90% range", f"{plan.gpa_low:.2f} – {plan.gpa_high:.2f}")
            m[2].metric("Credits registered", f"{plan.credits} of {plan.target}")
            m[3].metric("Eligible courses considered", len(elig))
            tbl = AD.plan_table(plan, ds)
            st.dataframe(tbl, hide_index=True, column_config={
                "P(pass)": st.column_config.ProgressColumn("P(pass)", min_value=0, max_value=1, format="percent"),
                "GPA effect": st.column_config.NumberColumn("GPA effect", format="%+.3f"),
                "Why": st.column_config.TextColumn(width="large")})
            for w in AD.risky_pairs_in_plan(plan, risk):
                st.warning("⚠️ Risky combination: " + w)
            for n in plan.notes:
                st.info(n)
            fig = px.bar(tbl.sort_values("GPA effect"), x="GPA effect", y="Course", orientation="h", color="Type",
                         title="Effect of each course on the cumulative GPA (if the expected grade is achieved)",
                         color_discrete_sequence=PALETTE)
            st.plotly_chart(fig_layout(fig, 320), key="adv_bar")
            if any(c.section is not None for c in plan.selected):
                st.markdown("**Weekly timetable**")
                st.dataframe(TT.weekly_grid([(c.course_id, c.section) for c in plan.selected]), height=210)
            st.download_button("Download plan (CSV)", tbl.to_csv(index=False).encode(), f"plan_{sid}.csv")
            with st.expander("Other eligible courses (not selected)"):
                oth = pd.DataFrame([{"Course": o.course_id, "Title": o.name, "Credits": o.credits,
                                     "Expected": f"{bl.letter_for_points(o.exp_points)} ({o.exp_points:.2f})",
                                     "P(pass)": o.p_pass, "Why": o.reason} for o in plan.others])
                st.dataframe(oth, hide_index=True, column_config={
                    "P(pass)": st.column_config.ProgressColumn("P(pass)", min_value=0, max_value=1, format="percent")})
        else:
            for n in plan.notes:
                st.info(n)

    with tabs[1]:
        st.write("Same student and credit load, three different priorities:")
        rows, plans = [], {}
        for name, w in [("Maximum GPA", 0.0), ("Balanced", 0.5), ("Fastest degree progress", 2.0)]:
            p = AD.recommend(ds, model, sid, target, w, season, {opts[f] for f in forced}, {opts[x] for x in excluded},
                             **tt_kw)
            plans[name] = p
            rows.append({"Scenario": name, "Courses": ", ".join(c.course_id for c in p.selected),
                         "Credits": p.credits, "Projected GPA": p.projected_gpa,
                         "5th pct": p.gpa_low, "95th pct": p.gpa_high,
                         "Required courses": sum(1 for c in p.selected if bl.is_required(c.course_id)),
                         "Repeats": sum(1 for c in p.selected if c.kind != "new")})
        sc = pd.DataFrame(rows)
        st.dataframe(sc, hide_index=True, column_config={
            k: st.column_config.NumberColumn(format="%.2f") for k in ["Projected GPA", "5th pct", "95th pct"]})
        fig = go.Figure(go.Bar(x=sc["Scenario"], y=sc["Projected GPA"], marker_color=PALETTE[:3],
                               error_y=dict(type="data", symmetric=False, array=sc["95th pct"] - sc["Projected GPA"],
                                            arrayminus=sc["Projected GPA"] - sc["5th pct"])))
        fig.add_hline(y=srow["gpa"], line_dash="dash", annotation_text="current GPA")
        fig.update_layout(title="Projected cumulative GPA by scenario (with 90% range)", yaxis_range=[0, 4])
        st.plotly_chart(fig_layout(fig, 340), key="adv_scen")

    with tabs[2]:
        e = ds.enr[ds.enr["student_id"] == sid].sort_values(["term_order", "course_id"])
        tt = calc("term_table", ds, ds.key)
        tt = tt[tt["student_id"] == sid]
        c = st.columns(2)
        fig = go.Figure()
        fig.add_scatter(x=tt["term"], y=tt["term_gpa"], name="Term GPA", mode="lines+markers")
        fig.add_scatter(x=tt["term"], y=tt["cum_gpa"], name="Cumulative GPA", mode="lines+markers")
        fig.add_hline(y=bl.probation_gpa, line_dash="dot", line_color="#dc2626")
        fig.update_layout(title="GPA trajectory", yaxis_range=[0, 4])
        c[0].plotly_chart(fig_layout(fig), key="adv_traj")
        cp = A.category_progress(ds, sid)
        fig = go.Figure()
        fig.add_bar(y=cp["name"], x=cp["earned"], orientation="h", name="earned", marker_color=PALETTE[1])
        fig.add_bar(y=cp["name"], x=cp["remaining"], orientation="h", name="remaining", marker_color="#e2e8f0")
        fig.update_layout(barmode="stack", title="Bylaw requirement progress (credits)")
        c[1].plotly_chart(fig_layout(fig), key="adv_cat")
        e = e.assign(Course=e["course_id"].map(bl.name))
        st.dataframe(e[["term", "course_id", "Course", "credits", "grade", "attempt_no"]], hide_index=True, height=300)

    with tabs[3]:
        mt = model.metrics
        c = st.columns(4)
        c[0].metric("Model MAE (grade pts)", f"{mt['mae']:.2f}", f"{mt['mae'] - mt['baseline_mae']:+.2f} vs course average",
                    delta_color="inverse")
        c[1].metric("Model RMSE", f"{mt['rmse']:.2f}")
        c[2].metric("Training rows", f"{mt['n_train']:,}")
        c[3].metric("Held-out rows (last 2 terms)", f"{mt['n_test']:,}")
        imp = model.importance.reset_index()
        imp.columns = ["feature", "MAE increase when shuffled"]
        st.plotly_chart(fig_layout(px.bar(imp.iloc[::-1], x="MAE increase when shuffled", y="feature", orientation="h",
                                          title="What drives the predicted grade (permutation importance)",
                                          color_discrete_sequence=[PALETTE[0]]), 400), key="adv_imp")
        st.markdown(f"""
**Pipeline**
1. **Eligibility from the bylaws** – prerequisites passed, course offered in the chosen semester, minimum earned
   credits met, not already passed. Failed required courses are *mandatory repeats*; courses graded below C may be
   repeated (latest grade replaces the old one, capped at B).
2. **Grade prediction** – gradient-boosted trees using prior GPA, last-term GPA, GPA in the same department,
   grades in the course's prerequisites, course difficulty, credits, load and high-school score. Validated on the last
   two terms (not shuffled).
3. **Optimisation** – exact knapsack over credit hours (max load {cap} for this student) that maximises
   `GPA' = (QP + ΣΔQP) / (QH + ΣΔQH)` using Dinkelbach's method, plus an optional progress bonus for courses that unlock
   many required courses, an elective-credit cap and a cap on voluntary repeats.
4. **Uncertainty** – 1,500 Monte-Carlo draws of each grade around its prediction give the 90% range.
5. **Safety checks** – warns when the plan contains a course pair that historically fails more often together.

Predictions are decision support for a human advisor, not a guarantee.""")

    with tabs[4]:
        st.write("A full roadmap from the next term to graduation. Each term is planned with the advisor, then the expected "
                 "grades update the GPA, the credit-load limit and the prerequisites for the following term.")
        c = st.columns(3)
        strat = c[0].selectbox("Strategy", list(PL.STRATEGIES), index=1)
        per_term = c[1].slider("Preferred credits per term (capped by bylaws each term)", 9, 18, 18, key="dp_load")
        summer = c[2].checkbox("Use summer terms", value=False, disabled=not bl.summer_enabled,
                               help=f"Summer: max {bl.summer_max} credits, only courses offered in summer.")
        with st.spinner("Planning every term…"):
            plans = {n: PL.plan_degree(ds, model, sid, n, per_term, use_summer=summer,
                                       blocked_days=tt_kw["blocked_days"] if use_tt else None,
                                       earliest=earliest if use_tt else None)
                     for n in PL.STRATEGIES}
        dp = plans[strat]
        k = st.columns(5)
        k[0].metric("Expected graduation", dp.terms[-1].label if dp.graduates and dp.terms else "Not within horizon")
        k[1].metric("Study terms to go", dp.n_terms, f"minimum possible {dp.min_terms}" if dp.min_terms is not None else None,
                    delta_color="off")
        k[2].metric("Projected final GPA", f"{dp.final_gpa:.2f}", f"{dp.final_gpa - srow['gpa']:+.2f}")
        k[3].metric("Credits remaining", remaining)
        k[4].metric("Bylaw requirement", "All met" if dp.graduates else "Not met")
        for n in dp.notes:
            st.warning(n)
        if dp.terms:
            tbl = PL.plan_table(dp, bl)
            st.dataframe(tbl, hide_index=True, column_config={
                "Projected cum. GPA": st.column_config.NumberColumn(format="%.2f")})
            cr = PL.course_rows(dp, bl)
            if not cr.empty:
                g = cr.groupby(["Term", "Category"], sort=False)["Credits"].sum().reset_index()
                fig = px.bar(g, x="Term", y="Credits", color="Category", color_discrete_sequence=PALETTE,
                             title="Credits per planned term by requirement category")
                st.plotly_chart(fig_layout(fig, 340), key="dp_bar")
                if has_tt and use_tt:
                    pick = st.selectbox("Weekly timetable for", [t.label for t in dp.terms if t.courses], key="dp_term")
                    tp = next(t for t in dp.terms if t.label == pick)
                    st.dataframe(TT.weekly_grid([(c.course_id, c.section) for c in tp.courses]), height=210)
                with st.expander("Course-by-course roadmap"):
                    st.dataframe(cr, hide_index=True, column_config={
                        "P(pass)": st.column_config.ProgressColumn("P(pass)", min_value=0, max_value=1, format="percent")})
                st.download_button("Download roadmap (CSV)", cr.to_csv(index=False).encode(), f"roadmap_{sid}.csv")
        st.markdown("**Strategy comparison**")
        cmp = pd.DataFrame([{"Strategy": n, "Graduates": "Yes" if p.graduates else "No", "Terms": p.n_terms,
                             "Final GPA": p.final_gpa, "Peak credits/term": max([t.credits for t in p.terms] or [0])}
                            for n, p in plans.items()])
        st.dataframe(cmp, hide_index=True, column_config={"Final GPA": st.column_config.NumberColumn(format="%.2f")})
        st.caption("Grades are the model's expected values; the roadmap is decision support and should be re-planned "
                   "each term with real results.")


# ------------------------------------------------------------------------ backtest
@st.cache_resource(show_spinner=False)
def cached_backtest(_ds, key: str, n_terms: int, weight: float, max_students: int):
    return run_backtest(_ds, n_terms, weight, max_students)


def page_backtest(ds, role):
    st.title("🧪 Advisor Backtest (walk-forward validation)")
    st.markdown("""Does the advisor really help? For each past term the model is **retrained only on earlier data**, then asked
what it would have recommended for the same credit hours and season. The advice is compared with what students
actually registered and earned.""")
    c = st.columns(4)
    n_terms = c[0].slider("Past terms to test", 1, 4, 2)
    weight = c[1].slider("GPA focus ↔ degree progress", 0.0, 2.0, 0.5, 0.1, key="bt_w")
    n_stu = c[2].slider("Max students per term", 50, 500, 200, 50)
    run = c[3].button("▶ Run backtest", type="primary")
    key = (n_terms, weight, n_stu)
    if run:
        bar = st.progress(0.0, "Starting…")
        res = run_backtest(ds, n_terms, weight, n_stu, progress=lambda f, m: bar.progress(min(f, 1.0), m))
        bar.empty()
        st.session_state["bt"] = (ds.key, key, res)
    saved = st.session_state.get("bt")
    if not saved or saved[0] != ds.key:
        st.info("Press **Run backtest** (about 10 seconds per term).")
        return
    _, used, res = saved
    S, C, m = res["students"], res["courses"], res["summary"]
    if S.empty:
        st.warning("Not enough history to backtest.")
        return
    st.caption(f"{m['students']} student-terms · {m['course_rows']} real course grades · settings {used}")

    st.subheader("1. Is the grade prediction trustworthy? (observed)")
    k = st.columns(4)
    k[0].metric("Grade error (MAE, grade pts)", f"{m['mae']:.2f}", f"{m['mae'] - m['baseline_mae']:+.2f} vs course average",
                delta_color="inverse")
    k[1].metric("Within-student ranking (Spearman)", f"{m['mean_spearman']:.2f}",
                help="How well the model orders a student's courses from best to worst grade.")
    k[2].metric("Term-GPA projection error", f"{m['gpa_projection_mae']:.2f}",
                help="|model-projected cumulative GPA − real cumulative GPA| for the student's own plan.")
    k[3].metric("Bylaw violations in advice", m["violations"], f"{m['plans_with_violation']} plans")
    fig = px.scatter(C.sample(min(len(C), 1200), random_state=0), x="predicted", y="actual", opacity=0.4,
                     title="Predicted vs actual grade points (held-out terms)", color_discrete_sequence=[PALETTE[0]])
    fig.add_shape(type="line", x0=0, y0=0, x1=4, y1=4, line=dict(dash="dash", color="#64748b"))
    st.plotly_chart(fig_layout(fig, 340), key="bt_sc")

    st.subheader("2. Do the courses it picks do better? (observed)")
    k = st.columns(3)
    k[0].metric("Courses advisor keeps vs drops", f"{m['paired_diff']:+.2f} grade pts",
                f"paired over {m['paired_n']} students, p={m['paired_p']:.3g}")
    k[1].metric("Real failures it would have avoided", f"{m['failed_excluded']:.0%}",
                f"vs {m['passed_excluded']:.0%} of passed courses also swapped out", delta_color="off")
    k[2].metric("Failed courses analysed", m["failed_rows"])
    st.caption("Within the same student and term, courses the advisor would have kept earned higher real grades than "
               "the courses it would have swapped out, and it swaps out failures more often than passes.")

    st.subheader("3. How much GPA would it add? (model-estimated)")
    k = st.columns(4)
    k[0].metric("Projected GPA: student's own plan", f"{m['proj_actual']:.2f}")
    k[1].metric("Projected GPA: advisor plan", f"{m['proj_advisor']:.2f}", f"{m['uplift_mean']:+.2f}")
    k[2].metric("Students whose plan improves", f"{m['share_improved']:.0%}")
    k[3].metric("Required-course share of credits", f"{m['req_share_advisor']:.0%}",
                f"{m['req_share_advisor'] - m['req_share_actual']:+.0%} vs actual", delta_color="off")
    st.plotly_chart(fig_layout(px.histogram(S, x="uplift", nbins=40, title="Estimated cumulative-GPA gain per student",
                                            color_discrete_sequence=[PALETTE[1]]).add_vline(x=0, line_dash="dash"), 320),
                    key="bt_up")
    st.warning("Honest reading: grades in courses a student did not take are unknown, so this gain is the model's estimate "
               "for both plans, not an observed GPA. Items 1–2 are fully observed. The trade-off is shown too: at this "
               "setting the advisor puts less credit into required courses; raise the progress slider to rebalance.")
    st.download_button("Download per-student results (CSV)", S.to_csv(index=False).encode(), "backtest_students.csv")

# ------------------------------------------------------------------------- report
def page_report(ds, role):
    st.title("📄 QA Committee Report")
    st.write("A ready-to-print PDF for the quality committee: key indicators, alerts, course performance, surveys and "
             "comments, archive completeness, effect of improvement plans, patterns found, early-warning summary and "
             "recommended actions - all computed from the current data.")
    if not role.startswith("QA Officer"):
        st.warning("Report generation is limited to the QA Officer role.")
        return
    saved = st.session_state.get("bt")
    inc = False
    if saved and saved[0] == ds.key and saved[2].get("summary"):
        inc = st.checkbox("Include the advisor backtest results you ran earlier", value=True)
    if st.button("Generate PDF report", type="primary"):
        with st.spinner("Building the report (about 10 seconds)…"):
            arc = get_archive(ds, ds.key)
            pdf = build_report(ds, arc, role, saved[2]["summary"] if inc else None)
        arc.log(actor(role), "report", detail="QA committee report generated")
        st.session_state["report_pdf"] = (ds.key, pdf)
    got = st.session_state.get("report_pdf")
    if got and got[0] == ds.key:
        st.success("Report ready.")
        st.download_button("⬇️ Download QA_Committee_Report.pdf", got[1], "QA_Committee_Report.pdf", mime="application/pdf")


# ---------------------------------------------------------------------- settings
def page_settings(ds, role, cfg):
    st.title("⚙️ Data & Settings")
    st.markdown(f"**Active data folder:** `{ds.path}`  \n{len(ds.students)} students · {len(ds.enr)} enrollments · "
                f"{len(ds.surveys)} survey rows · {len(ds.docs)} documents · {len(ds.bylaws.courses)} courses")
    for w in ds.warnings:
        st.warning(w)
    st.subheader("Switch data source (no code changes)")
    st.write("Point the app at a folder with real, anonymized data in the same format. Column names can be mapped "
             "if they differ.")
    with st.form("switch"):
        folder = st.text_input("Data folder", value=cfg["data_dir"])
        anon = st.checkbox("Hash student IDs on load (recommended for real data)", value=cfg.get("anonymize_ids", False))
        salt = st.text_input("Salt for ID hashing", value=cfg.get("salt", ""), type="password")
        cmap = st.text_area("Column map (JSON)", value=json.dumps(cfg.get("column_map", {}), indent=2), height=120,
                            help='Example: {"enrollments": {"student_id": "STU_NO", "grade": "LETTER"}}')
        c = st.columns(2)
        check = c[0].form_submit_button("Validate")
        apply = c[1].form_submit_button("Validate & apply", type="primary")
    if check or apply:
        try:
            new = {**cfg, "data_dir": folder, "anonymize_ids": anon, "salt": salt, "column_map": json.loads(cmap or "{}")}
        except json.JSONDecodeError as e:
            st.error(f"Column map is not valid JSON: {e}")
            return
        p = resolve_dir(new)
        ok, msgs = validate_folder(p, new)
        (st.success if ok else st.error)(msgs[0])
        for m in msgs[1:]:
            st.warning(m)
        if ok and apply:
            save_config(new)
            st.cache_resource.clear()
            st.rerun()
    st.divider()
    st.subheader("Dataset format")
    st.markdown("""
| File | Required columns |
|---|---|
| `bylaws.json` | grading scale, credit-load rules, graduation rules, repeat rule, course catalogue with prerequisites |
| `students.csv` | `student_id`, `cohort_year` (optional: `entry_term`, `high_school_score`, `status`) |
| `enrollments.csv` | `student_id`, `course_id`, `term` (e.g. `Fall 2024`), `grade` (letter) (optional: `instructor_id`) |
| `surveys.csv` | `course_id`, `term`, `q_overall` (optional: `q_teaching`, `q_materials`, `q_assessment`, `q_workload`, `instructor_id`) |
| `timetable.csv` (optional) | `course_id`, `season` (Fall/Spring/Summer), `days` (e.g. `Sun/Tue`), `start`, `end` (optional `section`) |
| `documents.csv` + `documents/` | `doc_id`, `title`, `doc_type` (optional: course, term, year, department, confidentiality, author, filename, tags) |
""")
    st.subheader("Synthetic demo data")
    st.write("The demo data simulates 540 students across six cohorts using a credit-hour bylaws structure. "
             "No real student or document is involved.")
    if st.checkbox("I understand regenerating overwrites the folder `data/synthetic`"):
        if st.button("Regenerate synthetic data"):
            synth.generate(ROOT / "data" / "synthetic", seed=cfg.get("seed", 42))
            for f in [ROOT / "data" / "synthetic" / "archive.db"]:
                f.unlink(missing_ok=True)
            st.cache_resource.clear()
            st.success("Regenerated.")
            st.rerun()


# ------------------------------------------------------------------------- main
def main():
    user, fixed_role = gate()
    cfg = load_config()
    path = resolve_dir(cfg)
    try:
        stamp = (path / "enrollments.csv").stat().st_mtime if (path / "enrollments.csv").exists() else 0.0
        ds = get_dataset(str(path), json.dumps(cfg, sort_keys=True), stamp)
    except DataError as e:
        st.error(f"Could not load the data folder `{path}`: {e}")
        st.info("Fix the folder, or switch back to the synthetic data folder `data/synthetic` in config.json.")
        return
    with st.sidebar:
        st.markdown("### 🎓 QA & Advising")
        if user:
            role = fixed_role
            st.markdown(f"👤 **{user}**  \n{role}")
            if st.button("Sign out"):
                for k in ("user", "role", "login_at"):
                    st.session_state.pop(k, None)
                st.rerun()
        else:
            role = st.selectbox("Signed in as", list(ROLES), help="Demo mode: pick a role. Create users to require sign-in.")
        pages = ["Overview", "Quality Archive", "Analytics Dashboard", "Performance Patterns", "Academic Advisor",
                 "Advisor Backtest", "QA Report", "Data Pipeline"] + (["Data & Settings"] if role.startswith("QA Officer") else [])
        page = st.radio("Navigate", pages, label_visibility="collapsed")
        st.caption(f"Data: **{ds.path.name}**")
    {"Overview": page_overview, "Quality Archive": page_archive, "Analytics Dashboard": page_dashboard,
     "Performance Patterns": page_patterns, "Academic Advisor": page_advisor,
     "Advisor Backtest": page_backtest, "QA Report": page_report,
     "Data Pipeline": lambda ds, role: pipeline_ui.render(ds)}.get(page, lambda *_: None)(ds, role) \
        if page != "Data & Settings" else page_settings(ds, role, cfg)


main()
