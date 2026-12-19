"""Descriptive analytics used by the dashboard and the advisor."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data_loader import Dataset


# ------------------------------------------------------------------ GPA helpers
def counted_attempts(enr: pd.DataFrame, upto: int | None = None) -> pd.DataFrame:
    """Bylaw repeat rule: the latest graded attempt of a course is the one that counts."""
    e = enr[enr["gp"].notna()]
    if upto is not None:
        e = e[e["term_order"] <= upto]
    return e.sort_values(["term_order"], kind="stable").groupby(["student_id", "course_id"]).tail(1)


def gpa_of(df: pd.DataFrame) -> pd.Series:
    g = df.assign(qp=df["credits"] * df["gp"]).groupby("student_id").agg(
        qh=("credits", "sum"), qp=("qp", "sum"))
    g["gpa"] = g["qp"] / g["qh"]
    return g


def student_summary(ds: Dataset) -> pd.DataFrame:
    bl = ds.bylaws
    cnt = counted_attempts(ds.enr)
    g = gpa_of(cnt)
    passed = cnt[cnt["passed"]].groupby("student_id")["credits"].sum().rename("earned_credits")
    failed = cnt[~cnt["passed"]].groupby("student_id").size().rename("open_failures")
    terms = ds.enr.groupby("student_id")["term_order"].nunique().rename("terms_enrolled")
    repeats = ds.enr[ds.enr["attempt_no"] > 1].groupby("student_id").size().rename("repeats")
    s = ds.students.set_index("student_id").join([g, passed, failed, terms, repeats])
    for col in ["qh", "qp", "earned_credits", "open_failures", "terms_enrolled", "repeats"]:
        s[col] = s[col].fillna(0)
    s["standing"] = s["gpa"].map(bl.standing)
    s["credits_to_graduate"] = (bl.total_credits - s["earned_credits"]).clip(lower=0)
    return s.reset_index()


def term_gpa_table(ds: Dataset) -> pd.DataFrame:
    """Per student-term: attempted credits, term GPA and cumulative GPA after that term."""
    e = ds.enr[ds.enr["gp"].notna()]
    out = []
    for t in sorted(e["term_order"].unique()):
        cur = e[e["term_order"] == t]
        tg = gpa_of(cur).rename(columns={"qh": "term_credits", "qp": "term_qp", "gpa": "term_gpa"})
        cum = gpa_of(counted_attempts(e, upto=t)).rename(columns={"qh": "cum_credits", "gpa": "cum_gpa"})[
            ["cum_credits", "cum_gpa"]]
        row = tg.join(cum, how="left").reset_index()
        row["term_order"] = t
        out.append(row)
    res = pd.concat(out, ignore_index=True)
    names = ds.enr[["term_order", "term"]].drop_duplicates()
    res = res.merge(names, on="term_order").merge(
        ds.students[["student_id", "cohort_year"]], on="student_id", how="left")
    return res.sort_values(["student_id", "term_order"]).reset_index(drop=True)


# -------------------------------------------------------------------- courses
def course_stats(ds: Dataset) -> pd.DataFrame:
    e = ds.enr[ds.enr["gp"].notna()]
    g = e.groupby("course_id").agg(
        enrollments=("gp", "size"), mean_gp=("gp", "mean"), std_gp=("gp", "std"),
        pass_rate=("passed", "mean"),
        dfw_rate=("gp", lambda x: (x <= 1.0).mean()),
        fail_rate=("gp", lambda x: (x < 1.0).mean()),
        repeat_share=("attempt_no", lambda x: (x > 1).mean()))
    c = ds.bylaws.courses[["name", "credits", "level", "dept", "category"]]
    g = c.join(g, how="inner").reset_index().rename(columns={"index": "course_id"})
    return g.sort_values("fail_rate", ascending=False).reset_index(drop=True)


def grade_distribution(ds: Dataset, course_id: str | None = None) -> pd.DataFrame:
    e = ds.enr if course_id is None else ds.enr[ds.enr["course_id"] == course_id]
    order = ds.bylaws.scale["letter"].tolist()
    d = e["grade"].value_counts().reindex(order, fill_value=0).rename_axis("grade").reset_index(name="count")
    return d


def course_term_trend(ds: Dataset) -> pd.DataFrame:
    e = ds.enr[ds.enr["gp"].notna()]
    return (e.groupby(["term_order", "term"]).agg(mean_gp=("gp", "mean"), fail_rate=("gp", lambda x: (x < 1).mean()),
                                                  enrollments=("gp", "size")).reset_index())


# ------------------------------------------------------------------ surveys
def survey_course_stats(ds: Dataset) -> pd.DataFrame:
    if ds.surveys.empty or "q_overall" not in ds.surveys:
        return pd.DataFrame()
    items = [c for c in ["q_teaching", "q_materials", "q_assessment", "q_workload", "q_overall"] if c in ds.surveys]
    s = ds.surveys.groupby("course_id").agg(responses=("q_overall", "size"), **{i: (i, "mean") for i in items})
    return s.join(course_stats(ds).set_index("course_id")[["name", "pass_rate", "mean_gp", "fail_rate"]]).reset_index()


def instructor_stats(ds: Dataset) -> pd.DataFrame:
    if ds.surveys.empty or "instructor_id" not in ds.surveys:
        return pd.DataFrame()
    s = ds.surveys.groupby("instructor_id").agg(responses=("q_overall", "size"),
                                                 teaching=("q_teaching", "mean"), overall=("q_overall", "mean"))
    e = ds.enr[ds.enr["gp"].notna()].groupby("instructor_id").agg(
        students=("gp", "size"), mean_gp=("gp", "mean"), fail_rate=("gp", lambda x: (x < 1).mean()),
        courses=("course_id", lambda x: ", ".join(sorted(set(x)))))
    out = s.join(e, how="inner").reset_index()
    return out[out["responses"] >= 10].sort_values("overall")


def qa_alerts(ds: Dataset, fail_thr=0.15, survey_thr=3.3) -> pd.DataFrame:
    rows = []
    for _, r in course_stats(ds).iterrows():
        if r.fail_rate >= fail_thr:
            rows.append(dict(severity="High" if r.fail_rate >= 0.2 else "Medium", type="High failure rate",
                             subject=f"{r.course_id} – {r['name']}", detail=f"{r.fail_rate:.0%} of attempts failed "
                             f"(mean GPA {r.mean_gp:.2f}, n={int(r.enrollments)})"))
    sc = survey_course_stats(ds)
    if not sc.empty:
        for _, r in sc[sc.q_overall < survey_thr].iterrows():
            rows.append(dict(severity="Medium", type="Low student rating", subject=f"{r.course_id} – {r['name']}",
                             detail=f"Overall rating {r.q_overall:.2f}/5 from {int(r.responses)} responses"))
    ins = instructor_stats(ds)
    if not ins.empty:
        for _, r in ins[(ins.overall < survey_thr - 0.2) & (ins.responses >= 30)].iterrows():
            rows.append(dict(severity="Medium", type="Low instructor rating", subject=r.instructor_id,
                             detail=f"Overall {r.overall:.2f}/5 over {int(r.responses)} responses ({r.courses})"))
    return pd.DataFrame(rows, columns=["severity", "type", "subject", "detail"])


# ---------------------------------------------------------- cohorts & progress
def cohort_progress(ds: Dataset) -> pd.DataFrame:
    s = student_summary(ds)
    g = s.groupby("cohort_year").agg(
        students=("student_id", "size"), mean_gpa=("gpa", "mean"),
        graduated=("status", lambda x: (x == "Graduated").mean()),
        withdrawn=("status", lambda x: (x == "Withdrawn").mean()),
        probation=("gpa", lambda x: (x < ds.bylaws.probation_gpa).mean()),
        avg_earned=("earned_credits", "mean")).reset_index()
    return g


def category_progress(ds: Dataset, student_id: str) -> pd.DataFrame:
    bl = ds.bylaws
    cnt = counted_attempts(ds.enr[ds.enr["student_id"] == student_id])
    done = cnt[cnt["passed"]].groupby("category")["credits"].sum()
    rows = []
    names = bl.graduation.get("category_names", {})
    for cat, req in bl.category_req.items():
        d = int(min(done.get(cat, 0), req)) if cat in bl.elective_cats else int(done.get(cat, 0))
        rows.append(dict(category=cat, name=names.get(cat, cat), required=req, earned=d,
                         remaining=max(req - d, 0)))
    return pd.DataFrame(rows)


def overview_kpis(ds: Dataset) -> dict:
    s = student_summary(ds)
    grads = (s["status"] == "Graduated").sum()
    cs = course_stats(ds)
    return dict(students=len(s), active=int((s["status"] == "Active").sum()), graduated=int(grads),
                mean_gpa=float(s["gpa"].mean()), probation=float((s["gpa"] < ds.bylaws.probation_gpa).mean()),
                pass_rate=float(ds.enr["passed"].mean()), courses=len(cs),
                risky_courses=int((cs["fail_rate"] >= 0.15).sum()),
                docs=len(ds.docs), survey_rows=len(ds.surveys))
