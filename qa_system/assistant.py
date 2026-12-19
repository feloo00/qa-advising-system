"""Natural-language assistant for the quality archive and analytics.

It is deliberately a transparent rule-based assistant (no external AI service, no data leaves the machine): the
question is mapped to an intent, the answer is computed from the real tables, and the interpretation is shown so the
QA officer can check what was actually asked.  Unknown questions fall back to semantic document search.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

from . import analytics as A
from .archive import Archive
from .data_loader import Dataset

FAIL = r"fail|failure|failing|dfw|رسوب|راسب|رسب"
NO = r"\bno\b|without|missing|lack|not have|don't have|مفيش|بدون|ناقص|من غير|مافيش"
PLAN = r"plan|action|improvement|remedial|خطة|خطه|تحسين|اجراء"
COURSE_RE = re.compile(r"\b([A-Za-z]{2,4})\s?-?(\d{3})\b")


@dataclass
class Answer:
    intent: str
    interpretation: str
    text: str
    table: pd.DataFrame | None = None


def _courses(q: str, ds: Dataset) -> list[str]:
    ids = set(ds.bylaws.courses.index)
    found = [a.upper() + b for a, b in COURSE_RE.findall(q)]
    return [c for c in found if c in ids]


def _threshold(q: str, default: float) -> float:
    m = re.search(r"(\d{1,2}(?:\.\d+)?)\s*%", q)
    if m:
        return float(m.group(1)) / 100
    m = re.search(r"(?:above|over|more than|exceed\w*|higher than|أكتر من|اكتر من)\s*(\d{1,2})", q)
    return float(m.group(1)) / 100 if m else default


def _last_terms(q: str, default: int) -> int:
    m = re.search(r"last\s+(\d+)\s+(?:terms|semesters)", q)
    return int(m.group(1)) if m else default


def _high_fail_terms(ds: Dataset, thr: float, n_terms: int, min_n: int = 15) -> pd.DataFrame:
    e = ds.enr[ds.enr["gp"].notna()]
    last = sorted(e["term_order"].unique())[-n_terms:]
    g = e[e["term_order"].isin(last)].groupby(["course_id", "term", "term_order"]).agg(
        students=("gp", "size"), fail_rate=("gp", lambda x: (x < ds.bylaws.pass_points).mean())).reset_index()
    g = g[(g["fail_rate"] >= thr) & (g["students"] >= min_n)]
    g["course"] = g["course_id"].map(ds.bylaws.name)
    return g.sort_values("fail_rate", ascending=False)


def answer(ds: Dataset, arc: Archive, role: str, question: str) -> Answer:
    q = question.strip()
    ql = q.lower()
    codes = _courses(q, ds)
    bl = ds.bylaws
    force_doc = bool(re.search(r"^(find|search|look for|ابحث)|minutes|documents? (about|on|mentioning)", ql))

    # 1. high failure AND no improvement plan -------------------------------------------------
    if re.search(FAIL, ql) and re.search(NO, ql) and re.search(PLAN, ql):
        thr, nt = _threshold(ql, 0.15), _last_terms(ql, 4)
        hf = _high_fail_terms(ds, thr, nt)
        docs = arc.all_docs()
        plans = docs[docs["doc_type"] == "Improvement Plan"]
        have = set(zip(plans["course_id"], plans["term"]))
        order = {t: o for t, o in ds.enr[["term", "term_order"]].drop_duplicates().itertuples(index=False)}
        inv = {o: t for t, o in order.items()}
        terms_sorted = sorted(inv)

        def nxt(o):
            i = terms_sorted.index(o)
            return inv[terms_sorted[i + 1]] if i + 1 < len(terms_sorted) else None
        hf["plan_documented"] = [(c, t) in have or (c, nxt(o)) in have for c, t, o in
                                 zip(hf["course_id"], hf["term"], hf["term_order"])]
        miss = hf[~hf["plan_documented"]]
        tbl = miss[["course_id", "course", "term", "students", "fail_rate"]].copy()
        return Answer("high_failure_without_plan",
                      f"Course-terms in the last {nt} terms with failure rate ≥ {thr:.0%} (≥15 students) that have no "
                      "'Improvement Plan' document for the same or the following term.",
                      f"{len(miss)} of {len(hf)} high-failure course-terms have **no documented improvement plan**."
                      if len(hf) else "No course-term exceeds that failure rate.", tbl)

    # 2. missing documents ---------------------------------------------------------------------
    if re.search(r"missing|incomplete|not uploaded|compliance|ناقص|مفقود", ql) and re.search(r"doc|file|exam|report|archive|answer|spec|مستند|ملف", ql):
        mat, miss = arc.compliance(6)
        if codes:
            miss = miss[miss["course_id"].isin(codes)]
        for t in ["Exam Paper", "Model Answer", "Course Report", "Course Specification"]:
            if t.lower() in ql:
                miss = miss[miss["missing"] == t]
        by = miss.groupby("missing").size().rename("count").reset_index()
        return Answer("missing_documents", "Required documents missing in the last 6 terms"
                      + (f" for {', '.join(codes)}" if codes else "") + ".",
                      f"{len(miss)} required document(s) are missing. " +
                      (", ".join(f"{r['missing']}: {r['count']}" for _, r in by.iterrows())), miss.head(200))

    # 3. highest failure rates -----------------------------------------------------------------
    if re.search(FAIL + r"|hardest|most difficult|difficult|hard courses|أصعب", ql) and not codes and not force_doc:
        cs = A.course_stats(ds).head(10)
        t = cs[["course_id", "name", "enrollments", "fail_rate", "pass_rate", "mean_gp"]]
        return Answer("hardest_courses", "Courses ranked by overall failure rate.",
                      f"The highest failure rate is **{cs.iloc[0]['course_id']}** ({cs.iloc[0]['fail_rate']:.0%}).", t)

    # 4. low ratings ---------------------------------------------------------------------------
    if re.search(r"rating|survey|satisf|instructor|teacher|evaluation|low rated|lowest rated|استبيان|تقييم", ql) and not force_doc:
        if "instructor" in ql or "teacher" in ql:
            t = A.instructor_stats(ds).head(10)
            return Answer("low_instructors", "Instructors ranked by lowest overall survey rating.",
                          f"Lowest rated instructor: **{t.iloc[0]['instructor_id']}** ({t.iloc[0]['overall']:.2f}/5).", t)
        t = A.survey_course_stats(ds)
        if t.empty:
            return Answer("low_rated", "Survey ratings", "No survey data is loaded.")
        t = t.sort_values("q_overall").head(10)[["course_id", "name", "responses", "q_overall", "pass_rate"]]
        return Answer("low_rated_courses", "Courses ranked by lowest overall survey rating.",
                      f"Lowest rated course: **{t.iloc[0]['course_id']}** ({t.iloc[0]['q_overall']:.2f}/5).", t)

    # 5. students ------------------------------------------------------------------------------
    if re.search(r"student|probation|graduat|gpa|طالب|طلاب", ql) and not codes and not force_doc and not re.search(r"document|file", ql):
        s = A.student_summary(ds)
        prob = s[(s["status"] == "Active") & (s["gpa"] < bl.probation_gpa)]
        t = pd.DataFrame({"measure": ["Students", "Active", "Graduated", "Withdrawn", "Active on probation (GPA < 2.0)",
                                      "Mean cumulative GPA"],
                          "value": [len(s), int((s.status == "Active").sum()), int((s.status == "Graduated").sum()),
                                    int((s.status == "Withdrawn").sum()), len(prob), round(float(s["gpa"].mean()), 2)]})
        return Answer("students", "Student headcount and standing.",
                      f"{len(prob)} active students are below the probation GPA.", t)

    # 6. one course ----------------------------------------------------------------------------
    if codes and not re.search(r"find|show|search|document|file|report|exam|minutes", ql):
        cs = A.course_stats(ds).set_index("course_id")
        rows = []
        for c in codes:
            if c in cs.index:
                r = cs.loc[c]
                rows.append(dict(course=c, name=r["name"], enrollments=int(r["enrollments"]), pass_rate=r["pass_rate"],
                                 fail_rate=r["fail_rate"], mean_gp=r["mean_gp"],
                                 documents=int((arc.all_docs()["course_id"] == c).sum())))
        t = pd.DataFrame(rows)
        return Answer("course_info", f"Statistics for {', '.join(codes)}.",
                      "; ".join(f"**{r['course']}**: pass {r['pass_rate']:.0%}, fail {r['fail_rate']:.0%}, "
                                f"{r['documents']} archived document(s)" for r in rows), t)

    # 7. document search (default) -------------------------------------------------------------
    types = []
    for t in ["Exam Paper", "Model Answer", "Course Report", "Course Specification", "Improvement Plan",
              "Committee Minutes", "Survey Report", "Policy"]:
        if t.lower() in ql or t.lower().rstrip("s") in ql:
            types.append(t)
    if "minutes" in ql:
        types.append("Committee Minutes")
    res = arc.search(q, role, doc_types=types or None, courses=codes or None, mode="hybrid", top_k=10)
    t = res[["doc_id", "title", "doc_type", "term", "confidentiality", "score"]] if len(res) else None
    return Answer("document_search",
                  "Semantic + keyword search" + (f" in {', '.join(types)}" if types else "") +
                  (f" for {', '.join(codes)}" if codes else "") + f", as '{role}'.",
                  f"{len(res)} matching document(s)." if len(res) else "No matching documents visible to your role.", t)


EXAMPLES = [
    "Show courses with high failure rate and no improvement plan",
    "Which course documents are missing?",
    "Missing model answers for CS302",
    "What are the hardest courses?",
    "Lowest rated courses",
    "Which instructors have the lowest ratings?",
    "How many students are on probation?",
    "Tell me about CS204",
    "Find minutes about failure rates",
    "اعرضلي المواد اللي نسبة رسوبها عالية ومفيش لها خطة تحسين",
]
