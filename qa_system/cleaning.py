"""Cleaning stage applied to the raw tables when a dataset is loaded (synthetic or real).  Every action is logged so the
UI can show what was wrong in the raw export and what was done about it."""
from __future__ import annotations

import numpy as np
import pandas as pd

SURVEY_ITEMS = ["q_teaching", "q_materials", "q_assessment", "q_workload", "q_overall"]


def _log(log, table, issue, n, action):
    if n:
        log.append(dict(table=table, issue=issue, affected=int(n), action=action))


def clean_tables(students: pd.DataFrame, enr: pd.DataFrame, surveys: pd.DataFrame, parse_term):
    """Returns (students, enrollments, surveys, log).  Inputs may be all-string frames straight from CSV."""
    log: list[dict] = []
    s, e, v = students.copy(), enr.copy(), surveys.copy()

    # ---------------- students
    for c in s.columns:
        if s[c].dtype == object:
            s[c] = s[c].astype(str).str.strip()
    s = s.replace({"": np.nan, "nan": np.nan})
    n = s.duplicated(subset=["student_id"]).sum()
    s = s.drop_duplicates(subset=["student_id"], keep="first")
    _log(log, "students", "Duplicate student records", n, "Dropped (kept first)")
    if "status" in s:
        before = s["status"].copy()
        s["status"] = s["status"].str.title()
        _log(log, "students", "Inconsistent status labels (case / spaces)", (before.notna() & (before != s["status"])).sum(),
             "Standardised to Title Case")
        n = s["status"].isna().sum()
        s["status"] = s["status"].fillna("Active")
        _log(log, "students", "Missing status", n, "Filled with 'Active'")
    if "high_school_score" in s:
        s["high_school_score"] = pd.to_numeric(s["high_school_score"], errors="coerce")
        bad = s["high_school_score"].notna() & ~s["high_school_score"].between(1, 100)
        _log(log, "students", "Impossible high-school score (outside 1-100)", bad.sum(), "Set to missing, then imputed")
        s.loc[bad, "high_school_score"] = np.nan
        n = s["high_school_score"].isna().sum()
        med = s.groupby("cohort_year")["high_school_score"].transform("median").fillna(s["high_school_score"].median())
        s["high_school_score"] = s["high_school_score"].fillna(med).round(1)
        _log(log, "students", "Missing high-school score", n, "Imputed with the cohort median")

    # ---------------- enrollments
    for c in ("student_id", "course_id", "term", "grade", "instructor_id"):
        if c in e:
            e[c] = e[c].astype(str).str.strip().replace({"": np.nan, "nan": np.nan})
    n_before = e[["course_id", "grade"]].copy()
    e["course_id"] = e["course_id"].str.upper()
    e["grade"] = e["grade"].str.upper()
    _log(log, "enrollments", "Inconsistent course codes / grades (case, spaces)",
         ((n_before["course_id"] != e["course_id"]) | (n_before["grade"] != e["grade"])).sum(), "Upper-cased and trimmed")

    def canon(t):
        if pd.isna(t):
            return t
        order, season = parse_term(t)
        return f"{season} {order // 3}"
    old = e["term"].copy()
    parsed = {t: canon(t) for t in e["term"].dropna().unique()}
    e["term"] = e["term"].map(parsed)
    _log(log, "enrollments", "Term written in different formats", (old != e["term"]).sum(), "Normalised to 'Season YYYY'")
    n = e.duplicated().sum()
    e = e.drop_duplicates(keep="first")
    _log(log, "enrollments", "Duplicate enrollment rows", n, "Dropped (kept first)")
    if "instructor_id" in e:
        n = e["instructor_id"].isna().sum()
        mode = e.groupby(["course_id", "term"])["instructor_id"].agg(lambda x: x.mode().iloc[0] if x.notna().any() else np.nan)
        fill = pd.Series(list(zip(e["course_id"], e["term"])), index=e.index).map(mode)
        e["instructor_id"] = e["instructor_id"].fillna(fill).fillna("UNKNOWN")
        _log(log, "enrollments", "Missing instructor", n, "Imputed with the most frequent instructor of the same course and term")
    e = e.reset_index(drop=True)

    # ---------------- surveys
    if len(v):
        for c in ("course_id", "term", "instructor_id"):
            if c in v:
                v[c] = v[c].astype(str).str.strip().replace({"": np.nan, "nan": np.nan})
        v["course_id"] = v["course_id"].str.upper()
        v["term"] = v["term"].map({t: canon(t) for t in v["term"].dropna().unique()})
        n = v.duplicated().sum()
        v = v.drop_duplicates(keep="first")
        _log(log, "surveys", "Duplicate survey rows", n, "Dropped (kept first)")
        for c in SURVEY_ITEMS:
            if c in v:
                v[c] = pd.to_numeric(v[c], errors="coerce")
        bad = sum(int((v[c].notna() & ~v[c].between(1, 5)).sum()) for c in SURVEY_ITEMS if c in v)
        for c in SURVEY_ITEMS:
            if c in v:
                v.loc[v[c].notna() & ~v[c].between(1, 5), c] = np.nan
        _log(log, "surveys", "Ratings outside the 1-5 scale", bad, "Set to missing, then imputed")
        miss = int(sum(v[c].isna().sum() for c in SURVEY_ITEMS if c in v))
        for c in SURVEY_ITEMS:
            if c in v:
                med = v.groupby(["course_id", "term"])[c].transform("median")
                v[c] = v[c].fillna(med).fillna(v.groupby("course_id")[c].transform("median")).fillna(v[c].median()).round().astype(int)
        _log(log, "surveys", "Missing / invalid rating cells", miss, "Imputed with the median of the same course and term")
        v = v.reset_index(drop=True)
    return s.reset_index(drop=True), e, v, log
