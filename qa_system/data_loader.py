"""Loads a dataset folder (synthetic or real) into one validated object.

Expected files in the folder (same for synthetic and real data):
  bylaws.json      grading scale, credit-load rules, graduation rules, courses
  students.csv     student_id, cohort_year[, entry_term, high_school_score, status]
  enrollments.csv  student_id, course_id, term ("Fall 2023"), grade (letter)[, instructor_id]
  surveys.csv      course_id, term, q_teaching, q_materials, q_assessment, q_workload, q_overall[, instructor_id]
  documents.csv    doc_id, title, doc_type, course_id, term, year, department, confidentiality, author, filename, tags
  timetable.csv    (optional) course_id, season (Fall/Spring/Summer), days (e.g. Sun/Tue), start, end[, section]
  documents/       the document files referenced by documents.csv (txt, pdf, docx)
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .bylaws import Bylaws
from .cleaning import clean_tables

REQUIRED = {
    "students": ["student_id", "cohort_year"],
    "enrollments": ["student_id", "course_id", "term", "grade"],
    "surveys": ["course_id", "term", "q_overall"],
    "documents": ["doc_id", "title", "doc_type"],
}
SEASON_ORDER = {"spring": 0, "summer": 1, "fall": 2, "autumn": 2}
SURVEY_ITEMS = ["q_teaching", "q_materials", "q_assessment", "q_workload", "q_overall"]


class DataError(Exception):
    pass


@dataclass
class Dataset:
    path: Path
    bylaws: Bylaws
    students: pd.DataFrame
    enr: pd.DataFrame
    surveys: pd.DataFrame
    docs: pd.DataFrame
    warnings: list[str] = field(default_factory=list)
    key: str = ""
    timetable: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(
        columns=["course_id", "season", "section", "days", "start", "end"]))
    raw: dict = field(default_factory=dict)          # tables exactly as read from disk (before cleaning)
    cleaning: list = field(default_factory=list)     # log of every cleaning action

    @property
    def terms(self) -> list[str]:
        t = self.enr[["term", "term_order"]].drop_duplicates().sort_values("term_order")
        return t["term"].tolist()

    @property
    def last_term_order(self) -> int:
        return int(self.enr["term_order"].max())


def parse_term(term: str) -> tuple[int, str]:
    """'Fall 2023' -> (term_order, season).  Order is chronological."""
    parts = str(term).replace("-", " ").split()
    season, year = None, None
    for p in parts:
        if p.lower() in SEASON_ORDER:
            season = p.lower()
        elif p.isdigit() and len(p) == 4:
            year = int(p)
    if season is None or year is None:
        raise DataError(f"Cannot parse term '{term}'. Use e.g. 'Fall 2023' or 'Spring 2024'.")
    return year * 3 + SEASON_ORDER[season], season.replace("autumn", "fall").capitalize()


def _read_csv(path: Path, name: str, cmap: dict, required: list[str]) -> pd.DataFrame:
    if not path.exists():
        raise DataError(f"Missing file: {path.name}")
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    inv = {v: k for k, v in cmap.get(name, {}).items()}
    df = df.rename(columns=inv)
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise DataError(f"{path.name}: missing required column(s) {missing}. "
                        f"Found {list(df.columns)}. Use column_map in config.json to map them.")
    return df


def _anon(series: pd.Series, salt: str) -> pd.Series:
    return series.map(lambda x: "S" + hashlib.sha256((salt + str(x)).encode()).hexdigest()[:8])


def load_dataset(path: str | Path, cfg: dict | None = None) -> Dataset:
    cfg = cfg or {}
    path = Path(path)
    cmap = cfg.get("column_map", {})
    warnings: list[str] = []
    if not (path / "bylaws.json").exists():
        raise DataError(f"No bylaws.json in {path}")
    bl = Bylaws.load(path / "bylaws.json")

    students = _read_csv(path / "students.csv", "students", cmap, REQUIRED["students"])
    enr = _read_csv(path / "enrollments.csv", "enrollments", cmap, REQUIRED["enrollments"])
    if (path / "surveys.csv").exists():
        surveys = _read_csv(path / "surveys.csv", "surveys", cmap, REQUIRED["surveys"])
    else:
        surveys = pd.DataFrame(columns=["course_id", "term"] + SURVEY_ITEMS)
        warnings.append("surveys.csv not found – survey analytics disabled.")
    if (path / "documents.csv").exists():
        docs = _read_csv(path / "documents.csv", "documents", cmap, REQUIRED["documents"])
    else:
        docs = pd.DataFrame(columns=["doc_id", "title", "doc_type"])
        warnings.append("documents.csv not found – the archive starts empty.")

    timetable = pd.DataFrame(columns=["course_id", "season", "section", "days", "start", "end"])
    if (path / "timetable.csv").exists():
        timetable = _read_csv(path / "timetable.csv", "timetable", cmap, ["course_id", "season", "days", "start", "end"])
        timetable["course_id"] = timetable["course_id"].str.strip().str.upper()
        timetable["season"] = timetable["season"].str.strip().str.capitalize()
        if "section" not in timetable:
            timetable["section"] = timetable["course_id"] + "-" + (timetable.groupby(["course_id", "season"]).cumcount() + 1).astype(str)
    else:
        warnings.append("timetable.csv not found – plans are not checked for lecture clashes.")

    # ---- optional columns
    for col, default in [("entry_term", ""), ("high_school_score", ""), ("status", "Active")]:
        if col not in students.columns:
            students[col] = default
    if "instructor_id" not in enr.columns:
        enr["instructor_id"] = "UNKNOWN"
    for col, default in [("course_id", ""), ("term", ""), ("year", ""), ("department", ""),
                         ("confidentiality", "Internal"), ("author", ""), ("filename", ""), ("tags", "")]:
        if col not in docs.columns:
            docs[col] = default

    # ---- cleaning stage (nulls, duplicates, inconsistent labels, impossible values) - raw copies kept for the UI
    raw = {"students": students.copy(), "enrollments": enr.copy(), "surveys": surveys.copy()}
    students, enr, surveys, cleaning = clean_tables(students, enr, surveys, parse_term)

    # ---- anonymisation (real data)
    if cfg.get("anonymize_ids"):
        salt = cfg.get("salt", "")
        students["student_id"] = _anon(students["student_id"], salt)
        enr["student_id"] = _anon(enr["student_id"], salt)

    students["cohort_year"] = pd.to_numeric(students["cohort_year"], errors="coerce").astype("Int64")
    students["high_school_score"] = pd.to_numeric(students["high_school_score"], errors="coerce")

    # ---- enrich enrollments
    enr["grade"] = enr["grade"].str.strip().str.upper()
    enr["course_id"] = enr["course_id"].str.strip().str.upper()
    unknown = ~enr["course_id"].isin(bl.courses.index)
    if unknown.any():
        warnings.append(f"{int(unknown.sum())} enrollment rows reference courses not in the bylaws and were ignored: "
                        f"{sorted(enr.loc[unknown, 'course_id'].unique())[:8]}")
        enr = enr[~unknown]
    unknown_s = ~enr["student_id"].isin(students["student_id"])
    if unknown_s.any():
        warnings.append(f"{int(unknown_s.sum())} enrollment rows reference unknown students and were ignored.")
        enr = enr[~unknown_s]
    parsed = {t: parse_term(t) for t in enr["term"].unique()}
    enr["term_order"] = enr["term"].map(lambda t: parsed[t][0])
    enr["season"] = enr["term"].map(lambda t: parsed[t][1])
    enr["gp"] = enr["grade"].map(bl.grade_points)
    bad = enr["gp"].isna()
    if bad.any():
        warnings.append(f"{int(bad.sum())} rows have non-GPA grades ({sorted(enr.loc[bad, 'grade'].unique())[:6]}); "
                        "kept but excluded from GPA.")
    c = bl.courses
    enr["credits"] = enr["course_id"].map(c["credits"]).astype(int)
    enr["dept"] = enr["course_id"].map(c["dept"])
    enr["category"] = enr["course_id"].map(c["category"])
    enr["level"] = enr["course_id"].map(c["level"]).astype(int)
    enr["passed"] = enr["gp"] >= bl.pass_points
    enr = enr.sort_values(["student_id", "term_order", "course_id"]).reset_index(drop=True)
    enr["attempt_no"] = enr[enr["gp"].notna()].groupby(["student_id", "course_id"]).cumcount() + 1
    enr["attempt_no"] = enr["attempt_no"].fillna(1).astype(int)

    for col in SURVEY_ITEMS:
        if col in surveys.columns:
            surveys[col] = pd.to_numeric(surveys[col], errors="coerce")
    if "course_id" in surveys.columns:
        surveys["course_id"] = surveys["course_id"].str.strip().str.upper()
        if "term" in surveys.columns and len(surveys):
            surveys["term_order"] = surveys["term"].map(lambda t: parse_term(t)[0])
    docs["year"] = pd.to_numeric(docs["year"], errors="coerce").fillna(0).astype(int)

    key = f"{path.resolve()}|{(path / 'enrollments.csv').stat().st_mtime_ns}|{cfg.get('anonymize_ids')}"
    return Dataset(path, bl, students, enr, surveys, docs, warnings, key, timetable, raw, cleaning)


def validate_folder(path: str | Path, cfg: dict | None = None) -> tuple[bool, list[str]]:
    """Return (ok, messages) for a candidate data folder without keeping it."""
    try:
        ds = load_dataset(path, cfg)
    except DataError as e:
        return False, [str(e)]
    except Exception as e:  # pragma: no cover - surfaced to the UI
        return False, [f"{type(e).__name__}: {e}"]
    msgs = [f"{len(ds.students)} students, {len(ds.enr)} enrollments, {len(ds.surveys)} survey rows, "
            f"{len(ds.docs)} documents, {len(ds.bylaws.courses)} courses."]
    return True, msgs + ds.warnings
