"""Realistic data problems injected into the raw synthetic tables, so the project starts from DIRTY data like a real
college export (nulls, duplicates, inconsistent labels, impossible values) and has to clean it."""
from __future__ import annotations

import numpy as np
import pandas as pd

ITEMS = ["q_teaching", "q_materials", "q_assessment", "q_workload", "q_overall"]


def _dup(df: pd.DataFrame, share: float, rng) -> pd.DataFrame:
    extra = df.sample(int(len(df) * share), random_state=int(rng.integers(1 << 30)))
    out = pd.concat([df, extra], ignore_index=True)
    return out.sample(frac=1, random_state=int(rng.integers(1 << 30))).reset_index(drop=True)


def make_dirty(students: pd.DataFrame, enr: pd.DataFrame, surveys: pd.DataFrame, seed: int = 42):
    rng = np.random.default_rng(seed + 7)
    s, e, v = students.copy(), enr.copy(), surveys.copy()
    # ---- students
    s["high_school_score"] = s["high_school_score"].astype(float)
    s.loc[rng.random(len(s)) < 0.05, "high_school_score"] = np.nan                       # missing
    bad = rng.choice(len(s), 6, replace=False)
    s.loc[s.index[bad], "high_school_score"] = [0, 999, 0, 150, -5, 999]                 # impossible values
    m = rng.random(len(s)) < 0.08
    s["status"] = s["status"].astype(object)
    s.loc[m, "status"] = [rng.choice([x.upper(), x.lower(), " " + x + " "]) for x in s.loc[m, "status"]]
    s = _dup(s, 0.015, rng)
    # ---- enrollments
    for col, share, fn in [("grade", 0.04, lambda x, r: r.choice([x.lower(), " " + x, x + " "])),
                           ("course_id", 0.02, lambda x, r: r.choice([x.lower(), " " + x])),
                           ("term", 0.02, lambda x, r: r.choice([x.lower(), x.replace(" ", "-"), x.upper()]))]:
        m = rng.random(len(e)) < share
        e[col] = e[col].astype(object)
        e.loc[m, col] = [fn(x, rng) for x in e.loc[m, col]]
    e["instructor_id"] = e["instructor_id"].astype(object)
    e.loc[rng.random(len(e)) < 0.03, "instructor_id"] = np.nan                           # missing instructor
    e = _dup(e, 0.012, rng)
    # ---- surveys
    for c in ITEMS:
        v[c] = v[c].astype(float)
        v.loc[rng.random(len(v)) < 0.04, c] = np.nan
        k = rng.random(len(v)) < 0.003
        v.loc[k, c] = rng.choice([0, 7, 99], int(k.sum()))                               # outside the 1-5 scale
    v = _dup(v, 0.01, rng)
    return s, e, v
