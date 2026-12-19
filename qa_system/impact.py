"""Do quality actions work?  Compares what happens NEXT term to courses that triggered a quality concern, with and
without a documented improvement plan.

Both groups start from a low baseline, which controls for regression to the mean (low scores drift upwards on their
own).  The estimate is observational: it is evidence, not proof, and says nothing about why a plan was or was not written.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .data_loader import Dataset


def _panel(ds: Dataset) -> pd.DataFrame:
    e = ds.enr[ds.enr["gp"].notna()]
    f = e.groupby(["course_id", "term", "term_order"]).agg(students=("gp", "size"),
                                                           fail_rate=("gp", lambda x: (x < ds.bylaws.pass_points).mean())).reset_index()
    if not ds.surveys.empty and "q_overall" in ds.surveys:
        s = ds.surveys.groupby(["course_id", "term"]).agg(rating=("q_overall", "mean"), responses=("q_overall", "size")).reset_index()
        f = f.merge(s, on=["course_id", "term"], how="left")
    else:
        f["rating"], f["responses"] = np.nan, 0
    f = f.sort_values(["course_id", "term_order"])
    for c in ("rating", "fail_rate", "responses", "students"):
        f["next_" + c] = f.groupby("course_id")[c].shift(-1)
    return f


def _boot_ci(a: np.ndarray, b: np.ndarray, n: int = 3000, seed: int = 0):
    rng = np.random.default_rng(seed)
    d = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n)]
    return np.percentile(d, [2.5, 97.5])


def evaluate(ds: Dataset, action_types=("Improvement Plan",), rating_thr: float = 3.4, fail_thr: float = 0.15,
             min_resp: int = 15, seed: int = 0) -> dict:
    docs = ds.docs
    if "doc_type" not in docs or docs.empty:
        return dict(ok=False, message="No documents loaded.")
    acts = docs[docs["doc_type"].isin(action_types)]
    have = set(zip(acts["course_id"], acts["term"]))
    p = _panel(ds)
    p["action"] = [(c, t) in have for c, t in zip(p["course_id"], p["term"])]
    out = {}
    specs = {
        "Student rating (overall, 1-5)": dict(sel=(p["rating"] < rating_thr) & (p["responses"] >= min_resp) & p["next_rating"].notna(),
                                              y="rating", ny="next_rating", good="up"),
        "Failure rate": dict(sel=(p["fail_rate"] >= fail_thr) & (p["students"] >= 15) & p["next_fail_rate"].notna(),
                             y="fail_rate", ny="next_fail_rate", good="down"),
    }
    rows = []
    for name, sp in specs.items():
        d = p[sp["sel"]].copy()
        d["delta"] = d[sp["ny"]] - d[sp["y"]]
        t, c = d[d["action"]], d[~d["action"]]
        row = dict(outcome=name, trigger=(f"rating < {rating_thr}" if sp["y"] == "rating" else f"fail rate ≥ {fail_thr:.0%}"),
                   n_with_plan=len(t), n_without_plan=len(c),
                   change_with_plan=t["delta"].mean() if len(t) else np.nan,
                   change_without_plan=c["delta"].mean() if len(c) else np.nan)
        if len(t) >= 5 and len(c) >= 5:
            diff = t["delta"].mean() - c["delta"].mean()
            lo, hi = _boot_ci(t["delta"].to_numpy(), c["delta"].to_numpy(), seed=seed)
            pv = stats.ttest_ind(t["delta"], c["delta"], equal_var=False).pvalue
            row.update(difference=diff, ci_low=lo, ci_high=hi, p_value=pv,
                       verdict=("Plans associated with improvement" if (sp["good"] == "up" and lo > 0) or (sp["good"] == "down" and hi < 0)
                                else "No reliable effect detected"))
        else:
            row.update(difference=np.nan, ci_low=np.nan, ci_high=np.nan, p_value=np.nan, verdict="Not enough cases")
        rows.append(row)
        out[name] = d
    return dict(ok=True, summary=pd.DataFrame(rows), cases=out, plans=int(len(acts)), thr=rating_thr)
