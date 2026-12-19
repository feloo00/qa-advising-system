"""Walk-forward backtest of the academic advisor.

For each test term T the model is retrained on data strictly BEFORE T (no leakage), then for every
student who studied in T the advisor is asked what it would have recommended for the same credit
hours and season.  The advice is compared with what the student really registered and earned.

What can and cannot be measured (be honest in the demo):
  * Grades of courses a student did NOT take are unknown, so the "uplift" of the advisor's plan over
    the student's own plan is MODEL-ESTIMATED (same model scores both plans) - it is not an observed GPA.
  * Everything else is observed: prediction error on real grades, within-student ranking quality,
    realised grades of courses the advisor would / would not have picked, and failures it would have
    steered the student away from.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
from scipy import stats

from . import advisor as AD
from .analytics import term_gpa_table
from .data_loader import Dataset


def _plan_violations(ds: Dataset, state: dict, plan: AD.Plan, season: str) -> int:
    bl = ds.bylaws
    n = 0
    remaining = max(bl.total_credits - state["earned"], 0)
    if plan.credits > bl.max_credits(state["gpa"], remaining, season):
        n += 1
    for c in plan.selected:
        info = bl.courses.loc[c.course_id]
        if not bl.offered_in(c.course_id, season):
            n += 1
        if c.kind == "new" and not all(p in state["passed"] for p in info["prereqs"]):
            n += 1
        if state["earned"] < info["min_credits_completed"]:
            n += 1
    return n


def _project_actual(ds, model, state, sid, courses: list[str], load: int):
    bl = ds.bylaws
    X = AD._features_for(ds, model, state, sid, courses, load)
    pred = np.clip(model.reg.predict(X), 0, 4)
    num, den = state["qp"], state["qh"]
    for c, p in zip(courses, pred):
        cr = int(bl.courses.loc[c, "credits"])
        old = state["last_pts"].get(c)
        if old is None:
            num += cr * p
            den += cr
        else:
            num += cr * (min(p, bl.repeat["max_grade_points_on_repeat"]) - old)
    return (num / den if den else np.nan), dict(zip(courses, pred))


def run_backtest(ds: Dataset, n_terms: int = 2, weight: float = 0.5, max_students: int = 300,
                 seed: int = 0, progress=None) -> dict:
    bl = ds.bylaws
    rng = np.random.default_rng(seed)
    all_terms = sorted(ds.enr["term_order"].unique())
    test_terms = all_terms[-n_terms:]
    tt = term_gpa_table(ds).set_index(["student_id", "term_order"])["cum_gpa"]
    stu_rows, course_rows = [], []
    total_steps = len(test_terms)

    for step, T in enumerate(test_terms):
        sub = replace(ds, enr=ds.enr[ds.enr["term_order"] < T].copy())
        model = AD.train(sub)
        cur = ds.enr[(ds.enr["term_order"] == T) & ds.enr["gp"].notna()]
        sids = [s for s in cur["student_id"].unique() if (sub.enr["student_id"] == s).any()]
        if len(sids) > max_students:
            sids = list(rng.choice(sids, max_students, replace=False))
        for i, sid in enumerate(sids):
            rows = cur[cur["student_id"] == sid]
            season = rows["season"].iloc[0]
            load = int(rows["credits"].sum())
            state = AD.student_state(sub, sid)
            if not state["qh"]:
                continue
            courses = rows["course_id"].tolist()
            proj_actual, preds = _project_actual(sub, model, state, sid, courses, load)
            plan = AD.recommend(sub, model, sid, target=load, weight=weight, season=season, n_sims=0, use_timetable=False)
            if not plan.selected:
                continue
            adv = {c.course_id for c in plan.selected}
            real_after = tt.get((sid, T), np.nan)
            stu_rows.append(dict(
                student_id=sid, term_order=T, term=rows["term"].iloc[0], load=load, plan_credits=plan.credits,
                gpa_before=state["gpa"], realised_gpa_after=real_after,
                model_proj_actual_plan=proj_actual, model_proj_advisor_plan=plan.projected_gpa,
                uplift=plan.projected_gpa - proj_actual, overlap=len(adv & set(courses)),
                n_actual=len(courses), n_advisor=len(adv),
                violations=_plan_violations(sub, state, plan, season),
                req_share_actual=rows.loc[rows["category"] != "ELEC", "credits"].sum() / load,
                req_share_advisor=sum(c.credits for c in plan.selected if bl.is_required(c.course_id)) / max(plan.credits, 1)))
            for _, r in rows.iterrows():
                course_rows.append(dict(student_id=sid, term_order=T, course_id=r["course_id"],
                                        predicted=preds[r["course_id"]], actual=r["gp"],
                                        baseline=model.course_mean.get(r["course_id"], np.nan),
                                        in_advisor_plan=r["course_id"] in adv, failed=r["gp"] < bl.pass_points))
            if progress and i % 20 == 0:
                progress((step + i / max(len(sids), 1)) / total_steps, f"Term {step + 1}/{total_steps} – student {i}/{len(sids)}")
    if progress:
        progress(1.0, "Done")

    S, C = pd.DataFrame(stu_rows), pd.DataFrame(course_rows)
    if S.empty:
        return dict(students=S, courses=C, summary={})

    # ---- observed accuracy
    mae = (C["predicted"] - C["actual"]).abs().mean()
    base_mae = (C["baseline"] - C["actual"]).abs().mean()
    rhos = []
    for _, g in C.groupby(["student_id", "term_order"]):
        if len(g) >= 3 and g["actual"].nunique() > 1 and g["predicted"].nunique() > 1:
            rhos.append(stats.spearmanr(g["predicted"], g["actual"])[0])
    # ---- paired comparison within student: courses advisor would keep vs drop
    diffs = []
    for _, g in C.groupby(["student_id", "term_order"]):
        a, b = g[g["in_advisor_plan"]], g[~g["in_advisor_plan"]]
        if len(a) and len(b):
            diffs.append(a["actual"].mean() - b["actual"].mean())
    diffs = np.array(diffs)
    p_paired = stats.ttest_1samp(diffs, 0).pvalue if len(diffs) > 2 else np.nan
    # ---- failure avoidance
    f, ok = C[C["failed"]], C[~C["failed"]]
    summary = dict(
        students=len(S), terms=n_terms, course_rows=len(C),
        mae=float(mae), baseline_mae=float(base_mae),
        gpa_projection_mae=float((S["model_proj_actual_plan"] - S["realised_gpa_after"]).abs().mean()),
        mean_spearman=float(np.nanmean(rhos)) if rhos else np.nan,
        uplift_mean=float(S["uplift"].mean()), uplift_median=float(S["uplift"].median()),
        share_improved=float((S["uplift"] > 0.005).mean()),
        proj_actual=float(S["model_proj_actual_plan"].mean()), proj_advisor=float(S["model_proj_advisor_plan"].mean()),
        realised_after=float(S["realised_gpa_after"].mean()),
        paired_n=int(len(diffs)), paired_diff=float(diffs.mean()) if len(diffs) else np.nan, paired_p=float(p_paired),
        failed_rows=int(len(f)),
        failed_excluded=float((~f["in_advisor_plan"]).mean()) if len(f) else np.nan,
        passed_excluded=float((~ok["in_advisor_plan"]).mean()) if len(ok) else np.nan,
        violations=int(S["violations"].sum()), plans_with_violation=int((S["violations"] > 0).sum()),
        req_share_actual=float(S["req_share_actual"].mean()), req_share_advisor=float(S["req_share_advisor"].mean()),
        weight=weight)
    return dict(students=S, courses=C, summary=summary)
