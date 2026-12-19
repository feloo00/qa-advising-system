"""Degree planner: a rolling-horizon plan from the next term until graduation.

Each future term is planned with the single-term advisor (bylaw rules, grade model, GPA optimiser).  The
expected grades of the chosen courses are then written into a *virtual* transcript so the next term sees the
new GPA, newly unlocked prerequisites and the remaining elective room.  Repeats until the graduation
requirements (all required courses, elective credits, cumulative GPA) are met.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import pandas as pd

from . import advisor as AD
from .data_loader import Dataset

STRATEGIES = {
    "Fastest graduation": dict(weight=2.0, load_drop=0),
    "Balanced": dict(weight=0.5, load_drop=0),
    "GPA-protective (lighter load)": dict(weight=0.0, load_drop=3),
}


@dataclass
class TermPlan:
    label: str
    season: str
    courses: list
    credits: int
    cum_credits: int
    cum_gpa: float
    cap: int


@dataclass
class DegreePlan:
    student_id: str
    strategy: str
    terms: list[TermPlan]
    graduates: bool
    final_gpa: float
    min_terms: int | None
    notes: list[str] = field(default_factory=list)

    @property
    def n_terms(self) -> int:
        return len(self.terms)


def _next_term(order: int, summer: bool = False) -> tuple[int, str, str]:
    """term_order uses year*3 + {Spring:0, Summer:1, Fall:2}."""
    year, code = divmod(order, 3)
    if code == 0:
        if summer:
            return year * 3 + 1, "Summer", f"Summer {year}"
        return year * 3 + 2, "Fall", f"Fall {year}"
    if code == 1:
        return year * 3 + 2, "Fall", f"Fall {year}"
    return (year + 1) * 3, "Spring", f"Spring {year + 1}"


def _graduated(bl, st) -> bool:
    req_ok = all(c in st["passed"] for c in bl.courses.index if bl.is_required(c))
    cnt = st["cnt"]
    elec = int(cnt.loc[cnt["passed"] & cnt["category"].isin(bl.elective_cats), "credits"].sum())
    return (req_ok and elec >= bl.category_req.get("ELEC", 0)
            and (st["gpa"] or 0) >= bl.graduation.get("min_gpa", 2.0))


def min_terms_possible(ds: Dataset, sid: str, max_terms: int = 14, summer: bool = False) -> int | None:
    """Lower bound: take every eligible required course each term, ignoring credit limits and electives."""
    bl = ds.bylaws
    st = AD.student_state(ds, sid)
    passed, earned = set(st["passed"]), st["earned"]
    order = ds.last_term_order
    remaining = [c for c in bl.courses.index if bl.is_required(c) and c not in passed]
    k = 0
    for _ in range(max_terms * 2):
        if not remaining:
            return k
        order, season, _l = _next_term(order, summer)
        take = [c for c in remaining if bl.offered_in(c, season)
                and all(p in passed for p in bl.prereqs(c)) and earned >= bl.courses.loc[c, "min_credits_completed"]]
        if season == "Summer" and not take:
            continue                       # an unused summer is not a term of study
        k += 1
        for c in take:
            passed.add(c)
            earned += int(bl.courses.loc[c, "credits"])
        remaining = [c for c in remaining if c not in passed]
        if k >= max_terms:
            break
    return None if remaining else k


def plan_degree(ds: Dataset, model: AD.AdvisorModel, sid: str, strategy: str = "Balanced",
                target: int | None = None, max_terms: int = 14, use_summer: bool = False,
                blocked_days: set | None = None, earliest: int | None = None) -> DegreePlan:
    use_summer = use_summer and ds.bylaws.summer_enabled
    bl = ds.bylaws
    conf = STRATEGIES[strategy]
    base = ds.enr
    extra: list[dict] = []
    order = ds.last_term_order
    terms: list[TermPlan] = []
    notes: list[str] = []
    cur = ds
    st = AD.student_state(cur, sid)
    idle = 0
    for _ in range(max_terms * 2):
        if len([t for t in terms if t.courses]) >= max_terms or _graduated(bl, st):
            break
        if _graduated(bl, st):
            break
        order, season, label = _next_term(order, use_summer)
        remaining = max(bl.total_credits - st["earned"], 0)
        cap = bl.max_credits(st["gpa"], remaining, season)
        want = min(target or cap, cap) - conf["load_drop"]
        want = max(min(want, cap), min(bl.min_load, cap))
        elec_done = int(st["cnt"].loc[st["cnt"]["passed"] & st["cnt"]["category"].isin(bl.elective_cats), "credits"].sum())
        unfinished = (any(bl.is_required(c) and c not in st["passed"] for c in bl.courses.index)
                      or elec_done < bl.category_req.get("ELEC", 0))
        # while degree requirements are open, new courses that count towards them always beat idle credits;
        # voluntary repeats are only used at the end to lift a GPA that is still below the graduation minimum
        plan = AD.recommend(cur, model, sid, target=want, weight=conf["weight"], season=season, n_sims=0,
                            completion_bonus=5.0, max_repeats=0 if unfinished else 2,
                            blocked_days=blocked_days, earliest=earliest)
        if not plan.selected and season == "Summer":
            continue                       # nothing suitable in summer: simply no summer term
        if not plan.selected:
            idle += 1
            terms.append(TermPlan(label, season, [], 0, int(st["earned"]), st["gpa"] or 0.0, cap))
            if idle >= 2:
                notes.append("No eligible courses for two consecutive terms – a prerequisite chain or offering "
                             "season blocks progress.")
                break
            continue
        idle = 0
        for c in plan.selected:
            letter = bl.letter_for_points(c.exp_points)
            info = bl.courses.loc[c.course_id]
            prev = int((cur.enr["student_id"] == sid).sum() and
                       ((cur.enr["student_id"] == sid) & (cur.enr["course_id"] == c.course_id)).sum())
            gp = bl.grade_points(letter)
            extra.append(dict(student_id=sid, course_id=c.course_id, term=label, grade=letter, instructor_id="PLANNED",
                              term_order=order, season=season, gp=gp, credits=int(info["credits"]),
                              dept=info["dept"], category=info["category"], level=int(info["level"]),
                              passed=gp >= bl.pass_points, attempt_no=prev + 1))
        cur = replace(ds, enr=pd.concat([base, pd.DataFrame(extra)], ignore_index=True))
        st = AD.student_state(cur, sid)
        terms.append(TermPlan(label, season, plan.selected, plan.credits, int(st["earned"]), float(st["gpa"]), cap))
    grad = _graduated(bl, st)
    if not grad and not notes:
        notes.append(f"Not completed within {max_terms} terms under this strategy.")
    if not grad and (st["gpa"] or 0) < bl.graduation.get("min_gpa", 2.0):
        notes.append(f"Projected cumulative GPA ({st['gpa']:.2f}) stays below the graduation minimum "
                     f"({bl.graduation.get('min_gpa', 2.0)}) and the student remains under the probation load limit: "
                     "academic support and repeating weak courses early are needed.")
    if grad and (st["gpa"] or 0) < 2.2:
        notes.append("Projected graduating GPA is close to the minimum – little safety margin.")
    while terms and not terms[-1].courses:
        terms.pop()
    return DegreePlan(sid, strategy, terms, grad, float(st["gpa"] or 0.0),
                      min_terms_possible(ds, sid, summer=use_summer), notes)


def plan_table(dp: DegreePlan, bl) -> pd.DataFrame:
    rows = []
    for t in dp.terms:
        rows.append({"Term": t.label, "Courses": ", ".join(c.course_id for c in t.courses) or "— (waiting: prerequisite / offering season)", "Credits": t.credits,
                     "Credits earned (cum.)": t.cum_credits, "Projected cum. GPA": t.cum_gpa, "Max load": t.cap})
    return pd.DataFrame(rows)


def course_rows(dp: DegreePlan, bl) -> pd.DataFrame:
    rows = []
    for t in dp.terms:
        for c in t.courses:
            rows.append({"Term": t.label, "Course": c.course_id, "Title": c.name, "Credits": c.credits,
                         "Category": c.category, "Schedule": c.section.label if c.section is not None else "–", "Expected grade": f"{bl.letter_for_points(c.exp_points)} ({c.exp_points:.2f})",
                         "P(pass)": c.p_pass, "Note": c.reason})
    return pd.DataFrame(rows)
