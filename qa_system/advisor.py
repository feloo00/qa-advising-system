"""Academic advisor: predicts the grade a student is likely to earn in each eligible
course, then picks the course set that maximises the projected cumulative GPA subject to
the bylaws (credit load, prerequisites, offering season, repeat rule, elective cap).

Projected GPA after registering a set S of courses (new or repeated):
    GPA' = (QP + sum dQP_i) / (QH + sum dQH_i)
  new course:    dQP = credits * expected_points,           dQH = credits
  repeated one:  dQP = credits * (min(expected, cap) - old), dQH = 0   (latest attempt replaces)
Maximising a ratio is done with Dinkelbach's method on top of an exact 0/1 knapsack DP.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from scipy.optimize import LinearConstraint, Bounds, milp
from scipy.sparse import lil_matrix
from sklearn.metrics import mean_absolute_error, mean_squared_error

from .analytics import counted_attempts, gpa_of
from . import timetable as TT
from .data_loader import Dataset

FEATURES = ["prior_gpa", "prior_credits", "last_term_gpa", "dept_gpa", "prereq_gpa", "course_mean",
            "course_fail", "credits", "level", "term_load", "attempt_no", "hs_score", "dept_code",
            "is_elective"]


# ----------------------------------------------------------------- features
def _prior_state(enr: pd.DataFrame, t: int) -> dict:
    """Student state strictly before term order t (latest attempt counts)."""
    cnt = counted_attempts(enr, upto=t - 1)
    g = gpa_of(cnt)
    dept = cnt.assign(qp=cnt["credits"] * cnt["gp"]).groupby(["student_id", "dept"]).agg(
        qh=("credits", "sum"), qp=("qp", "sum"))
    dept["dept_gpa"] = dept["qp"] / dept["qh"]
    prev = enr[(enr["gp"].notna()) & (enr["term_order"] < t)]
    if len(prev):
        last_t = prev.groupby("student_id")["term_order"].max().rename("lt")
        pl = prev.merge(last_t, on="student_id")
        pl = pl[pl["term_order"] == pl["lt"]]
        lg = pl.assign(qp=pl["credits"] * pl["gp"]).groupby("student_id").agg(qh=("credits", "sum"), qp=("qp", "sum"))
        lg = (lg["qp"] / lg["qh"]).rename("last_term_gpa")
    else:
        lg = pd.Series(dtype=float, name="last_term_gpa")
    return dict(g=g, dept=dept[["dept_gpa"]], last=lg, cnt=cnt)


def build_training_table(ds: Dataset) -> pd.DataFrame:
    enr = ds.enr
    bl = ds.bylaws
    e = enr[enr["gp"].notna()].copy()
    load = e.groupby(["student_id", "term_order"])["credits"].sum().rename("term_load")
    e = e.join(load, on=["student_id", "term_order"])
    hs = ds.students.set_index("student_id")["high_school_score"]
    dept_codes = {d: i for i, d in enumerate(sorted(bl.courses["dept"].unique()))}
    edges = pd.DataFrame([(c, p) for c, ps in bl.courses["prereqs"].items() for p in ps],
                         columns=["course_id", "prereq"])
    frames = []
    for t in sorted(e["term_order"].unique()):
        cur = e[e["term_order"] == t].copy()
        st = _prior_state(enr, t)
        cur = cur.join(st["g"][["qh", "gpa"]].rename(columns={"qh": "prior_credits", "gpa": "prior_gpa"}),
                       on="student_id")
        cur = cur.join(st["last"], on="student_id")
        cur = cur.join(st["dept"], on=["student_id", "dept"])
        if len(edges):
            ev = cur[["student_id", "course_id"]].reset_index().merge(edges, on="course_id")
            pg = st["cnt"][["student_id", "course_id", "gp"]].rename(columns={"course_id": "prereq", "gp": "pgp"})
            ev = ev.merge(pg, on=["student_id", "prereq"], how="left")
            m = ev.groupby("index")["pgp"].mean().rename("prereq_gpa")
            cur = cur.join(m)
        else:
            cur["prereq_gpa"] = np.nan
        frames.append(cur)
    tab = pd.concat(frames, ignore_index=True)
    if "prereq_gpa" not in tab:
        tab["prereq_gpa"] = np.nan
    tab["hs_score"] = tab["student_id"].map(hs)
    tab["dept_code"] = tab["dept"].map(dept_codes)
    tab["is_elective"] = tab["category"].isin(bl.elective_cats).astype(int)
    return tab


@dataclass
class AdvisorModel:
    reg: object
    clf: object
    course_mean: pd.Series
    course_fail: pd.Series
    dept_codes: dict
    metrics: dict
    importance: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    sigma: float = 0.8


def train(ds: Dataset, seed: int = 0) -> AdvisorModel:
    tab = build_training_table(ds)
    bl = ds.bylaws
    n = tab.groupby("course_id")["gp"].transform("size")
    s = tab.groupby("course_id")["gp"].transform("sum")
    f = tab.groupby("course_id")["gp"].transform(lambda x: (x < bl.pass_points).sum())
    gmean = tab["gp"].mean()
    # leave-one-out target encoding, so a row never sees its own grade
    tab["course_mean"] = np.where(n > 1, (s - tab["gp"]) / (n - 1).clip(lower=1), gmean)
    tab["course_fail"] = np.where(n > 1, (f - (tab["gp"] < bl.pass_points)) / (n - 1).clip(lower=1), 0.05)
    tab["fail"] = (tab["gp"] < bl.pass_points).astype(int)
    dept_codes = {d: i for i, d in enumerate(sorted(bl.courses["dept"].unique()))}

    # time-based validation: last two terms are held out
    cut = sorted(tab["term_order"].unique())[-2]
    tr, te = tab[tab["term_order"] < cut], tab[tab["term_order"] >= cut]
    kw = dict(max_depth=4, learning_rate=0.06, max_iter=250, l2_regularization=1.0, random_state=seed)
    r = HistGradientBoostingRegressor(**kw).fit(tr[FEATURES], tr["gp"])
    pred = np.clip(r.predict(te[FEATURES]), 0, 4)
    baseline = te["course_mean"].to_numpy()
    metrics = dict(mae=float(mean_absolute_error(te["gp"], pred)),
                   rmse=float(np.sqrt(mean_squared_error(te["gp"], pred))),
                   baseline_mae=float(mean_absolute_error(te["gp"], baseline)),
                   baseline_rmse=float(np.sqrt(mean_squared_error(te["gp"], baseline))),
                   n_train=len(tr), n_test=len(te))
    reg = HistGradientBoostingRegressor(**kw).fit(tab[FEATURES], tab["gp"])
    clf = HistGradientBoostingClassifier(**{k: v for k, v in kw.items()}).fit(tab[FEATURES], tab["fail"])

    # permutation importance on the held-out terms (cheap, transparent)
    rng = np.random.default_rng(seed)
    base = mean_absolute_error(te["gp"], pred)
    imp = {}
    for col in FEATURES:
        x = te[FEATURES].copy()
        x[col] = rng.permutation(x[col].to_numpy())
        imp[col] = mean_absolute_error(te["gp"], np.clip(r.predict(x), 0, 4)) - base
    importance = pd.Series(imp).sort_values(ascending=False)

    cm = tab.groupby("course_id")["gp"].mean()
    cf = tab.groupby("course_id")["fail"].mean()
    return AdvisorModel(reg, clf, cm, cf, dept_codes, metrics, importance, sigma=metrics["rmse"])


# ------------------------------------------------------------ recommendation
@dataclass
class Candidate:
    course_id: str
    name: str
    credits: int
    kind: str            # new | required_retake | improvement_retake
    category: str
    exp_points: float
    p_pass: float
    old_points: float | None
    d_qp: float
    d_qh: float
    progress: float
    mandatory: bool = False
    reason: str = ""
    section: object = None

    @property
    def is_elective(self) -> bool:
        return self.category == "ELEC"


@dataclass
class Plan:
    student_id: str
    season: str
    cap: int
    target: int
    gpa_now: float | None
    qh: float
    qp: float
    selected: list[Candidate]
    others: list[Candidate]
    projected_gpa: float
    gpa_low: float
    gpa_high: float
    notes: list[str]
    weight: float

    @property
    def credits(self) -> int:
        return sum(c.credits for c in self.selected)


def student_state(ds: Dataset, student_id: str) -> dict:
    enr = ds.enr[ds.enr["student_id"] == student_id]
    cnt = counted_attempts(enr)
    qh = float(cnt["credits"].sum())
    qp = float((cnt["credits"] * cnt["gp"]).sum())
    passed = set(cnt.loc[cnt["passed"], "course_id"])
    last_pts = dict(zip(cnt["course_id"], cnt["gp"]))
    attempts = enr.groupby("course_id").size().to_dict()
    earned = int(cnt.loc[cnt["passed"], "credits"].sum())
    return dict(enr=enr, cnt=cnt, qh=qh, qp=qp, gpa=(qp / qh if qh else None), passed=passed,
                last_pts=last_pts, attempts=attempts, earned=earned)


def next_season(ds: Dataset) -> str:
    last = ds.enr.sort_values("term_order").iloc[-1]["season"]
    return "Fall" if last == "Spring" else "Spring"


def _features_for(ds: Dataset, model: AdvisorModel, state: dict, student_id: str, courses: list[str],
                  load: int) -> pd.DataFrame:
    bl = ds.bylaws
    cnt = state["cnt"]
    dept_g = cnt.assign(qp=cnt["credits"] * cnt["gp"]).groupby("dept").agg(qh=("credits", "sum"), qp=("qp", "sum"))
    dept_g = (dept_g["qp"] / dept_g["qh"]).to_dict()
    enr = state["enr"]
    last_gpa = np.nan
    if len(enr[enr["gp"].notna()]):
        lt = enr["term_order"].max()
        l = enr[enr["term_order"] == lt]
        last_gpa = float((l["credits"] * l["gp"]).sum() / l["credits"].sum())
    hs = ds.students.set_index("student_id")["high_school_score"].get(student_id, np.nan)
    rows = []
    for c in courses:
        info = bl.courses.loc[c]
        pg = [state["last_pts"][p] for p in info["prereqs"] if p in state["last_pts"]]
        rows.append(dict(prior_gpa=state["gpa"] if state["gpa"] is not None else np.nan, prior_credits=state["qh"],
                         last_term_gpa=last_gpa, dept_gpa=dept_g.get(info["dept"], np.nan),
                         prereq_gpa=float(np.mean(pg)) if pg else np.nan,
                         course_mean=model.course_mean.get(c, np.nan), course_fail=model.course_fail.get(c, np.nan),
                         credits=info["credits"], level=info["level"], term_load=load,
                         attempt_no=state["attempts"].get(c, 0) + 1, hs_score=hs,
                         dept_code=model.dept_codes.get(info["dept"], -1),
                         is_elective=int(info["category"] in bl.elective_cats)))
    return pd.DataFrame(rows, columns=FEATURES)


def progress_scores(ds: Dataset) -> dict[str, float]:
    """0..1 importance of a course for finishing the degree (unlocks many required courses)."""
    bl = ds.bylaws
    unlock = {c: sum(1 for d in bl.descendants(c) if bl.is_required(d)) for c in bl.courses.index}
    mx = max(unlock.values()) or 1
    return {c: (0.5 + 0.5 * unlock[c] / mx) if bl.is_required(c) else 0.15 + 0.15 * unlock[c] / mx
            for c in bl.courses.index}


def candidates(ds: Dataset, model: AdvisorModel, student_id: str, season: str, load: int,
               excluded: set[str]) -> tuple[list[Candidate], dict]:
    bl = ds.bylaws
    st = student_state(ds, student_id)
    prog = progress_scores(ds)
    rep = bl.repeat
    cap_pts = rep["max_grade_points_on_repeat"]
    elig = []
    for c, info in bl.courses.iterrows():
        if c in excluded or not bl.offered_in(c, season):
            continue
        in_prog_pass = c in st["passed"]
        prereq_ok = all(p in st["passed"] for p in info["prereqs"])
        credits_ok = st["earned"] >= info["min_credits_completed"]
        old = st["last_pts"].get(c)
        if not in_prog_pass and prereq_ok and credits_ok:
            elig.append((c, "required_retake" if (old is not None and bl.is_required(c)) else
                         ("improvement_retake" if old is not None else "new"), old))
        elif in_prog_pass and old is not None and old < rep["repeatable_below_points"]:
            elig.append((c, "improvement_retake", old))
    if not elig:
        return [], st
    X = _features_for(ds, model, st, student_id, [e[0] for e in elig], load)
    pred = np.clip(model.reg.predict(X), 0, 4)
    pfail = model.clf.predict_proba(X)[:, 1]
    out = []
    for (c, kind, old), p, pf in zip(elig, pred, pfail):
        info = bl.courses.loc[c]
        cr = int(info["credits"])
        if kind == "new":
            exp = float(p)
            cand = Candidate(c, info["name"], cr, kind, info["category"], exp, 1 - float(pf), None,
                             cr * exp, cr, prog[c])
        else:
            exp = float(min(p, cap_pts))
            cand = Candidate(c, info["name"], cr, kind, info["category"], exp, 1 - float(pf), float(old),
                             cr * (exp - old), 0, prog[c],
                             mandatory=(kind == "required_retake" and old < bl.pass_points))
        out.append(cand)
    return out, st


def _knapsack(items: list[Candidate], values: list[float], cap: int, elec_room: int, lo: int):
    """Exact 0/1 DP over (credits, elective credits)."""
    states = {(0, 0): (0.0, ())}
    for i, it in enumerate(items):
        ec = it.credits if it.is_elective else 0
        for (cr, el), (v, ch) in list(states.items()):
            ncr, nel = cr + it.credits, el + ec
            if ncr > cap or nel > elec_room:
                continue
            key = (ncr, nel)
            nv = v + values[i]
            if key not in states or nv > states[key][0] + 1e-12:
                states[key] = (nv, ch + (i,))
    ok = {k: v for k, v in states.items() if k[0] >= lo}
    pool = ok if ok else states
    best = max(pool.items(), key=lambda kv: (kv[0][0] >= lo, kv[1][0]))
    return list(best[1][1])


def _milp(items: list[Candidate], opts: list[list], values: list[float], bonus: list[float], cap: int, lo: int,
          elec_room: int, max_repeats: int):
    """Course set + one section per course, no time clashes (exact, via mixed-integer programming).
    opts[i] = list of Section|None for item i.  Returns [(item_idx, section)]."""
    var = [(i, sec) for i, o in enumerate(opts) for sec in o]
    n = len(var)
    if n == 0:
        return []
    cvec = np.array([-(values[i] + bonus[i]) for i, _ in var])
    rows, lb, ub = [], [], []

    def add(coefs: dict, lo_, hi_):
        rows.append(coefs)
        lb.append(lo_)
        ub.append(hi_)
    for i in range(len(items)):
        add({k: 1 for k, (j, _) in enumerate(var) if j == i}, 0, 1)
    add({k: items[i].credits for k, (i, _) in enumerate(var)}, lo, cap)
    add({k: items[i].credits for k, (i, _) in enumerate(var) if items[i].is_elective and items[i].kind == "new"}, 0, elec_room)
    reps = {k: 1 for k, (i, _) in enumerate(var) if items[i].kind == "improvement_retake" and not items[i].mandatory}
    if reps:
        add(reps, 0, max_repeats)
    for a in range(n):
        for b in range(a + 1, n):
            (ia, sa), (ib, sb) = var[a], var[b]
            if ia != ib and sa is not None and sb is not None and TT.clash(sa, sb):
                add({a: 1, b: 1}, 0, 1)
    A = lil_matrix((len(rows), n))
    for r, coefs in enumerate(rows):
        for k, v in coefs.items():
            A[r, k] = v
    res = milp(cvec, constraints=LinearConstraint(A.tocsr(), lb, ub), integrality=np.ones(n), bounds=Bounds(0, 1))
    if not res.success:
        return None
    return [var[k] for k in range(n) if res.x[k] > 0.5]


def recommend(ds: Dataset, model: AdvisorModel, student_id: str, target: int | None = None,
              weight: float = 0.3, season: str | None = None, forced: set[str] | None = None,
              excluded: set[str] | None = None, seed: int = 0, max_repeats: int = 2, n_sims: int = 1500,
              completion_bonus: float = 0.0, use_timetable: bool = True,
              blocked_days: set[str] | None = None, earliest: int | None = None) -> Plan:
    bl = ds.bylaws
    forced, excluded = forced or set(), excluded or set()
    season = season or next_season(ds)
    st0 = student_state(ds, student_id)
    remaining = max(bl.total_credits - st0["earned"], 0)
    cap = bl.max_credits(st0["gpa"], remaining, season)
    target = min(target or cap, cap)
    cands, st = candidates(ds, model, student_id, season, target, excluded)
    notes: list[str] = []
    gpa_now, qh, qp = st["gpa"], st["qh"], st["qp"]
    if not cands:
        return Plan(student_id, season, cap, target, gpa_now, qh, qp, [], [], gpa_now or 0.0,
                    gpa_now or 0.0, gpa_now or 0.0, ["No eligible courses for this term."], weight)

    # elective room
    elec_done = int(st["cnt"].loc[st["cnt"]["passed"] & st["cnt"]["category"].isin(bl.elective_cats), "credits"].sum())
    elec_room = max(bl.category_req.get("ELEC", 0) - elec_done, 0)

    mand = [c for c in cands if c.mandatory or c.course_id in forced]
    mand_credits = 0
    fixed: list[Candidate] = []
    for c in sorted(mand, key=lambda c: (not c.mandatory, -c.progress)):
        if mand_credits + c.credits <= cap:
            fixed.append(c)
            mand_credits += c.credits
        else:
            notes.append(f"{c.course_id} is required but does not fit in the maximum load of {cap} credits.")
    fixed_ids = {c.course_id for c in fixed}
    free = [c for c in cands if c.course_id not in fixed_ids]
    # a repeat only pays off if it raises the expected grade
    free = [c for c in free if c.kind == "new" or (c.exp_points - (c.old_points or 0)) > 0.25]
    # an elective-category course can only be useful while elective credits are still missing
    fixed_elec = sum(c.credits for c in fixed if c.is_elective)
    room = max(elec_room - fixed_elec, 0)
    free = [c for c in free if (not c.is_elective) or c.kind != "new" or room > 0]

    cap_left = target - mand_credits
    lo = max(min(bl.min_load, target) - mand_credits, cap_left - 1, 0)
    sec_map = TT.sections_for(ds.timetable) if (use_timetable and len(ds.timetable)) else {}
    use_tt = bool(sec_map)

    def options(c):
        secs = sec_map.get((c.course_id, season))
        if not secs:
            return [None]                      # no timetable information: cannot clash
        return TT.allowed(secs, blocked_days, earliest)

    if use_tt:
        # drop optional courses that have no section left after the student's time preferences
        keep = []
        for c in free:
            if options(c):
                keep.append(c)
            else:
                notes.append(f"{c.course_id} has no section that fits your day/time preferences.")
        free = keep
        for c in list(fixed):
            if not options(c):
                notes.append(f"{c.course_id} is required but no section fits your day/time preferences – relax them.")

    holder: dict = {}

    def solve(pool):
        lam = (qp / qh) if qh else 2.5
        sel: list[Candidate] = []
        for _ in range(12):
            vals = [c.d_qp - lam * c.d_qh + weight * c.credits * c.progress
                    + (completion_bonus * c.credits if c.kind == "new" else 0.0) for c in pool]
            if use_tt:
                items = fixed + pool
                for c in items:
                    c.section = None
                opts = [options(c) or [None] for c in items]
                allv = [0.0] * len(fixed) + vals
                for k, c in enumerate(fixed):
                    allv[k] = c.d_qp - lam * c.d_qh + weight * c.credits * c.progress
                bonus = [1000.0 * f.credits for f in fixed] + [0.0] * len(pool)
                lo_all = max(min(bl.min_load, target), target - 1)
                res = _milp(items, opts, allv, bonus, target, lo_all, elec_room - 0, max_repeats)
                if res is None:
                    res = _milp(items, opts, allv, bonus, target, 0, elec_room, max_repeats) or []
                chosen_ = []
                for i, secobj in res:
                    items[i].section = secobj
                    chosen_.append(items[i])
                sel = [c for c in chosen_ if c not in fixed]
            else:
                picks = _knapsack(pool, vals, cap_left, room, lo) if cap_left > 0 else []
                sel = [pool[i] for i in picks]
                chosen_ = fixed + sel
            holder["chosen"] = chosen_
            den = qh + sum(c.d_qh for c in chosen_)
            new_lam = (qp + sum(c.d_qp for c in chosen_)) / den if den else lam
            if abs(new_lam - lam) < 1e-7:
                break
            lam = new_lam
        return sel

    # advisors rarely recommend more than a couple of voluntary repeats per term
    sel = solve(free)
    while not use_tt and sum(1 for c in sel if c.kind == "improvement_retake" and not c.mandatory) > max_repeats:
        reps = [c for c in sel if c.kind == "improvement_retake" and not c.mandatory]
        drop = min(reps, key=lambda c: c.d_qp)
        free = [c for c in free if c is not drop]
        sel = solve(free)
    if use_tt:
        got = {c.course_id for c in holder.get("chosen", [])}
        for c in fixed:
            if c.course_id not in got and sec_map.get((c.course_id, season)):
                notes.append(f"{c.course_id} is required but could not be scheduled without a clash – "
                             "ask the registrar for another section.")
    chosen = list(holder.get("chosen", [])) if use_tt else fixed + sel
    proj = (qp + sum(c.d_qp for c in chosen)) / (qh + sum(c.d_qh for c in chosen)) if (qh + sum(c.d_qh for c in chosen)) else 0.0

    # Monte-Carlo range using validation RMSE as the per-course noise
    low = high = proj
    if n_sims > 0:
        rng = np.random.default_rng(seed)
        sims = np.empty(n_sims)
        for k in range(n_sims):
            num, den = qp, qh
            for c in chosen:
                g = float(np.clip(c.exp_points + rng.normal(0, model.sigma), 0, 4))
                if c.kind == "new":
                    num += c.credits * g
                    den += c.credits
                else:
                    g = min(g, bl.repeat["max_grade_points_on_repeat"])
                    num += c.credits * (g - c.old_points)
            sims[k] = num / den if den else 0
        low, high = np.percentile(sims, [5, 95])

    for c in chosen + free:
        c.reason = _reason(c, bl)
    if sum(c.credits for c in chosen) < target - 1:
        notes.append("Fewer eligible courses than the target load – consider a lighter load or a summer term.")
    others = sorted([c for c in free if c not in chosen], key=lambda c: -(c.d_qp - (gpa_now or 2.5) * c.d_qh))
    return Plan(student_id, season, cap, target, gpa_now, qh, qp, sorted(chosen, key=lambda c: (-c.mandatory, c.course_id)),
                others, float(proj), float(low), float(high), notes, weight)


def _reason(c: Candidate, bl) -> str:
    bits = []
    if c.kind == "required_retake":
        bits.append("Failed required course – mandatory repeat (grade replaces F, capped at B)")
    elif c.kind == "improvement_retake":
        bits.append(f"Repeat to lift a {bl.letter_for_points(c.old_points)} (replaces old grade, capped at B)")
    else:
        n = sum(1 for d in bl.descendants(c.course_id) if bl.is_required(d))
        bits.append(f"Unlocks {n} required course(s)" if n else
                    ("Counts towards elective requirement" if c.is_elective else "Required course"))
    bits.append(f"expected {bl.letter_for_points(c.exp_points)} ({c.exp_points:.2f})")
    bits.append(f"P(pass) {c.p_pass:.0%}")
    return " · ".join(bits)


def plan_table(plan: Plan, ds: Dataset) -> pd.DataFrame:
    gp = plan.gpa_now if plan.gpa_now is not None else 2.5
    rows = []
    for c in plan.selected:
        rows.append({"Course": c.course_id, "Title": c.name, "Credits": c.credits,
                     "Type": {"new": "New", "required_retake": "Required repeat",
                              "improvement_retake": "GPA-improvement repeat"}[c.kind],
                     "Expected grade": f"{ds.bylaws.letter_for_points(c.exp_points)} ({c.exp_points:.2f})",
                     "Schedule": c.section.label if c.section is not None else "–",
                     "P(pass)": c.p_pass, "GPA effect": (c.d_qp - gp * c.d_qh) / max(plan.qh + c.d_qh, 1),
                     "Why": c.reason})
    return pd.DataFrame(rows)


def risky_pairs_in_plan(plan: Plan, risk: pd.DataFrame, min_lift: float = 1.5) -> list[str]:
    if risk is None or risk.empty:
        return []
    ids = {c.course_id for c in plan.selected}
    out = []
    for _, r in risk[(risk["lift"] >= min_lift) & (risk["p_value"] < 0.05)].iterrows():
        if r.taken_with in ids and r.course_at_risk in ids:
            out.append(f"{r.course_at_risk} fails {r.confidence:.0%} of the time when taken with {r.taken_with} "
                       f"(vs {r.baseline_fail:.0%} overall).")
    return out
