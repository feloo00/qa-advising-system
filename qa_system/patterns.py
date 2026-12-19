"""Data-mining of student-performance patterns and course-taking sequences."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from .analytics import counted_attempts, term_gpa_table
from .data_loader import Dataset


# ------------------------------------------------------------ 1. student clusters
def student_features(ds: Dataset) -> pd.DataFrame:
    t = term_gpa_table(ds)
    rows = []
    fails = ds.enr[ds.enr["gp"] < 1.0].groupby("student_id").size()
    for sid, g in t.groupby("student_id"):
        if len(g) < 2:
            continue
        x = np.arange(len(g))
        slope = np.polyfit(x, g["term_gpa"].to_numpy(), 1)[0]
        rows.append(dict(student_id=sid, first_term_gpa=g["term_gpa"].iloc[0],
                         mean_term_gpa=g["term_gpa"].mean(), gpa_trend=slope,
                         gpa_volatility=g["term_gpa"].std(), avg_load=g["term_credits"].mean(),
                         failures=int(fails.get(sid, 0)), terms=len(g),
                         final_cum_gpa=g["cum_gpa"].iloc[-1]))
    return pd.DataFrame(rows)


def cluster_students(ds: Dataset, k: int = 4, seed: int = 0):
    f = student_features(ds)
    cols = ["first_term_gpa", "mean_term_gpa", "gpa_trend", "gpa_volatility", "avg_load", "failures"]
    X = StandardScaler().fit_transform(f[cols].fillna(0))
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
    f["cluster_id"] = km.labels_
    prof = f.groupby("cluster_id")[cols + ["final_cum_gpa"]].mean()
    prof["students"] = f.groupby("cluster_id").size()
    # human-readable names from the centroid profile
    names, used = {}, set()
    order = prof["mean_term_gpa"].sort_values()
    low, high = order.index[0], order.index[-1]
    for cid in prof.index:
        r = prof.loc[cid]
        if cid == high:
            n = "High achievers"
        elif cid == low:
            n = "At-risk"
        elif r["gpa_trend"] > 0.04:
            n = "Improvers"
        elif r["gpa_trend"] < -0.04:
            n = "Declining"
        else:
            n = "Steady middle"
        base, i = n, 2
        while n in used:
            n, i = f"{base} {i}", i + 1
        used.add(n)
        names[cid] = n
    f["pattern"] = f["cluster_id"].map(names)
    prof.index = prof.index.map(names)
    pca = PCA(n_components=2, random_state=seed).fit_transform(X)
    f["pc1"], f["pc2"] = pca[:, 0], pca[:, 1]
    return f, prof.reset_index(names="pattern")


# ------------------------------------------- 2. prerequisite grade carry-over
def prerequisite_effects(ds: Dataset, min_n: int = 30) -> pd.DataFrame:
    e = ds.enr[ds.enr["gp"].notna()]
    rows = []
    for cid, c in ds.bylaws.courses.iterrows():
        first_c = e[e["course_id"] == cid].sort_values("term_order").groupby("student_id").head(1)
        for p in c["prereqs"]:
            pe = e[e["course_id"] == p][["student_id", "term_order", "gp"]]
            m = first_c[["student_id", "term_order", "gp"]].merge(pe, on="student_id", suffixes=("", "_p"))
            m = m[m["term_order_p"] < m["term_order"]].sort_values("term_order_p").groupby("student_id").tail(1)
            if len(m) < min_n:
                continue
            hi, lo = m[m["gp_p"] >= 3.0], m[m["gp_p"] < 2.0]
            rows.append(dict(prerequisite=p, course=cid, n=len(m), correlation=m["gp"].corr(m["gp_p"]),
                             gp_if_prereq_high=hi["gp"].mean(), gp_if_prereq_low=lo["gp"].mean(),
                             n_low=len(lo), fail_if_prereq_low=(lo["gp"] < 1).mean() if len(lo) else np.nan,
                             fail_if_prereq_high=(hi["gp"] < 1).mean() if len(hi) else np.nan))
    r = pd.DataFrame(rows)
    if r.empty:
        return r
    r["gap"] = r["gp_if_prereq_high"] - r["gp_if_prereq_low"]
    return r.sort_values("gap", ascending=False).reset_index(drop=True)


# ----------------------------------------------- 3. risky co-enrolment (assoc.)
def _basket(ds: Dataset):
    e = ds.enr[ds.enr["gp"].notna()].copy()
    e["basket"] = e["student_id"] + "|" + e["term_order"].astype(str)
    courses = sorted(e["course_id"].unique())
    idx = {c: i for i, c in enumerate(courses)}
    bk = {b: i for i, b in enumerate(e["basket"].unique())}
    X = np.zeros((len(bk), len(courses)), dtype=np.int32)
    F = np.zeros_like(X)
    X[e["basket"].map(bk).to_numpy(), e["course_id"].map(idx).to_numpy()] = 1
    fail = (e["gp"] < 1.0).to_numpy()
    F[e["basket"].map(bk).to_numpy()[fail], e["course_id"].map(idx).to_numpy()[fail]] = 1
    return e, courses, X, F, bk


def coenrollment_risk(ds: Dataset, min_n: int = 30) -> pd.DataFrame:
    """Rules of the form  {A taken in same term}  ->  {B fails}  with support, confidence, lift."""
    _, courses, X, F, _ = _basket(ds)
    co = X.T @ X
    fc = X.T @ F
    nb, fb = X.sum(0), F.sum(0)
    rows = []
    for a, b in itertools.permutations(range(len(courses)), 2):
        n = co[a, b]
        if n < min_n:
            continue
        with_a = fc[a, b] / n
        n_wo = nb[b] - n
        without = (fb[b] - fc[a, b]) / n_wo if n_wo > 0 else np.nan
        base = fb[b] / nb[b]
        if base == 0:
            continue
        # two-proportion z-test (with vs without A)
        p_val = np.nan
        if n_wo >= 10:
            p_pool = (fb[b]) / nb[b]
            se = np.sqrt(p_pool * (1 - p_pool) * (1 / n + 1 / n_wo))
            if se > 0:
                p_val = 2 * (1 - stats.norm.cdf(abs(with_a - without) / se))
        rows.append(dict(taken_with=courses[a], course_at_risk=courses[b], co_enrolments=int(n),
                         support=n / len(X), confidence=with_a, baseline_fail=base,
                         fail_without=without, lift=with_a / base, p_value=p_val))
    r = pd.DataFrame(rows)
    if r.empty:
        return r
    r["pair"] = r.apply(lambda x: tuple(sorted([x.taken_with, x.course_at_risk])), axis=1)
    r["excess"] = r["confidence"] - r["baseline_fail"]
    r = r.sort_values("excess", ascending=False).drop_duplicates("pair").drop(columns="pair")
    return r.sort_values(["excess"], ascending=False).reset_index(drop=True)


def load_effect(ds: Dataset) -> pd.DataFrame:
    t = term_gpa_table(ds)
    e = ds.enr[ds.enr["gp"].notna()]
    fails = e[e["gp"] < 1].groupby(["student_id", "term_order"]).size().rename("fails")
    t = t.merge(fails.reset_index(), on=["student_id", "term_order"], how="left").fillna({"fails": 0})
    bins = [0, 9, 12, 15, 17, 100]
    labels = ["≤9", "10–12", "13–15", "16–17", "18+"]
    t["load_band"] = pd.cut(t["term_credits"], bins=bins, labels=labels)
    return t.groupby("load_band", observed=True).agg(
        student_terms=("student_id", "size"), mean_term_gpa=("term_gpa", "mean"),
        share_with_fail=("fails", lambda x: (x > 0).mean())).reset_index()


# ---------------------------------------------------- 4. course-order effects
def _bh(p: np.ndarray) -> np.ndarray:
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for rank, i in zip(range(n, 0, -1), order[::-1]):
        prev = min(prev, p[i] * n / rank)
        q[i] = prev
    return q


def order_effects(ds: Dataset, min_n: int = 25) -> pd.DataFrame:
    """Does taking A *before* B change the grade in B?  Adjusted for the student's overall level
    (grade in B minus the student's mean grade in all their other courses)."""
    bl = ds.bylaws
    e = ds.enr[ds.enr["gp"].notna()]
    first = e.sort_values("term_order").groupby(["student_id", "course_id"]).head(1)
    G = first.pivot(index="student_id", columns="course_id", values="gp")
    T = first.pivot(index="student_id", columns="course_id", values="term_order").reindex(G.index)
    cnt = G.notna().sum(1).to_numpy()
    tot = G.sum(1).to_numpy()
    courses = list(G.columns)
    Gv, Tv = G.to_numpy(), T.to_numpy()
    rows = []
    for ia, ib in itertools.permutations(range(len(courses)), 2):
        a, b = courses[ia], courses[ib]
        if b in bl.descendants(a) or a in bl.descendants(b):
            continue
        both = ~np.isnan(Gv[:, ia]) & ~np.isnan(Gv[:, ib]) & (cnt > 3)
        if both.sum() < 2 * min_n:
            continue
        loo = (tot[both] - Gv[both, ib]) / (cnt[both] - 1)
        adj = Gv[both, ib] - loo
        before = Tv[both, ia] < Tv[both, ib]
        if before.sum() < min_n or (~before).sum() < min_n:
            continue
        t, p = stats.ttest_ind(adj[before], adj[~before], equal_var=False)
        rows.append(dict(course_taken_first=a, course_graded=b, n_before=int(before.sum()),
                         n_not_before=int((~before).sum()),
                         mean_gp_before=float(Gv[both, ib][before].mean()),
                         mean_gp_not_before=float(Gv[both, ib][~before].mean()),
                         adjusted_effect=float(adj[before].mean() - adj[~before].mean()), p_value=float(p)))
    r = pd.DataFrame(rows)
    if r.empty:
        return r
    r["q_value"] = _bh(r["p_value"].to_numpy())
    return r.sort_values("q_value").reset_index(drop=True)


# ------------------------------------------------------ 5. frequent patterns
def frequent_course_sets(ds: Dataset, min_support: float = 0.05, max_size: int = 3) -> pd.DataFrame:
    """Apriori over per-term course baskets, with the mean term GPA of baskets containing the set."""
    e, courses, X, _, bk = _basket(ds)
    tg = term_gpa_table(ds).set_index(["student_id", "term_order"])["term_gpa"]
    keys = {i: b for b, i in bk.items()}
    gpa = np.array([tg.get((k.split("|")[0], int(k.split("|")[1])), np.nan) for k in (keys[i] for i in range(len(X)))])
    n = len(X)
    support1 = X.sum(0) / n
    items = [i for i in range(len(courses)) if support1[i] >= min_support]
    rows = []
    level = [(i,) for i in items]
    for size in range(2, max_size + 1):
        nxt = set()
        for s in level:
            for i in items:
                if i > s[-1]:
                    nxt.add(s + (i,))
        level = []
        for s in nxt:
            m = X[:, list(s)].all(1)
            sup = m.mean()
            if sup >= min_support:
                level.append(s)
                rows.append(dict(course_set=" + ".join(courses[i] for i in s), size=size,
                                 baskets=int(m.sum()), support=sup, mean_term_gpa=float(np.nanmean(gpa[m]))))
    return pd.DataFrame(rows).sort_values("support", ascending=False).reset_index(drop=True) if rows else pd.DataFrame()


def frequent_sequences(ds: Dataset, min_support: float = 0.04) -> pd.DataFrame:
    """Sequential patterns: course A in one term -> course B in the student's next enrolled term."""
    e = ds.enr[ds.enr["gp"].notna()]
    first = e.sort_values("term_order").groupby(["student_id", "course_id"]).head(1)
    by_student = {}
    for sid, g in first.groupby("student_id"):
        terms = sorted(g["term_order"].unique())
        by_student[sid] = [set(g.loc[g["term_order"] == t, "course_id"]) for t in terms]
    n = len(by_student)
    pair_c, a_c, b_c = {}, {}, {}
    for seq in by_student.values():
        seen_pairs, seen_a, seen_b = set(), set(), set()
        for cur, nxt in zip(seq[:-1], seq[1:]):
            for a in cur:
                seen_a.add(a)
                for b in nxt:
                    seen_b.add(b)
                    if a != b:
                        seen_pairs.add((a, b))
        for p in seen_pairs:
            pair_c[p] = pair_c.get(p, 0) + 1
        for a in seen_a:
            a_c[a] = a_c.get(a, 0) + 1
        for b in seen_b:
            b_c[b] = b_c.get(b, 0) + 1
    rows = []
    for (a, b), c in pair_c.items():
        sup = c / n
        if sup >= min_support:
            conf = c / a_c[a]
            rows.append(dict(sequence=f"{a} → {b}", students=c, support=sup, confidence=conf,
                             lift=conf / (b_c[b] / n)))
    return pd.DataFrame(rows).sort_values("support", ascending=False).reset_index(drop=True) if rows else pd.DataFrame()
