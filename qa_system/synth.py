"""Synthetic demo-data generator.

Produces a complete dataset folder (bylaws.json, students.csv, enrollments.csv,
surveys.csv, documents.csv + documents/*.txt) that follows the structure of a
credit-hour college bylaws.  No real person or document is involved.

The simulator deliberately embeds realistic, *discoverable* effects (hard
courses, prerequisite carry-over, overload penalties, risky co-enrolments,
helpful course orders, weak instructors) so the analytics have real patterns
to find.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .bylaws import Bylaws

START_YEAR = 2020          # first cohort enters Fall 2020 (term index 0)
N_TERMS = 12               # Fall 2020 .. Spring 2026
COHORT_SIZES = {2020: 90, 2021: 95, 2022: 95, 2023: 90, 2024: 90, 2025: 80}

# id, name, credits, category, prereqs, offered, plan_term, difficulty, topics
CATALOG = [
    ("UNI101", "Academic Writing", 2, "UNI", [], "Both", 1, 0.3, "essay structure;citation and referencing;academic argument;revision and editing"),
    ("UNI102", "Critical Thinking", 2, "UNI", [], "Both", 2, 0.3, "logical fallacies;evidence evaluation;argument mapping;decision making"),
    ("UNI201", "Ethics and Society", 2, "UNI", ["UNI101"], "Both", 3, 0.3, "professional ethics;social responsibility;case analysis;codes of conduct"),
    ("UNI202", "Communication Skills", 2, "UNI", ["UNI101"], "Both", 4, 0.2, "presentation skills;report writing;teamwork;negotiation"),
    ("UNI301", "Entrepreneurship", 2, "UNI", ["UNI201"], "Both", 7, 0.4, "business models;startup financing;market validation;pitching"),
    ("MTH101", "Calculus I", 3, "SCI", [], "Both", 1, 1.6, "limits;derivatives;applications of derivatives;integration basics"),
    ("MTH102", "Calculus II", 3, "SCI", ["MTH101"], "Both", 2, 2.3, "techniques of integration;sequences and series;multivariable functions;partial derivatives"),
    ("MTH201", "Linear Algebra", 3, "SCI", ["MTH101"], "Both", 3, 1.4, "matrices;determinants;vector spaces;eigenvalues"),
    ("MTH202", "Discrete Mathematics", 3, "SCI", ["MTH101"], "Both", 3, 1.5, "logic and proofs;sets and relations;graph theory;combinatorics"),
    ("STA201", "Probability and Statistics", 3, "SCI", ["MTH102"], "Both", 4, 2.0, "probability axioms;random variables;distributions;descriptive statistics"),
    ("STA301", "Statistical Inference", 3, "SCI", ["STA201"], "Both", 6, 1.8, "estimation;hypothesis testing;regression;analysis of variance"),
    ("PHY101", "Physics I", 3, "SCI", [], "Both", 1, 1.3, "kinematics;Newton's laws;energy and work;oscillations"),
    ("CS101", "Introduction to Programming", 3, "MAJ", [], "Both", 1, 1.0, "variables and types;control flow;functions;arrays and strings"),
    ("CS102", "Data Structures", 3, "MAJ", ["CS101"], "Both", 2, 1.5, "linked lists;stacks and queues;trees;hash tables"),
    ("CS201", "Object-Oriented Programming", 3, "MAJ", ["CS101"], "Both", 3, 1.0, "classes and objects;inheritance;polymorphism;design patterns"),
    ("CS202", "Database Systems", 3, "MAJ", ["CS102"], "Both", 4, 1.0, "relational model;SQL;normalization;transactions"),
    ("CS203", "Computer Organization", 3, "MAJ", ["CS101"], "Both", 3, 1.3, "number systems;logic gates;processor design;memory hierarchy"),
    ("CS204", "Algorithms", 3, "MAJ", ["CS102", "MTH202"], "Both", 4, 2.2, "complexity analysis;divide and conquer;dynamic programming;graph algorithms"),
    ("CS301", "Operating Systems", 3, "MAJ", ["CS203", "CS102"], "Fall", 5, 1.6, "processes and threads;scheduling;memory management;file systems"),
    ("CS302", "Computer Networks", 3, "MAJ", ["CS203"], "Spring", 6, 1.2, "network layers;TCP/IP;routing;network security basics"),
    ("CS303", "Software Engineering", 3, "MAJ", ["CS201", "CS202"], "Fall", 5, 0.8, "requirements engineering;UML modelling;testing;agile methods"),
    ("CS304", "Data Mining", 3, "MAJ", ["CS202", "STA201"], "Fall", 5, 1.4, "data preprocessing;classification;clustering;association rules"),
    ("CS305", "Machine Learning", 3, "MAJ", ["STA201", "MTH201", "CS102"], "Spring", 6, 1.9, "supervised learning;model evaluation;neural networks;regularization"),
    ("CS401", "Graduation Project I", 3, "MAJ", ["CS303"], "Fall", 7, 0.5, "project proposal;literature review;system design;prototype"),
    ("CS402", "Graduation Project II", 3, "MAJ", ["CS401"], "Spring", 8, 0.5, "implementation;evaluation;thesis writing;defence"),
    ("BUS101", "Principles of Management", 3, "BUS", [], "Both", 1, 0.6, "planning;organizing;leadership;control"),
    ("BUS102", "Financial Accounting", 3, "BUS", [], "Both", 2, 1.2, "accounting equation;journal entries;financial statements;ratios"),
    ("BUS201", "Marketing", 3, "BUS", ["BUS101"], "Both", 4, 0.7, "market segmentation;consumer behaviour;marketing mix;branding"),
    ("BUS202", "Managerial Accounting", 3, "BUS", ["BUS102"], "Both", 5, 1.5, "cost behaviour;budgeting;variance analysis;decision costing"),
    ("ECO101", "Microeconomics", 3, "BUS", [], "Both", 2, 1.0, "demand and supply;elasticity;market structures;consumer theory"),
    ("BUS301", "Operations Management", 3, "ELEC", ["BUS101", "STA201"], "Spring", 6, 1.1, "process design;inventory control;quality management;supply chains"),
    ("BUS302", "Business Analytics", 3, "ELEC", ["STA201"], "Both", 6, 1.2, "descriptive analytics;forecasting;dashboards;decision modelling"),
    ("ECO102", "Macroeconomics", 3, "ELEC", ["ECO101"], "Both", 5, 1.0, "national income;inflation;monetary policy;fiscal policy"),
    ("CS403", "Information Security", 3, "ELEC", ["CS302"], "Fall", 7, 1.3, "cryptography;authentication;network attacks;risk management"),
    ("CS404", "Cloud Computing", 3, "ELEC", ["CS301"], "Spring", 8, 1.0, "virtualization;containers;cloud services;scalability"),
    ("HUM210", "History of Science", 2, "ELEC", ["UNI101"], "Both", 3, 0.3, "ancient science;scientific revolution;modern physics;technology and society"),
    ("HUM220", "Introduction to Psychology", 2, "ELEC", ["UNI101"], "Both", 3, 0.4, "learning;memory;personality;research methods"),
    ("HUM230", "World Literature", 2, "ELEC", [], "Both", 3, 0.4, "narrative forms;poetry;drama;cultural context"),
    ("HUM310", "Philosophy of Technology", 2, "ELEC", ["UNI201"], "Both", 5, 0.5, "technology and values;automation;privacy;responsible innovation"),
    ("ELE301", "Data Visualization", 3, "ELEC", ["CS101"], "Both", 3, 0.7, "visual perception;chart design;dashboards;storytelling with data"),
    ("ELE302", "Web Development", 3, "ELEC", ["CS101"], "Both", 3, 0.8, "HTML and CSS;JavaScript;server-side basics;REST services"),
    ("ELE303", "Mobile Applications", 3, "ELEC", ["CS201"], "Both", 5, 0.9, "mobile UI;app lifecycle;local storage;publishing"),
    ("ELE304", "Project Management", 3, "ELEC", ["BUS101"], "Both", 4, 0.6, "scheduling;risk planning;cost control;stakeholder management"),
    ("ELE401", "Big Data Technologies", 3, "ELEC", ["CS304"], "Fall", 7, 1.2, "distributed storage;MapReduce;stream processing;data lakes"),
    ("ELE402", "Natural Language Processing", 3, "ELEC", ["CS305"], "Spring", 8, 1.5, "tokenization;language models;text classification;sequence tagging"),
    ("ELE403", "Digital Marketing", 3, "ELEC", ["BUS201"], "Both", 6, 0.6, "search marketing;social media;analytics;campaign design"),
]

AREA_Q = {"MTH", "STA", "PHY", "CS"}
AREA_V = {"UNI", "HUM", "BUS", "ECO"}

HARD_PAIRS = {("CS204", "CS303"): -11.0, ("CS304", "CS305"): -10.0, ("MTH201", "CS203"): -9.0}
SYNERGY = {("ELE301", "BUS302"): 6.0, ("ELE301", "CS304"): 5.0, ("ELE304", "CS401"): 5.0,
           ("ELE302", "CS303"): 4.5}
SUMMER_COURSES = {"UNI101", "UNI102", "UNI201", "UNI202", "MTH101", "MTH201", "STA201", "PHY101", "CS101", "CS201",
                  "BUS101", "BUS102", "BUS201", "ECO101", "ECO102", "HUM210", "HUM220", "HUM230", "ELE301", "ELE302",
                  "ELE304", "ELE403"}
DAY_PATTERNS = ["Sun/Tue", "Mon/Wed", "Sat/Mon", "Tue/Thu"]
SLOTS = [("08:30", "10:00"), ("10:15", "11:45"), ("12:00", "13:30"), ("13:45", "15:15")]
MATERIAL_EFFECT = {"CS302": -0.9, "BUS202": -0.7, "MTH202": -0.6}
WEAK_MODEL_ANSWER = {"CS302", "BUS202", "MTH202"}

AUTHORS = ["Dr. Amira Hassan", "Dr. Omar Nabil", "Dr. Salma Fathy", "Dr. Karim Adel",
           "Dr. Hana Mostafa", "Dr. Youssef Ragab", "Dr. Laila Samir", "Dr. Tarek Zaki"]


# --------------------------------------------------------------------------- bylaws
def build_bylaws_dict() -> dict:
    courses = []
    for cid, name, cr, cat, pre, off, plan, _d, topics in CATALOG:
        dept = "".join(ch for ch in cid if ch.isalpha())
        level = int(cid[len(dept)])
        mcc = 75 if cid == "CS401" else (60 if cid in ("ELE401", "ELE402") else 0)
        courses.append(dict(course_id=cid, name=name, credits=cr, level=level, dept=dept,
                            category=cat, prereqs=pre, offered=off, plan_term=plan,
                            min_credits_completed=mcc, topics=topics, summer=cid in SUMMER_COURSES))
    req = {}
    for c in courses:
        req[c["category"]] = req.get(c["category"], 0) + (c["credits"] if c["category"] != "ELEC" else 0)
    req["ELEC"] = 21
    return {
        "college": "Demo College of Computing and Business",
        "program": "General Program (Credit-Hour System)",
        "grading_scale": [
            {"letter": "A", "points": 4.0, "min_score": 90, "pass": True},
            {"letter": "A-", "points": 3.7, "min_score": 85, "pass": True},
            {"letter": "B+", "points": 3.3, "min_score": 80, "pass": True},
            {"letter": "B", "points": 3.0, "min_score": 75, "pass": True},
            {"letter": "B-", "points": 2.7, "min_score": 70, "pass": True},
            {"letter": "C+", "points": 2.3, "min_score": 65, "pass": True},
            {"letter": "C", "points": 2.0, "min_score": 60, "pass": True},
            {"letter": "C-", "points": 1.7, "min_score": 55, "pass": True},
            {"letter": "D", "points": 1.0, "min_score": 50, "pass": True},
            {"letter": "F", "points": 0.0, "min_score": 0, "pass": False},
        ],
        "graduation": {"total_credits": sum(req.values()), "min_gpa": 2.0,
                       "category_requirements": req,
                       "category_names": {"UNI": "University requirements", "SCI": "Mathematics & science",
                                          "MAJ": "Major (computing) core", "BUS": "Business core",
                                          "ELEC": "Electives"}},
        "credit_load": [
            {"min_gpa": 0.0, "max_gpa": 2.0, "max_credits": 12},
            {"min_gpa": 2.0, "max_gpa": 3.0, "max_credits": 15},
            {"min_gpa": 3.0, "max_gpa": 4.01, "max_credits": 18},
        ],
        "min_credits_full_time": 9,
        "final_semester_extra": 3,
        "probation_gpa": 2.0,
        "repeat_rule": {"repeatable_below_points": 2.0, "max_grade_points_on_repeat": 3.0,
                        "policy": "latest_attempt_counts"},
        "summer": {"enabled": True, "max_credits": 9},
        "elective_categories": ["ELEC"],
        "qa_requirements": {"per_course_once": ["Course Specification"],
                            "per_course_term": ["Exam Paper", "Model Answer", "Course Report"]},
        "courses": courses,
    }


def term_name(ti: int) -> str:
    season = "Fall" if ti % 2 == 0 else "Spring"
    year = START_YEAR + (ti + 1) // 2
    return f"{season} {year}"


# ------------------------------------------------------------------------ simulation
def simulate(bl: Bylaws, rng: np.random.Generator):
    diff = {c[0]: c[7] for c in CATALOG}
    cr = bl.courses["credits"].to_dict()
    cat = bl.courses["category"].to_dict()
    dept = bl.courses["dept"].to_dict()
    pre = bl.courses["prereqs"].to_dict()
    offered = bl.courses["offered"].to_dict()
    plan = bl.courses["plan_term"].to_dict()
    mcc = bl.courses["min_credits_completed"].to_dict()
    core = [c for c in cr if cat[c] != "ELEC"]
    elec = [c for c in cr if cat[c] == "ELEC"]
    elec_req = bl.category_req["ELEC"]

    mat_eff = {c: MATERIAL_EFFECT.get(c, rng.normal(0, 0.25)) for c in cr}
    instr_of = {}      # course -> list of instructor ids
    iq = {}            # instructor quality
    k = 1
    for c in cr:
        ids = []
        for _ in range(3):
            iid = f"INS{k:03d}"
            k += 1
            iq[iid] = rng.normal(0, 0.7)
            ids.append(iid)
        instr_of[c] = ids
    for iid in list(iq)[::23][:4]:      # a few clearly weak instructors
        iq[iid] = -1.7
    term_instr: dict[tuple, str] = {}

    def instructor(c, ti):
        key = (c, ti)
        if key not in term_instr:
            term_instr[key] = instr_of[c][int(rng.integers(0, 3))]
        return term_instr[key]

    students, rows = [], []
    sid = 100000
    for cohort, n in COHORT_SIZES.items():
        for _ in range(n):
            sid += int(rng.integers(1, 9))
            zhs = rng.normal()
            tq = 0.55 * zhs + 0.835 * rng.normal()
            tv = 0.45 * zhs + 0.893 * rng.normal()
            eff = rng.normal()
            slope = rng.normal(0, 0.7)
            amb = int(rng.choice([12, 15, 18], p=[0.25, 0.55, 0.20]))
            hs = float(np.clip(86 + 6 * zhs, 60, 100))
            student_id = f"S{sid}"
            start = (cohort - START_YEAR) * 2
            last, attempts, first_term = {}, {}, {}
            status = "Active"
            n_term = 0
            for ti in range(start, N_TERMS):
                n_term += 1
                season = "Fall" if ti % 2 == 0 else "Spring"
                qh = sum(cr[c] for c in last)
                qp = sum(cr[c] * g for c, (g, _) in last.items())
                gpa = qp / qh if qh else None
                passed = {c for c, (g, _) in last.items() if g >= 1.0}
                pcr = sum(cr[c] for c in passed)
                elec_done = sum(cr[c] for c in passed if cat[c] == "ELEC")
                if all(c in passed for c in core) and elec_done >= elec_req and gpa and gpa >= 2.0:
                    status = "Graduated"
                    break
                if n_term >= 2 and gpa is not None:
                    p = 0.01 + (0.17 if gpa < 1.5 else 0.07 if gpa < 2.0 else 0.0)
                    if rng.random() < p:
                        status = "Withdrawn"
                        break
                cap = min(amb, bl.max_credits(gpa))
                chosen, load = [], 0

                def ok(c):
                    return (c not in passed and offered[c] in ("Both", season)
                            and all(p in passed for p in pre[c]) and pcr >= mcc[c])
                cand = [c for c in core if ok(c)]
                cand.sort(key=lambda c: (0 if attempts.get(c) else 1, plan[c], rng.random()))
                for c in cand:
                    if not attempts.get(c) and rng.random() < 0.07:
                        continue
                    if load + cr[c] <= cap:
                        chosen.append(c)
                        load += cr[c]
                if n_term >= 3 and elec_done < elec_req:
                    pool = [c for c in elec if ok(c) and c not in chosen]
                    rng.shuffle(pool)
                    taken, room = 0, elec_req - elec_done
                    for c in pool:
                        if taken >= (3 if n_term >= 5 else 2) or room <= 0:
                            break
                        if load + cr[c] <= cap and cr[c] <= room + 1 and rng.random() < 0.8:
                            chosen.append(c)
                            load += cr[c]
                            room -= cr[c]
                            taken += 1
                # improvement retakes (grade below C) – bylaw repeat rule
                if rng.random() < 0.3:
                    weak = [c for c, (g, _) in last.items()
                            if 1.0 <= g < 2.0 and offered[c] in ("Both", season) and c not in chosen]
                    if weak and load + cr[weak[0]] <= max(cap, 12):
                        chosen.append(weak[0])
                        load += cr[weak[0]]
                if not chosen:
                    continue
                # ----- grades for the term
                new = {}
                for c in chosen:
                    area = dept[c]
                    apt = tq if area in AREA_Q else tv if area in AREA_V else (tq + tv) / 2
                    ps = [last[p][1] for p in pre[c] if p in last]
                    pre_eff = 0.35 * (np.mean(ps) - 70) if ps else 0.0
                    s = 77 + 6.5 * apt + 3.0 * eff + slope * n_term * 0.9 - 6.0 * diff[c] + pre_eff
                    s += 3.0 * iq[instructor(c, ti)]
                    s -= 1.3 * max(0, load - 16)
                    if load <= 12:
                        s += 1.0
                    for (a, b), v in HARD_PAIRS.items():
                        if (c == b and a in chosen) or (c == a and b in chosen):
                            s += v
                    for (a, b), v in SYNERGY.items():
                        if c == b and a in first_term and first_term[a] < ti:
                            s += v
                    n_att = attempts.get(c, 0)
                    if n_att:
                        s += 4.0
                    s += rng.normal(0, 7.5)
                    if n_att:
                        s = min(s, 77.0)           # repeat cap: grade B
                    s = float(np.clip(s, 20, 100))
                    letter = bl.letter_for_score(s)
                    new[c] = (bl.grade_points(letter), s)
                    rows.append((student_id, c, term_name(ti), letter, instructor(c, ti)))
                for c, v in new.items():
                    last[c] = v
                    attempts[c] = attempts.get(c, 0) + 1
                    first_term.setdefault(c, ti)
            students.append(dict(student_id=student_id, cohort_year=cohort,
                                 entry_term=f"Fall {cohort}", high_school_score=round(hs, 1),
                                 status=status))
    enr = pd.DataFrame(rows, columns=["student_id", "course_id", "term", "grade", "instructor_id"])
    return pd.DataFrame(students), enr, mat_eff, iq, diff


NEG = {
    "teaching": ["The instructor explained too fast and the lectures were unclear.",
                 "Lectures were boring and hard to follow, the instructor was not helpful.",
                 "Teaching style was confusing, I could not understand the explanations."],
    "materials": ["The slides and textbook were outdated and had no examples.",
                  "Course materials were poor and difficult to find.",
                  "Lab materials were missing and the notes were incomplete."],
    "assessment": ["Exam questions did not match what was taught and grading felt unfair.",
                   "Assessment was unclear and the marking was inconsistent.",
                   "The exams were too hard compared with the lectures."],
    "workload": ["Too much homework, the workload was overwhelming.",
                 "The pace was too fast with too many assignments.",
                 "Heavy workload and not enough time for projects."],
}
POS = ["Great instructor, very clear explanations.", "Excellent course, I learned a lot.",
       "Helpful materials and fair exams.", "The labs were useful and well organized.",
       "Very good course, the instructor was supportive and engaging.", "Clear slides, interesting topics, fair grading."]
NEUTRAL = ["The course was okay overall.", "Average course, some parts were good.", "Fine, nothing special."]


def make_comments(teach, mats, assess, work, overall, rng):
    n = len(teach)
    M = np.vstack([teach, mats, assess, work]).T
    aspects = ["teaching", "materials", "assessment", "workload"]
    out = [""] * n
    has = rng.random(n) < 0.38
    for i in np.where(has)[0]:
        worst = int(M[i].argmin())
        if M[i, worst] <= 2:
            txt = str(rng.choice(NEG[aspects[worst]]))
            if rng.random() < 0.3:
                other = int(np.argsort(M[i])[1])
                if M[i, other] <= 3:
                    txt += " " + str(rng.choice(NEG[aspects[other]]))
        elif overall[i] >= 4:
            txt = str(rng.choice(POS))
        else:
            txt = str(rng.choice(NEUTRAL))
        out[i] = txt
    return out


def apply_actions(bl, surveys: pd.DataFrame, rng: np.random.Generator, thr: float = 3.4):
    """Quality actions: a low-rated course-term may get an improvement plan; the NEXT term's ratings improve
    for part of the respondents (planted effect, so the impact analysis has something real to find)."""
    sv = surveys.copy()
    order = {t: i for i, t in enumerate(sorted(sv["term"].unique(), key=lambda t: (int(t.split()[-1]), t.split()[0] == "Fall")))}
    terms = sorted(order, key=order.get)
    actions = []
    for ti, t in enumerate(terms[:-1]):
        nxt = terms[ti + 1]
        cur = sv[sv["term"] == t].groupby("course_id")["q_overall"].agg(["mean", "size"])
        for cid, r in cur[(cur["mean"] < thr) & (cur["size"] >= 15)].iterrows():
            if rng.random() < 0.65:
                actions.append(dict(course_id=cid, term=t, rating=float(r["mean"])))
                m = (sv["course_id"] == cid) & (sv["term"] == nxt)
                for col in ("q_overall", "q_teaching", "q_materials"):
                    bump = m & (rng.random(len(sv)) < 0.45)
                    sv.loc[bump, col] = (sv.loc[bump, col] + 1).clip(upper=5)
    return sv, actions


def make_surveys(bl, enr, mat_eff, iq, diff, rng):
    s = enr.sample(frac=0.55, random_state=int(rng.integers(0, 1_000_000))).copy()
    gp = s["grade"].map(bl.grade_points).to_numpy()
    q = s["instructor_id"].map(iq).to_numpy()
    mat = s["course_id"].map(mat_eff).to_numpy()
    d = s["course_id"].map(diff).to_numpy()
    n = len(s)

    def lik(x):
        return np.clip(np.rint(x), 1, 5).astype(int)
    teach = lik(3.7 + 0.55 * q + 0.15 * (gp - 2.7) + rng.normal(0, 0.8, n))
    mats = lik(3.6 + mat + rng.normal(0, 0.85, n))
    assess = lik(3.6 + 0.3 * (gp - 2.7) - 0.3 * (d - 1) + rng.normal(0, 0.8, n))
    work = lik(3.5 - 0.4 * (d - 1) + rng.normal(0, 0.9, n))
    overall = lik(0.4 * teach + 0.2 * mats + 0.2 * assess + 0.2 * work + rng.normal(0, 0.4, n))
    crng = np.random.default_rng(int(rng.bit_generator.state["state"]["state"] % 1000003) + 7)
    comments = make_comments(teach, mats, assess, work, overall, crng)
    out = pd.DataFrame({"survey_id": [f"SV{i:06d}" for i in range(1, n + 1)],
                        "course_id": s["course_id"].to_numpy(), "term": s["term"].to_numpy(),
                        "instructor_id": s["instructor_id"].to_numpy(),
                        "q_teaching": teach, "q_materials": mats, "q_assessment": assess,
                        "q_workload": work, "q_overall": overall, "comment": comments})
    return out


# -------------------------------------------------------------------------- documents
def make_documents(out: Path, bl: Bylaws, enr: pd.DataFrame, surveys: pd.DataFrame,
                   rng: np.random.Generator, actions: list | None = None) -> pd.DataFrame:
    docdir = out / "documents"
    docdir.mkdir(parents=True, exist_ok=True)
    enr = enr.copy()
    enr["gp"] = enr["grade"].map(bl.grade_points)
    cs = enr.groupby(["course_id", "term"]).agg(
        n=("gp", "size"), mean_gp=("gp", "mean"),
        pass_rate=("gp", lambda x: (x >= 1.0).mean()),
        fail_rate=("gp", lambda x: (x < 1.0).mean())).reset_index()
    sv = surveys.groupby(["course_id", "term"]).agg(
        overall=("q_overall", "mean"), responses=("q_overall", "size"),
        teaching=("q_teaching", "mean"), materials=("q_materials", "mean")).reset_index()
    cs = cs.merge(sv, on=["course_id", "term"], how="left")
    terms = [term_name(t) for t in range(N_TERMS - 6, N_TERMS)]
    docs = []

    def add(title, dtype, course, term, dept, conf, text, year=None):
        did = f"DOC{len(docs) + 1:05d}"
        (docdir / f"{did}.txt").write_text(text, encoding="utf-8")
        yr = year if year is not None else (int(term.split()[-1]) if term else 2025)
        docs.append(dict(doc_id=did, title=title, doc_type=dtype, course_id=course or "",
                         term=term or "", year=yr, department=dept, confidentiality=conf,
                         author=str(rng.choice(AUTHORS)), filename=f"documents/{did}.txt",
                         tags=f"{dept},{dtype.lower().replace(' ', '-')}"))

    for _, c in bl.courses.iterrows():
        cid, name, dept = c["course_id"], c["name"], c["dept"]
        topics = [t.strip() for t in c["topics"].split(";")]
        if rng.random() > 0.05:
            pre = ", ".join(c["prereqs"]) or "None"
            text = (f"COURSE SPECIFICATION\n{cid} – {name}\nCredit hours: {c['credits']}   Level: {c['level']}   "
                    f"Offered: {c['offered']}\nPrerequisites: {pre}\n\n"
                    f"Course description: This course introduces {topics[0]} and builds towards {topics[-1]}.\n\n"
                    "Intended learning outcomes:\n" +
                    "\n".join(f"  CLO{i + 1}. Demonstrate understanding of {t}." for i, t in enumerate(topics)) +
                    "\n\nAssessment: coursework 40%, midterm 20%, final examination 40%.\n"
                    "Teaching methods: lectures, labs and tutorials. Textbook and references are listed in the syllabus.")
            add(f"{cid} Course Specification", "Course Specification", cid, "", dept, "Public", text, 2024)
        offered_terms = cs[cs.course_id == cid]
        for term in terms:
            row = offered_terms[offered_terms.term == term]
            if row.empty:
                continue
            r = row.iloc[0]
            if rng.random() > 0.08:
                qs = "\n".join(f"Q{i + 1} ({10 if i < 4 else 20} marks) Explain and apply {t}; "
                               "support your answer with an example." for i, t in enumerate(topics))
                add(f"{cid} Final Exam Paper {term}", "Exam Paper", cid, term, dept, "Confidential",
                    f"FINAL EXAMINATION – {term}\n{cid} {name}\nDuration: 2 hours   Total: 60 marks\n"
                    f"Answer all questions.\n\n{qs}\n\nEnd of paper.")
            miss_ma = 0.6 if cid in WEAK_MODEL_ANSWER else 0.08
            if rng.random() > miss_ma:
                ans = "\n".join(f"Q{i + 1}: full marks for correct definition of {t}, worked example and "
                                "justification; partial credit for incomplete reasoning." for i, t in enumerate(topics))
                add(f"{cid} Model Answer {term}", "Model Answer", cid, term, dept, "Confidential",
                    f"MODEL ANSWER AND MARKING SCHEME – {term}\n{cid} {name}\n\n{ans}")
            if rng.random() > 0.07:
                issues = ("High failure rate observed. Remedial sessions and additional tutorial hours "
                          "are recommended; the prerequisite knowledge of enrolled students should be reviewed. "
                          if r.fail_rate > 0.12 else
                          "Results are within the expected range. No corrective action required. ")
                if pd.notna(r.overall) and r.overall < 3.3:
                    issues += ("Student feedback is below the quality threshold; teaching methods and "
                               "learning materials will be reviewed with the department. ")
                ov = f"{r.overall:.2f}" if pd.notna(r.overall) else "n/a"
                add(f"{cid} Course Report {term}", "Course Report", cid, term, dept, "Internal",
                    f"COURSE REPORT – {term}\n{cid} {name}\n\nEnrolment: {int(r.n)} students\n"
                    f"Pass rate: {r.pass_rate:.1%}   Failure rate: {r.fail_rate:.1%}   "
                    f"Mean grade points: {r.mean_gp:.2f}\nStudent survey overall rating: {ov} / 5 "
                    f"({0 if pd.isna(r.responses) else int(r.responses)} responses)\n\n"
                    f"Learning outcome attainment: {', '.join(f'CLO{i + 1} {int(rng.integers(62, 93))}%' for i in range(len(topics)))}.\n\n"
                    f"Issues and actions: {issues}\nImprovement plan: update examples for {topics[0]} "
                    f"and strengthen practice for {topics[-1]}.")

    for term in terms:
        t = cs[cs.term == term].dropna(subset=["overall"]).sort_values("overall")
        low = ", ".join(f"{a} ({b:.2f})" for a, b in zip(t.course_id.head(3), t.overall.head(3)))
        high = ", ".join(f"{a} ({b:.2f})" for a, b in zip(t.course_id.tail(3), t.overall.tail(3)))
        add(f"Student Survey Summary {term}", "Survey Report", "", term, "QA", "Internal",
            f"STUDENT SURVEY SUMMARY – {term}\nResponses: {int(t.responses.sum())}\n"
            f"Lowest rated courses: {low}\nHighest rated courses: {high}\n"
            "Recommendation: share results with department heads and track agreed actions.")
        worst = cs[cs.term == term].sort_values("fail_rate", ascending=False).head(3)
        flagged = ", ".join(f"{a} ({b:.0%} fail)" for a, b in zip(worst.course_id, worst.fail_rate))
        for m in range(1, 4):
            add(f"QA Committee Minutes {term} – Meeting {m}", "Committee Minutes", "", term, "QA", "Internal",
                f"QUALITY ASSURANCE COMMITTEE – MEETING {m}, {term}\nAttendees: {', '.join(rng.choice(AUTHORS, 4, replace=False))}\n"
                f"Agenda: review of course results, archive completeness, survey follow-up.\n"
                f"Discussion: courses with the highest failure rates were {flagged}. "
                "The committee asked departments to submit improvement plans.\n"
                "Decisions: (1) complete missing model answers before the next exam period; "
                "(2) instructors with low survey scores will receive peer-observation support.")

    for y in range(2022, 2026):
        add(f"Annual QA Report {y - 1}/{y}", "Annual QA Report", "", f"Spring {y}", "QA", "Internal",
            f"ANNUAL QUALITY ASSURANCE REPORT {y - 1}/{y}\nKey indicators: student progression, graduation rate, "
            "course pass rates, student satisfaction and archive compliance.\n"
            "The college continues to align its courses with the bylaws and to review curricula yearly.", year=y)

    policies = [
        ("Bylaws Summary – Grading and Credit Load", "Bylaws",
         "Grades range from A (4.0) to F (0.0). Maximum credit load is 12 for GPA below 2.0, 15 for GPA "
         "2.0 to 3.0 and 18 for GPA above 3.0, with three extra credits allowed in the final semester. "
         "Courses with a grade below C may be repeated; the repeat grade replaces the earlier grade and is capped at B."),
        ("Assessment and Examination Policy", "Policy",
         "Exam papers and model answers are confidential until results are approved. Papers are moderated by a second examiner."),
        ("Academic Integrity Policy", "Policy",
         "Plagiarism and cheating are violations. Cases are referred to the disciplinary committee."),
        ("Student Survey Policy", "Policy",
         "Surveys are anonymous. Results are aggregated by course and instructor and reported each term."),
        ("Document Retention Policy", "Policy",
         "Course files are kept for seven years. Confidential documents are accessible to authorised QA staff only."),
    ]
    for title, dtype, body in policies:
        add(title, dtype, "", "", "QA", "Confidential" if "Retention" in title else "Public",
            f"{title.upper()}\n\n{body}", 2024)

    arng = np.random.default_rng(99)
    for a in actions or []:
        name = bl.name(a["course_id"])
        doc_id = f"DOC{len(docs) + 1:05d}"
        text = (f"IMPROVEMENT ACTION PLAN – {a['term']}\n{a['course_id']} {name}\n\n"
                f"Trigger: overall student rating {a['rating']:.2f}/5 is below the quality threshold of 3.4.\n"
                "Actions: (1) peer observation of two lectures; (2) refresh slides, examples and lab materials; "
                "(3) mid-term feedback pulse survey; (4) report progress to the QA committee next term.\n"
                "Owner: course coordinator. Review: end of next term.")
        (docdir / f"{doc_id}.txt").write_text(text, encoding="utf-8")
        docs.append(dict(doc_id=doc_id, title=f"{a['course_id']} Improvement Plan {a['term']}", doc_type="Improvement Plan",
                         course_id=a["course_id"], term=a["term"], year=int(a["term"].split()[-1]),
                         department="".join(ch for ch in a["course_id"] if ch.isalpha()), confidentiality="Internal",
                         author=str(arng.choice(AUTHORS)), filename=f"documents/{doc_id}.txt",
                         tags="improvement-plan,quality-action"))
    manifest = pd.DataFrame(docs)
    manifest.to_csv(out / "documents.csv", index=False)
    return manifest


def make_timetable(bl: Bylaws, rng: np.random.Generator) -> pd.DataFrame:
    """One or two weekly sections per course and season (Fall/Spring/Summer)."""
    rows = []
    for cid, c in bl.courses.iterrows():
        for season in ("Fall", "Spring", "Summer"):
            if not bl.offered_in(cid, season):
                continue
            n_sec = 2 if (c["level"] <= 2 and c["credits"] >= 3) else 1
            used = set()
            for k in range(n_sec):
                while True:
                    pat, slot = DAY_PATTERNS[int(rng.integers(0, 4))], SLOTS[int(rng.integers(0, 4))]
                    if (pat, slot) not in used:
                        used.add((pat, slot))
                        break
                days = pat if c["credits"] >= 3 else pat.split("/")[0]
                rows.append(dict(course_id=cid, season=season, section=f"{cid}-{k + 1}", days=days,
                                 start=slot[0], end=slot[1]))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------ main
# bump when the generated files change shape (e.g. dirty raw export), so a stale data/synthetic folder is rebuilt
GEN_VERSION = "2-dirty-raw"


def is_current(out_dir: str | Path) -> bool:
    f = Path(out_dir) / ".gen_version"
    return (Path(out_dir) / "bylaws.json").exists() and f.exists() and f.read_text().strip() == GEN_VERSION


def generate(out_dir: str | Path, seed: int = 42, verbose: bool = False) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    raw = build_bylaws_dict()
    (out / "bylaws.json").write_text(json.dumps(raw, indent=2), encoding="utf-8")
    bl = Bylaws(raw)
    students, enr, mat_eff, iq, diff = simulate(bl, rng)
    surveys = make_surveys(bl, enr, mat_eff, iq, diff, rng)
    surveys, actions = apply_actions(bl, surveys, np.random.default_rng(seed + 3))
    make_documents(out, bl, enr, surveys, rng, actions)
    make_timetable(bl, np.random.default_rng(seed + 1)).to_csv(out / "timetable.csv", index=False)
    # raw export = DIRTY on purpose (nulls, duplicates, inconsistent labels, impossible values); the loader cleans it
    from .dirt import make_dirty
    d_students, d_enr, d_surveys = make_dirty(students, enr, surveys, seed)
    d_students.to_csv(out / "students.csv", index=False)
    d_enr.to_csv(out / "enrollments.csv", index=False)
    d_surveys.to_csv(out / "surveys.csv", index=False)
    (out / ".gen_version").write_text(GEN_VERSION)
    if verbose:
        print(f"students={len(students)} enrollments={len(enr)} surveys={len(surveys)}")
    return out


if __name__ == "__main__":
    import sys
    generate(sys.argv[1] if len(sys.argv) > 1 else "data/synthetic", verbose=True)
