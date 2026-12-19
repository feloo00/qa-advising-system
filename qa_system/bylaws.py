"""College bylaws model: grading scale, credit-load rules, graduation rules and
the course catalogue with prerequisites.  Everything is read from bylaws.json,
so a different college only needs a different file."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

DEFAULT_QA_REQUIREMENTS = {
    "per_course_once": ["Course Specification"],
    "per_course_term": ["Exam Paper", "Model Answer", "Course Report"],
}


class Bylaws:
    def __init__(self, raw: dict):
        self.raw = raw
        self.college = raw.get("college", "College")
        self.program = raw.get("program", "General Program")
        scale = pd.DataFrame(raw["grading_scale"]).sort_values("points", ascending=False)
        self.scale = scale.reset_index(drop=True)
        self.points = {str(l).strip().upper(): float(p) for l, p in zip(scale.letter, scale.points)}
        passing = scale[scale["pass"]]
        self.pass_points = float(passing.points.min())
        self.graduation = raw["graduation"]
        self.load_rules = raw["credit_load"]
        self.min_load = raw.get("min_credits_full_time", 9)
        self.final_extra = raw.get("final_semester_extra", 3)
        self.repeat = raw["repeat_rule"]
        self.probation_gpa = raw.get("probation_gpa", 2.0)
        self.qa_requirements = raw.get("qa_requirements", DEFAULT_QA_REQUIREMENTS)

        courses = pd.DataFrame(raw["courses"])
        courses["prereqs"] = courses["prereqs"].apply(list)
        courses["min_credits_completed"] = courses.get(
            "min_credits_completed", pd.Series(0, index=courses.index)).fillna(0).astype(int)
        if "summer" not in courses:
            courses["summer"] = False
        courses["summer"] = courses["summer"].fillna(False).astype(bool)
        self.courses = courses.set_index("course_id", drop=False)
        sm = raw.get("summer", {})
        self.summer_enabled = bool(sm.get("enabled", False))
        self.summer_max = int(sm.get("max_credits", 9))
        self.category_req: dict[str, int] = dict(self.graduation["category_requirements"])
        self.elective_cats = set(raw.get("elective_categories", ["ELEC"]))
        self._desc_cache: dict[str, set] = {}

    # ---------------------------------------------------------------- io
    @classmethod
    def load(cls, path: str | Path) -> "Bylaws":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    # ------------------------------------------------------------ grades
    def grade_points(self, letter) -> float:
        if letter is None or (isinstance(letter, float) and pd.isna(letter)):
            return float("nan")
        return self.points.get(str(letter).strip().upper(), float("nan"))

    def letter_for_points(self, gp: float) -> str:
        diffs = (self.scale["points"] - gp).abs()
        # prefer the lower letter on ties
        idx = diffs[diffs == diffs.min()].index[-1]
        return str(self.scale.loc[idx, "letter"])

    def letter_for_score(self, score: float) -> str:
        for _, r in self.scale.iterrows():
            if score >= r["min_score"]:
                return str(r["letter"])
        return str(self.scale.iloc[-1]["letter"])

    # ------------------------------------------------------------- rules
    def offered_in(self, cid: str, season: str) -> bool:
        """Fall/Spring follow the 'offered' field; Summer is limited to courses flagged for summer."""
        if season == "Summer":
            return self.summer_enabled and bool(self.courses.loc[cid, "summer"])
        return self.courses.loc[cid, "offered"] in ("Both", season)

    def max_credits(self, gpa: float | None, remaining_to_grad: int | None = None, season: str | None = None) -> int:
        g = 0.0 if gpa is None or pd.isna(gpa) else float(gpa)
        cap = self.load_rules[-1]["max_credits"]
        for r in self.load_rules:
            if r["min_gpa"] <= g < r["max_gpa"]:
                cap = r["max_credits"]
                break
        if remaining_to_grad is not None and 0 < remaining_to_grad <= cap + self.final_extra:
            cap = max(cap, min(remaining_to_grad, cap + self.final_extra))
        if season == "Summer":
            cap = min(cap, self.summer_max)
        return int(cap)

    def standing(self, gpa: float | None) -> str:
        if gpa is None or pd.isna(gpa):
            return "New"
        if gpa < 1.5:
            return "Academic warning (severe)"
        if gpa < self.probation_gpa:
            return "Academic probation"
        if gpa >= 3.5:
            return "Honours"
        if gpa >= 3.0:
            return "Good standing (distinction range)"
        return "Good standing"

    # ----------------------------------------------------------- catalog
    def prereqs(self, cid: str) -> list[str]:
        return list(self.courses.loc[cid, "prereqs"]) if cid in self.courses.index else []

    def descendants(self, cid: str) -> set[str]:
        if cid in self._desc_cache:
            return self._desc_cache[cid]
        out: set[str] = set()
        for other, pr in self.courses["prereqs"].items():
            if cid in pr:
                out.add(other)
                out |= self.descendants(other)
        self._desc_cache[cid] = out
        return out

    def is_required(self, cid: str) -> bool:
        return self.courses.loc[cid, "category"] not in self.elective_cats

    def name(self, cid: str) -> str:
        return self.courses.loc[cid, "name"] if cid in self.courses.index else cid

    def label(self, cid: str) -> str:
        return f"{cid} – {self.name(cid)}"

    @property
    def total_credits(self) -> int:
        return int(self.graduation["total_credits"])
