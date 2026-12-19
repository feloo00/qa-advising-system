"""Weekly lecture timetable helpers: sections, clash detection and a weekly grid."""
from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

DAY_ORDER = ["Sat", "Sun", "Mon", "Tue", "Wed", "Thu", "Fri"]
_CACHE: dict[int, tuple] = {}


@dataclass(frozen=True)
class Section:
    section: str
    course_id: str
    days: frozenset
    start: int   # minutes after midnight
    end: int

    @property
    def label(self) -> str:
        d = "/".join(sorted(self.days, key=DAY_ORDER.index))
        return f"{d} {_fmt(self.start)}-{_fmt(self.end)}"


def _fmt(m: int) -> str:
    return f"{m // 60:02d}:{m % 60:02d}"


def _min(hhmm: str) -> int:
    h, m = str(hhmm).strip().split(":")[:2]
    return int(h) * 60 + int(m)


def _days(txt: str) -> frozenset:
    out = set()
    for tok in re.split(r"[\/,;\s]+", str(txt).strip()):
        if tok:
            out.add(tok[:3].capitalize())
    return frozenset(out)


def sections_for(timetable: pd.DataFrame) -> dict[tuple[str, str], list[Section]]:
    """{(course_id, season): [Section, ...]} (cached per dataframe object)."""
    hit = _CACHE.get(id(timetable))
    if hit is not None and hit[0] is timetable:
        return hit[1]
    out: dict[tuple[str, str], list[Section]] = {}
    for r in timetable.itertuples():
        out.setdefault((r.course_id, r.season), []).append(
            Section(r.section, r.course_id, _days(r.days), _min(r.start), _min(r.end)))
    _CACHE[id(timetable)] = (timetable, out)
    return out


def clash(a: Section, b: Section) -> bool:
    return bool(a.days & b.days) and a.start < b.end and b.start < a.end


def allowed(sections: list[Section], blocked_days: set[str] | None, earliest: int | None) -> list[Section]:
    return [s for s in sections if not (blocked_days and s.days & blocked_days)
            and not (earliest is not None and s.start < earliest)]


def weekly_grid(chosen: list[tuple[str, Section | None]]) -> pd.DataFrame:
    slots = sorted({(s.start, s.end) for _, s in chosen if s})
    days = [d for d in DAY_ORDER if any(s and d in s.days for _, s in chosen)]
    rows = {f"{_fmt(a)}-{_fmt(b)}": {d: "" for d in days} for a, b in slots}
    for cid, s in chosen:
        if not s:
            continue
        for d in s.days:
            cell = rows[f"{_fmt(s.start)}-{_fmt(s.end)}"]
            cell[d] = (cell[d] + " / " if cell[d] else "") + cid
    return pd.DataFrame.from_dict(rows, orient="index", columns=days)
