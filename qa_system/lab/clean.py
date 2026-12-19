"""Interactive cleaning engine.  A cleaning recipe is a list of plain-dict steps
   {"op": ..., "params": {...}, "why": "justification"}
so the whole pipeline can be logged, exported as JSON and replayed on a new file (reproducibility)."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import profile as PF

OPS = {
    "drop_duplicates": "Drop duplicate rows",
    "drop_columns": "Drop columns",
    "drop_missing_cols": "Drop columns with too many missing values",
    "drop_missing_rows": "Drop rows with missing values",
    "impute": "Impute missing values",
    "convert": "Convert column type",
    "outliers": "Handle outliers",
    "standardize_text": "Standardise categorical text",
    "replace": "Replace values",
}


def apply_step(df: pd.DataFrame, step: dict) -> pd.DataFrame:
    op, p = step["op"], step.get("params", {})
    df = df.copy()
    cols = [c for c in p.get("cols", []) if c in df.columns]
    if op == "drop_duplicates":
        return df.drop_duplicates(keep="first").reset_index(drop=True)
    if op == "drop_columns":
        return df.drop(columns=cols)
    if op == "drop_missing_cols":
        keep = [c for c in df.columns if df[c].isna().mean() <= p.get("threshold", 0.5)]
        return df[keep]
    if op == "drop_missing_rows":
        sub = cols or list(df.columns)
        return df.dropna(subset=sub).reset_index(drop=True)
    if op == "impute":
        strat = p.get("strategy", "median")
        for c in cols:
            s = df[c]
            if not s.isna().any():
                continue
            if strat in ("mean", "median"):
                x = pd.to_numeric(s, errors="coerce")
                df[c] = x.fillna(x.mean() if strat == "mean" else x.median())
            elif strat == "mode":
                m = s.mode(dropna=True)
                df[c] = s.fillna(m.iloc[0]) if len(m) else s
            elif strat == "constant":
                v = p.get("value", 0)
                df[c] = s.fillna(pd.to_numeric(v, errors="ignore") if pd.api.types.is_numeric_dtype(s) else v)
            elif strat == "ffill":
                df[c] = s.ffill().bfill()
            elif strat == "interpolate":
                df[c] = pd.to_numeric(s, errors="coerce").interpolate(limit_direction="both")
        return df
    if op == "convert":
        to = p.get("to", "numeric")
        for c in cols:
            if to == "numeric":
                new = PF.to_number(df[c])
                lost = int(new.isna().sum() - df[c].isna().sum())
                if lost > 0.5 * max(df[c].notna().sum(), 1):
                    raise ValueError(f"'{c}': {lost} values are not numbers - conversion skipped")
                df[c] = new
            elif to == "datetime":
                df[c] = pd.to_datetime(df[c], errors="coerce")
            elif to == "category":
                df[c] = df[c].astype("category")
            elif to == "string":
                df[c] = df[c].astype("string")
            elif to == "integer":
                df[c] = pd.to_numeric(df[c], errors="coerce").round().astype("Int64")
        return df
    if op == "outliers":
        method, action, k = p.get("method", "iqr"), p.get("action", "cap"), p.get("k", 1.5)
        mask_any = pd.Series(False, index=df.index)
        for c in cols:
            x = pd.to_numeric(df[c], errors="coerce")
            if method == "zscore":
                mu, sd = x.mean(), x.std()
                lo, hi = mu - k * sd, mu + k * sd
            else:
                q1, q3 = x.quantile([0.25, 0.75])
                lo, hi = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
            bad = (x < lo) | (x > hi)
            if action == "cap":
                df[c] = x.clip(lo, hi)
            elif action == "nan":
                df[c] = x.mask(bad)
            else:
                mask_any |= bad.fillna(False)
        if action == "remove":
            df = df[~mask_any].reset_index(drop=True)
        return df
    if op == "standardize_text":
        for c in cols:
            s = df[c].astype("string")
            if p.get("strip", True):
                s = s.str.strip().str.replace(r"\s+", " ", regex=True)
            case = p.get("case", "title")
            s = {"lower": s.str.lower(), "upper": s.str.upper(), "title": s.str.title(), "keep": s}[case]
            if p.get("merge_variants", True):
                key = s.map(lambda v: re.sub(r"[^\w]+", " ", str(v)).strip().lower() if pd.notna(v) else v)
                canon = s.groupby(key).agg(lambda x: x.value_counts().index[0])
                s = key.map(canon).astype("string").where(s.notna())
            df[c] = s
        return df
    if op == "replace":
        for c in cols:
            df[c] = df[c].replace(p.get("mapping", {}))
        return df
    raise ValueError(f"Unknown cleaning operation: {op}")


def apply_steps(df: pd.DataFrame, steps: list[dict]) -> tuple[pd.DataFrame, list[dict]]:
    log = []
    cur = df
    for i, st in enumerate(steps, 1):
        before = (len(cur), cur.shape[1], int(cur.isna().sum().sum()))
        try:
            cur = apply_step(cur, st)
            err = ""
        except Exception as e:  # keep going, report in the log
            err = f"{type(e).__name__}: {e}"
        log.append(dict(step=i, operation=OPS.get(st["op"], st["op"]), detail=describe(st), why=st.get("why", ""),
                        rows_before=before[0], rows_after=len(cur), cols_before=before[1], cols_after=cur.shape[1],
                        missing_before=before[2], missing_after=int(cur.isna().sum().sum()), error=err))
    return cur, log


def describe(step: dict) -> str:
    p = step.get("params", {})
    cols = p.get("cols", [])
    c = ", ".join(cols[:4]) + ("…" if len(cols) > 4 else "") if cols else "all columns"
    op = step["op"]
    if op == "impute":
        return f"{p.get('strategy')} -> {c}"
    if op == "convert":
        return f"{c} -> {p.get('to')}"
    if op == "outliers":
        return f"{p.get('method')} (k={p.get('k')}) {p.get('action')} -> {c}"
    if op == "drop_missing_cols":
        return f"threshold {p.get('threshold', 0.5):.0%}"
    if op == "standardize_text":
        return f"{p.get('case')} case, merge variants={p.get('merge_variants', True)} -> {c}"
    if op == "drop_duplicates":
        return "keep first occurrence"
    return c


def recommend(df: pd.DataFrame) -> list[dict]:
    """Rule-based cleaning recipe with a justification for each step."""
    k = PF.kinds(df)
    steps: list[dict] = []
    dshare = df.duplicated().mean()
    if 0 < dshare <= 0.2:  # above 20% repeated rows are usually legitimate (few categorical columns), so do not auto-drop
        steps.append(dict(op="drop_duplicates", params={}, why="Exact duplicate rows over-weight some observations and leak between train and test."))
    const = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    if const:
        steps.append(dict(op="drop_columns", params={"cols": const}, why="Constant columns carry no information."))
    steps.append(dict(op="drop_missing_cols", params={"threshold": 0.5},
                      why="Columns that are more than half empty cannot be imputed reliably."))
    num_txt = [c for c, v in k.items() if v == "numeric_text"]
    if num_txt:
        steps.append(dict(op="convert", params={"cols": num_txt, "to": "numeric"},
                          why="Numbers stored as text (thousand separators, currency) break statistics and models."))
    date_txt = [c for c, v in k.items() if v == "date_text"]
    if date_txt:
        steps.append(dict(op="convert", params={"cols": date_txt, "to": "datetime"}, why="Dates are needed as real dates for time features."))
    inc = [c for c in df.columns if k[c] in ("categorical", "text") and not pd.api.types.is_numeric_dtype(df[c])
           and not pd.api.types.is_bool_dtype(df[c]) and PF.category_variants(df[c])]
    if inc:
        steps.append(dict(op="standardize_text", params={"cols": inc, "case": "title", "strip": True, "merge_variants": True},
                          why="Case/spacing variants ('cairo ', 'CAIRO') would be counted as different categories."))
    # outliers (numeric, not ID-like): winsorise, only when moderate share
    work, _ = apply_steps(df, steps)
    k2 = PF.kinds(work)
    n = len(work)
    out_cols = []
    for c in work.columns:
        if k2[c] == "numeric":
            o = PF.outlier_counts(work[c])
            if 0 < o["iqr"] / n <= 0.10 and not (pd.api.types.is_integer_dtype(work[c]) and work[c].nunique() >= 0.95 * n):
                out_cols.append(c)
    if out_cols:
        steps.append(dict(op="outliers", params={"cols": out_cols, "method": "iqr", "k": 1.5, "action": "cap"},
                          why="Capping (winsorising) at 1.5xIQR keeps every row but limits the leverage of extreme values."))
    # missing values
    for c in work.columns:
        pass
    num_m = [c for c in work.columns if k2[c] == "numeric" and work[c].isna().any()]
    if num_m:
        steps.append(dict(op="impute", params={"cols": num_m, "strategy": "median"},
                          why="Median is robust to outliers and skew; mean would be pulled by extreme values."))
    cat_m = [c for c in work.columns if k2[c] not in ("numeric",) and work[c].isna().any()]
    if cat_m:
        steps.append(dict(op="impute", params={"cols": cat_m, "strategy": "mode"},
                          why="The most frequent category is the least distorting fill for labels."))
    return steps
