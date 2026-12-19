"""Dataset-independent loading, profiling and automatic data-quality report (no hard-coded column names)."""
from __future__ import annotations

import csv
import io
import re

import numpy as np
import pandas as pd

DATE_RE = re.compile(r"^\s*(\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})([ T]\d{1,2}:\d{2}(:\d{2})?)?\s*$")


class LabError(Exception):
    """User-facing problem with the data (shown as a friendly message)."""


# --------------------------------------------------------------------------- loading
def load_table(data: bytes, name: str, sheet: str | None = None) -> tuple[pd.DataFrame, dict]:
    if not data:
        raise LabError("The file is empty.")
    ext = name.lower().rsplit(".", 1)[-1] if "." in name else ""
    info: dict = {"file": name}
    try:
        if ext in ("xlsx", "xlsm", "xls"):
            xl = pd.ExcelFile(io.BytesIO(data))
            sheet = sheet if sheet in xl.sheet_names else xl.sheet_names[0]
            df = xl.parse(sheet)
            info.update(kind="Excel", sheets=xl.sheet_names, sheet=sheet)
        elif ext in ("csv", "txt", "tsv", ""):
            text, enc = None, None
            for enc in ("utf-8-sig", "utf-8", "cp1256", "latin-1"):
                try:
                    text = data.decode(enc)
                    break
                except UnicodeDecodeError:
                    continue
            try:
                sep = csv.Sniffer().sniff(text[:5000], delimiters=",;\t|").delimiter
            except csv.Error:
                sep = ","
            df = pd.read_csv(io.StringIO(text), sep=sep)
            info.update(kind="CSV", encoding=enc, separator=repr(sep))
        else:
            raise LabError(f"Unsupported file type '.{ext}'. Upload a CSV or Excel file.")
    except LabError:
        raise
    except Exception as e:  # pragma: no cover - reported to the user
        raise LabError(f"Could not read the file: {e}") from e
    df.columns = _unique_cols([str(c).strip() for c in df.columns])
    df = df.dropna(axis=1, how="all").dropna(axis=0, how="all").reset_index(drop=True)
    if df.shape[1] < 2 or df.shape[0] < 5:
        raise LabError("The table needs at least 2 columns and 5 rows.")
    return df, info


def _unique_cols(cols: list[str]) -> list[str]:
    seen, out = {}, []
    for c in cols:
        c = c or "unnamed"
        if c in seen:
            seen[c] += 1
            c = f"{c}_{seen[c]}"
        else:
            seen[c] = 0
        out.append(c)
    return out


# --------------------------------------------------------------------------- kinds
NUM_RE = re.compile(r"^\s*[^\d\-+.,]{0,5}\s*([-+]?\d[\d,\s]*(?:\.\d+)?)\s*[^\d\-+.,]{0,6}\s*$")


def to_number(s: pd.Series) -> pd.Series:
    """Parse numbers stored as text: '1,234.5', '$12', '45%', '12000 EGP', '(unit) 3.5'. Unparseable -> NaN."""
    def one(v):
        if pd.isna(v):
            return np.nan
        m = NUM_RE.match(str(v))
        if not m:
            return np.nan
        try:
            return float(m.group(1).replace(",", "").replace(" ", ""))
        except ValueError:
            return np.nan
    return pd.to_numeric(s, errors="coerce") if pd.api.types.is_numeric_dtype(s) else s.map(one).astype(float)


def _numeric_text_ratio(s: pd.Series) -> float:
    x = s.dropna()
    if x.empty:
        return 0.0
    return float(to_number(x.head(500)).notna().mean())


def _date_ratio(s: pd.Series) -> float:
    x = s.dropna().astype(str).head(200)
    return float(x.map(lambda v: bool(DATE_RE.match(v))).mean()) if len(x) else 0.0


def infer_kind(s: pd.Series) -> str:
    """numeric | categorical | datetime | text  (plus numeric_text / date_text for columns stored as strings)."""
    if pd.api.types.is_bool_dtype(s):
        return "categorical"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    if pd.api.types.is_numeric_dtype(s):
        n = s.nunique(dropna=True)
        if n <= 2 or (pd.api.types.is_integer_dtype(s) and n <= 6 and len(s) > 50):
            return "categorical"
        return "numeric"
    if _date_ratio(s) >= 0.8:
        return "date_text"
    if _numeric_text_ratio(s) >= 0.9:
        return "numeric_text"
    x = s.dropna().astype(str)
    if len(x) and x.str.len().mean() > 40 and x.nunique() / len(x) > 0.5:
        return "text"
    return "categorical"


def kinds(df: pd.DataFrame) -> dict[str, str]:
    return {c: infer_kind(df[c]) for c in df.columns}


def split_columns(df: pd.DataFrame) -> dict[str, list[str]]:
    k = kinds(df)
    return {t: [c for c, v in k.items() if v == t] for t in ("numeric", "categorical", "datetime", "text", "numeric_text", "date_text")}


def column_info(df: pd.DataFrame) -> pd.DataFrame:
    k = kinds(df)
    rows = []
    for c in df.columns:
        s = df[c]
        ex = s.dropna().iloc[0] if s.notna().any() else ""
        rows.append({"column": c, "dtype": str(s.dtype), "kind": k[c], "missing": int(s.isna().sum()),
                     "missing %": round(100 * s.isna().mean(), 1), "unique": int(s.nunique(dropna=True)),
                     "example": str(ex)[:40]})
    return pd.DataFrame(rows)


def overview(df: pd.DataFrame) -> dict:
    sp = split_columns(df)
    return dict(rows=len(df), columns=df.shape[1], numeric=len(sp["numeric"]),
                categorical=len(sp["categorical"]) + len(sp["text"]),
                datetime=len(sp["datetime"]) + len(sp["date_text"]),
                missing_cells=int(df.isna().sum().sum()), missing_pct=float(100 * df.isna().sum().sum() / df.size),
                duplicates=int(df.duplicated().sum()), memory_kb=float(df.memory_usage(deep=True).sum() / 1024))


# ------------------------------------------------------------------- quality report
def _norm_key(v) -> str:
    return re.sub(r"[^\w]+", " ", str(v).strip().lower()).strip()


def outlier_counts(s: pd.Series, k: float = 1.5, z: float = 3.0) -> dict:
    x = pd.to_numeric(s, errors="coerce").dropna()
    if len(x) < 8 or x.std() == 0:
        return dict(iqr=0, z=0, lo=np.nan, hi=np.nan)
    q1, q3 = x.quantile([0.25, 0.75])
    lo, hi = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
    return dict(iqr=int(((x < lo) | (x > hi)).sum()), z=int((((x - x.mean()) / x.std()).abs() > z).sum()), lo=lo, hi=hi)


def category_variants(s: pd.Series) -> list[list[str]]:
    """Groups of raw values that differ only by case/spacing/punctuation."""
    groups: dict[str, set] = {}
    for v in s.dropna().astype(str).unique():
        groups.setdefault(_norm_key(v), set()).add(v)
    return [sorted(g) for g in groups.values() if len(g) > 1]


def quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """Automatic data-quality report: one row per issue with severity and a suggested fix."""
    issues = []

    def add(sev, typ, col, detail, fix):
        issues.append(dict(severity=sev, issue=typ, column=col, detail=detail, suggested_fix=fix))
    n = len(df)
    dup = int(df.duplicated().sum())
    if dup:
        add("High" if dup / n > 0.02 else "Medium", "Duplicate rows", "(all)", f"{dup} duplicated rows ({dup / n:.1%})", "Drop duplicates" if dup / n <= 0.2 else "Review first: many repeats are normal when the table has few distinct columns")
    k = kinds(df)
    for c in df.columns:
        s = df[c]
        miss = s.isna().mean()
        if miss > 0:
            sev = "High" if miss > 0.4 else "Medium" if miss > 0.05 else "Low"
            fix = "Drop the column" if miss > 0.5 else ("Impute with the median" if k[c] == "numeric" else "Impute with the mode")
            add(sev, "Missing values", c, f"{int(s.isna().sum())} missing ({miss:.1%})", fix)
        if s.nunique(dropna=True) <= 1:
            add("Medium", "Constant column", c, "Only one distinct value", "Drop the column")
        if k[c] == "numeric_text":
            add("High", "Numbers stored as text", c, "Values look numeric but the column is text", "Convert to numeric")
        if k[c] == "date_text":
            add("Medium", "Dates stored as text", c, "Values look like dates", "Convert to datetime")
        if k[c] == "numeric":
            o = outlier_counts(s)
            if o["iqr"] > 0:
                sev = "Medium" if o["iqr"] / n > 0.03 else "Low"
                add(sev, "Outliers", c, f"{o['iqr']} by IQR rule, {o['z']} by |z|>3 (fence {o['lo']:.3g} to {o['hi']:.3g})",
                    "Cap (winsorize) or review")
            sk = float(pd.to_numeric(s, errors="coerce").skew()) if s.notna().sum() > 3 else 0
            if abs(sk) > 1.5:
                add("Low", "Skewed distribution", c, f"skewness {sk:.2f}", "Log transform before modelling")
        if k[c] in ("categorical", "text") and not pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            v = category_variants(s)
            if v:
                add("Medium", "Inconsistent categories", c, f"{len(v)} group(s), e.g. {v[0][:3]}", "Standardise text and merge variants")
            if s.nunique() > 0.9 * n and n > 30 and k[c] != "text":
                add("Medium", "ID-like / very high cardinality", c, f"{s.nunique()} unique values in {n} rows", "Exclude from modelling")
        if k[c] == "numeric" and pd.api.types.is_integer_dtype(s) and n > 30 and s.nunique() >= 0.95 * n:
            add("Medium", "ID-like column", c, f"{s.nunique()} distinct integers in {n} rows", "Exclude from modelling")
    cols = ["severity", "issue", "column", "detail", "suggested_fix"]
    out = pd.DataFrame(issues, columns=cols)
    order = {"High": 0, "Medium": 1, "Low": 2}
    return out.sort_values("severity", key=lambda x: x.map(order), kind="stable").reset_index(drop=True)


def quality_score(df: pd.DataFrame, report: pd.DataFrame) -> float:
    """0-100 score: starts at 100 and subtracts weighted issue penalties."""
    pen = {"High": 8, "Medium": 4, "Low": 1.5}
    return float(max(0, 100 - sum(pen[s] for s in report["severity"])))
