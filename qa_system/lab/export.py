"""Exports: cleaned data (CSV/Excel), analysis workbook, cleaning recipe JSON, and a PDF analysis report."""
from __future__ import annotations

import io
import json
from datetime import date

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle  # noqa: E402

from ..report import clean as _t  # noqa: E402  (text sanitiser for the built-in PDF fonts)
from . import eda as EDA  # noqa: E402
from . import profile as PF  # noqa: E402

BLUE = colors.HexColor("#2563eb")


def to_csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")


def to_excel(sheets: dict[str, pd.DataFrame]) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        for name, d in sheets.items():
            if d is None or len(d) == 0:
                continue
            d = d.copy()
            for c in d.columns:                       # Excel cannot store tz/NA-typed objects
                if str(d[c].dtype).startswith("string") or d[c].dtype == object:
                    d[c] = d[c].astype(str).where(d[c].notna(), "")
            d.to_excel(xw, sheet_name=name[:31], index=False)
    return buf.getvalue()


def recipe_json(steps: list[dict]) -> bytes:
    return json.dumps(steps, indent=2, ensure_ascii=False).encode("utf-8")


def _table(df: pd.DataFrame, widths=None, size=7.5, maxrows=18):
    d = df.head(maxrows)
    data = [[_t(c) for c in d.columns]] + [[_t(_fmt(v)) for v in r] for r in d.itertuples(index=False)]
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), BLUE), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                           ("FONTSIZE", (0, 0), (-1, -1), size), ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#cbd5e1")),
                           ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f1f5f9")]),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    return t


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.3f}" if abs(v) < 1000 else f"{v:,.0f}"
    return v


def _png(fig):
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    b.seek(0)
    return b


def build_report(title: str, raw: pd.DataFrame, clean_df: pd.DataFrame, qrep: pd.DataFrame, qscore_before: float, qscore_after: float,
                 clean_log: list[dict], ml_out: dict | None = None, verdict: str = "", importance: pd.DataFrame | None = None) -> bytes:
    ss = getSampleStyleSheet()
    H1 = ParagraphStyle("h1", parent=ss["Title"], textColor=BLUE, fontSize=20)
    H2 = ParagraphStyle("h2", parent=ss["Heading2"], textColor=BLUE, spaceBefore=10)
    P = ParagraphStyle("p", parent=ss["BodyText"], fontSize=9, leading=12.5)
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm, topMargin=1.5 * cm, bottomMargin=1.5 * cm, title=_t(title))
    S = [Paragraph(_t(title), H1), Paragraph(f"Automatic analysis report - generated {date.today():%d %B %Y}", P), Spacer(1, 8)]

    ov0, ov1 = PF.overview(raw), PF.overview(clean_df)
    S += [Paragraph("1. Dataset overview", H2),
          Paragraph(_t(f"The uploaded table has {ov0['rows']:,} rows and {ov0['columns']} columns ({ov0['numeric']} numeric, "
                       f"{ov0['categorical']} categorical, {ov0['datetime']} date). It contains {ov0['missing_cells']:,} missing cells "
                       f"({ov0['missing_pct']:.1f}%) and {ov0['duplicates']} duplicate rows. Data-quality score: {qscore_before:.0f}/100 "
                       f"before cleaning, {qscore_after:.0f}/100 after."), P)]
    if len(qrep):
        S += [Spacer(1, 4), _table(qrep[["severity", "issue", "column", "detail"]], [1.6 * cm, 3.6 * cm, 3 * cm, 9 * cm], maxrows=14)]

    S += [Paragraph("2. Data cleaning (decisions and justification)", H2)]
    if clean_log:
        lg = pd.DataFrame(clean_log)
        S += [_table(lg[["step", "operation", "detail", "rows_after", "missing_after"]], [1 * cm, 4.5 * cm, 7 * cm, 2 * cm, 2.6 * cm], maxrows=14)]
        for r in clean_log:
            if r.get("why"):
                S.append(Paragraph(_t(f"Step {r['step']} - {r['why']}"), P))
    else:
        S.append(Paragraph("No cleaning operations were applied.", P))

    S += [PageBreak(), Paragraph("3. Exploratory analysis", H2)]
    sp = PF.split_columns(clean_df)
    nums = sp["numeric"]
    if nums:
        S += [_table(EDA.describe_numeric(clean_df, nums[:10]).reset_index().rename(columns={"index": "column"})[
            ["column", "count", "mean", "median", "std", "min", "max", "skew"]], maxrows=12)]
    for t in EDA.auto_insights(clean_df, ml_out["target"] if ml_out else None):
        S.append(Paragraph(_t("- " + t.replace("**", "")), P))
    if len(nums) >= 2:
        fig, ax = plt.subplots(figsize=(5.6, 4.2))
        c = EDA.correlation(clean_df, nums[:12])
        im = ax.imshow(c, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(c))); ax.set_xticklabels(c.columns, rotation=60, ha="right", fontsize=7)
        ax.set_yticks(range(len(c))); ax.set_yticklabels(c.columns, fontsize=7)
        fig.colorbar(im, shrink=0.8); ax.set_title("Correlation heatmap")
        S += [Spacer(1, 6), Image(_png(fig), width=11 * cm, height=8.3 * cm)]

    if ml_out:
        res = ml_out["results"]
        S += [PageBreak(), Paragraph("4. Machine learning", H2),
              Paragraph(_t(f"Task: {ml_out['task']} on target '{ml_out['target']}'. Train/test split with a fixed seed; preprocessing is fitted on the "
                           f"training part only inside each pipeline, so the hold-out test scores are leakage-free. Scaler: {ml_out['pre_cfg'].get('scaler')}, "
                           f"categorical encoding: {ml_out['pre_cfg'].get('encoding')}, class balancing: {ml_out.get('balance')}."), P)]
        show = [c for c in ("Model", "Family", "Accuracy", "Precision", "Recall", "F1", "AUC", "MAE", "RMSE", "R2", "Train score") if c in res]
        S += [Spacer(1, 4), _table(res[show], maxrows=14, size=7)]
        S.append(Paragraph(_t(verdict.replace("**", "")), P))
        best = res.iloc[0]["Model"]
        fig, ax = plt.subplots(figsize=(6, 3))
        r2 = res.dropna(subset=[ml_out["key"]]).iloc[::-1]
        ax.barh(r2["Model"], r2[ml_out["key"]], color=["#2563eb" if f.startswith("Ensemble") else "#94a3b8" for f in r2["Family"]])
        ax.set_xlabel(ml_out["key"] + " (hold-out test)  -  blue = ensemble"); ax.tick_params(labelsize=7)
        S += [Spacer(1, 6), Image(_png(fig), width=13 * cm, height=6.5 * cm)]
        if importance is not None and len(importance):
            fig, ax = plt.subplots(figsize=(6, 3))
            d = importance.head(10).iloc[::-1]
            ax.barh(d["feature"], d["importance"], color="#2563eb"); ax.set_xlabel(f"Permutation importance ({best})"); ax.tick_params(labelsize=7)
            S += [Image(_png(fig), width=13 * cm, height=6.5 * cm)]
        S.append(Paragraph(_t("Limitations: results come from a single train/test split plus cross-validation on one dataset; "
                              "performance may differ on new data, and permutation importance shows association, not causation."), P))
    doc.build(S)
    return buf.getvalue()
