"""One-click PDF report for the Quality Assurance committee."""
from __future__ import annotations

import io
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

from . import analytics as A  # noqa: E402
from . import assistant as AS  # noqa: E402
from . import comments as CM  # noqa: E402
from . import earlywarning as EW  # noqa: E402
from . import impact as IM  # noqa: E402
from . import patterns as P  # noqa: E402

BLUE, GREY = colors.HexColor("#2563eb"), colors.HexColor("#64748b")
SUB = {"≥": ">=", "≤": "<=", "→": "->", "–": "-", "—": "-", "’": "'", "“": '"', "”": '"', "…": "...", "×": "x", "·": "-"}


def clean(x) -> str:
    s = str(x)
    for a, b in SUB.items():
        s = s.replace(a, b)
    return s.encode("latin-1", "replace").decode("latin-1").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _fig_png(fig) -> io.BytesIO:
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    b.seek(0)
    return b


def _table(df: pd.DataFrame, widths=None, fmt: dict | None = None, max_rows: int = 12):
    fmt = fmt or {}
    data = [[clean(c) for c in df.columns]]
    for _, r in df.head(max_rows).iterrows():
        data.append([clean(fmt[c](r[c]) if c in fmt else (f"{r[c]:.2f}" if isinstance(r[c], float) else r[c]))
                     for c in df.columns])
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), BLUE), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                           ("FONTSIZE", (0, 0), (-1, -1), 7.5), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                           ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f1f5f9")]),
                           ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#cbd5e1")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    return t


def build_report(ds, arc, role: str = "QA Officer (full access)", backtest_summary: dict | None = None) -> bytes:
    bl = ds.bylaws
    ss = getSampleStyleSheet()
    H1 = ParagraphStyle("H1", parent=ss["Heading1"], textColor=BLUE, fontSize=17, spaceAfter=6)
    H2 = ParagraphStyle("H2", parent=ss["Heading2"], textColor=BLUE, fontSize=12.5, spaceBefore=10, spaceAfter=4, keepWithNext=1)
    B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=9, leading=12.5)
    S = ParagraphStyle("S", parent=B, fontSize=7.5, textColor=GREY)
    story = []

    def p(t, st=B):
        story.append(Paragraph(clean(t) if "<b>" not in t else t.replace("&", "&amp;"), st))

    def bullets(items):
        for i in items:
            story.append(Paragraph("&bull; " + clean(i).replace("**", ""), B))

    # ---------------- gather
    k = A.overview_kpis(ds)
    cs = A.course_stats(ds)
    alerts = A.qa_alerts(ds)
    mat, miss = arc.compliance(6)
    completeness = float(pd.DataFrame(mat).stack().mean()) if not mat.empty else float("nan")
    sc = A.survey_course_stats(ds)
    ins = A.instructor_stats(ds)
    nofix = AS.answer(ds, arc, role, "courses with high failure rate and no improvement plan")
    imp = IM.evaluate(ds)
    cmt = CM.analyze(ds)
    ew = EW.run(ds, 2)
    risk = P.coenrollment_risk(ds, 30)
    pre = P.prerequisite_effects(ds)

    summ = A.student_summary(ds)
    n_prob = int(((summ['status'] == 'Active') & (summ['gpa'] < bl.probation_gpa)).sum())

    # ---------------- cover / summary
    p(f"Quality Assurance Committee Report", H1)
    p(f"{bl.college} - {bl.program}", B)
    p(f"Generated {date.today():%d %B %Y}. Data source: {ds.path.name}"
      + (" (synthetic demo data - no real student or document)." if ds.path.name == "synthetic" else "."), S)
    story.append(Spacer(1, 6))
    p("1. Executive summary", H2)
    kt = Table([["Students", f"{k['students']:,}", "Mean cumulative GPA", f"{k['mean_gpa']:.2f}"],
                ["Active students", f"{k['active']:,}", "Active students on probation",
                 str(n_prob)],
                ["Course pass rate", f"{k['pass_rate']:.1%}", "Courses with >=15% failure", str(k["risky_courses"])],
                ["Archived documents", f"{len(arc.all_docs()):,}", "Archive completeness (6 terms)", f"{completeness:.1%}"]],
               colWidths=[4 * cm, 3.2 * cm, 5.5 * cm, 3.2 * cm])
    kt.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 9), ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#cbd5e1")),
                            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#eff6ff")),
                            ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#eff6ff"))]))
    story.append(kt)

    # key findings (auto-generated)
    f = []
    if len(cs):
        f.append(f"Highest failure rate: {cs.iloc[0]['course_id']} {cs.iloc[0]['name']} ({cs.iloc[0]['fail_rate']:.0%}).")
    if nofix.table is not None and len(nofix.table):
        f.append(f"{len(nofix.table)} high-failure course-terms have no documented improvement plan.")
    if len(miss):
        f.append(f"{len(miss)} required archive documents are missing ({miss['course_id'].nunique()} courses affected).")
    if imp.get("ok"):
        r0 = imp["summary"].iloc[0]
        if r0["verdict"].startswith("Plans associated"):
            f.append(f"Courses with a documented improvement plan gained {r0['difference']:+.2f} rating points more next "
                     f"term than comparable courses without one (95% CI {r0['ci_low']:+.2f} to {r0['ci_high']:+.2f}).")
    if ew.get("ok"):
        m = ew["metrics"]
        f.append(f"Early-warning model (first {m['k']} terms) separates struggling students with AUC {m['auc']:.2f}; "
                 f"flagging the riskiest 20% catches {m['recall_top20']:.0%} of them.")
    p("Key findings", H2)
    bullets(f)

    # ---------------- alerts
    p("2. Quality alerts", H2)
    if alerts.empty:
        p("No alerts.")
    else:
        story.append(_table(alerts, [2 * cm, 3.4 * cm, 4.6 * cm, 7.4 * cm], max_rows=14))

    # ---------------- courses
    p("3. Course performance", H2)
    top = cs.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.6, 2.8))
    ax.barh(top["course_id"], top["fail_rate"] * 100, color="#dc2626")
    ax.set_xlabel("% of attempts failed")
    ax.set_title("Highest failure rates", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    story.append(Image(_fig_png(fig), width=13 * cm, height=5.5 * cm))
    t = cs.head(8)[["course_id", "name", "enrollments", "pass_rate", "fail_rate", "mean_gp"]].copy()
    story.append(_table(t, [2 * cm, 5.5 * cm, 2.3 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm],
                        {"pass_rate": lambda v: f"{v:.0%}", "fail_rate": lambda v: f"{v:.0%}", "enrollments": lambda v: f"{int(v)}"}))
    if nofix.table is not None and len(nofix.table):
        p("High-failure course-terms WITHOUT a documented improvement plan (last 4 terms)", H2)
        story.append(_table(nofix.table[["course_id", "course", "term", "students", "fail_rate"]],
                            [2 * cm, 6 * cm, 3 * cm, 2.2 * cm, 2.2 * cm], {"fail_rate": lambda v: f"{v:.0%}"}))

    story.append(PageBreak())
    # ---------------- surveys
    p("4. Student surveys and comments", H2)
    if not sc.empty:
        low = sc.sort_values("q_overall").head(6)[["course_id", "name", "responses", "q_overall", "q_teaching", "q_materials"]]
        story.append(_table(low, [2 * cm, 5 * cm, 2.2 * cm, 2.4 * cm, 2.4 * cm, 2.4 * cm]))
    if not ins.empty:
        p("Lowest-rated instructors (anonymised IDs)", B)
        story.append(_table(ins.head(5)[["instructor_id", "responses", "overall", "mean_gp", "fail_rate", "courses"]],
                            [2.4 * cm, 2 * cm, 1.8 * cm, 2 * cm, 2 * cm, 6.5 * cm], {"fail_rate": lambda v: f"{v:.0%}"}))
    if cmt.get("ok"):
        v = cmt["validation"]
        p(f"{len(cmt['comments']):,} comments analysed (sentiment tracks star ratings: Spearman {v['spearman']:.2f}).", B)
        story.append(_table(cmt["themes"], [3.5 * cm, 3 * cm, 3.5 * cm, 3.5 * cm],
                            {"negative_share": lambda x: f"{x:.0%}", "comments": lambda x: f"{int(x)}"}))

    # ---------------- archive
    p("5. Quality archive completeness", H2)
    if not miss.empty:
        by = miss.groupby("missing").size().rename("missing documents").reset_index()
        story.append(_table(by, [6 * cm, 4 * cm]))
        p("Courses with most gaps", B)
        g = miss.groupby(["course_id", "course"]).size().rename("gaps").reset_index().sort_values("gaps", ascending=False)
        story.append(_table(g.head(8), [2.5 * cm, 6 * cm, 2 * cm]))
    else:
        p("No required documents are missing in the audited period.")

    # ---------------- actions
    p("6. Do quality actions work?", H2)
    if imp.get("ok"):
        s = imp["summary"][["outcome", "trigger", "n_with_plan", "n_without_plan", "change_with_plan",
                            "change_without_plan", "difference", "verdict"]]
        story.append(_table(s, [3.3 * cm, 2.3 * cm, 1.5 * cm, 1.6 * cm, 1.8 * cm, 1.9 * cm, 1.7 * cm, 3.6 * cm]))
        p("Next-term change for courses that triggered a concern, with versus without a documented improvement plan. Both "
          "groups start from a low baseline (controls for regression to the mean). Observational evidence, not proof.", S)

    # ---------------- patterns
    p("7. Patterns found in the data", H2)
    sig = risk[(risk["p_value"] < 0.05) & (risk["lift"] >= 1.5)].head(4) if not risk.empty else risk
    if len(sig):
        p("Course pairs that fail more often when registered in the same term:", B)
        bullets([f"{r.course_at_risk} fails {r.confidence:.0%} of the time with {r.taken_with} "
                 f"(vs {r.baseline_fail:.0%} overall; {int(r.co_enrolments)} co-enrolments)." for r in sig.itertuples()])
    if len(pre):
        p("Prerequisites whose grade carries over most strongly:", B)
        bullets([f"{r.prerequisite} -> {r.course}: mean {r.gp_if_prereq_high:.1f} grade points after a B or better versus "
                 f"{r.gp_if_prereq_low:.1f} after below C." for r in pre.head(3).itertuples()])
    if ew.get("ok"):
        sc2 = ew["scores"]
        hi = sc2[(sc2["status"] == "Active") & (sc2["risk_band"] == "High")]
        p(f"Early warning: {len(hi)} active students are currently in the High-risk band "
          f"(AUC {ew['metrics']['auc']:.2f}, precision in the top 20% {ew['metrics']['precision_top20']:.0%}).", B)
    if backtest_summary:
        m = backtest_summary
        p(f"Academic advisor backtest ({m['students']} student-terms): grade error {m['mae']:.2f} vs {m['baseline_mae']:.2f} for the "
          f"course average; courses it keeps earned {m['paired_diff']:+.2f} grade points more than courses it swaps out; "
          f"bylaw violations in its advice: {m['violations']}.", B)

    # ---------------- recommendations
    p("8. Recommended actions", H2)
    rec = []
    if nofix.table is not None and len(nofix.table):
        ids = ", ".join(sorted(set(nofix.table["course_id"]))[:6])
        rec.append(f"Request improvement plans for the high-failure courses without one: {ids}.")
    if len(miss):
        rec.append("Collect the missing exam papers, model answers and course reports before the next exam period "
                   "(full list in the Compliance tab).")
    if not ins.empty and (ins["overall"].head(3) < 3.2).any():
        rec.append("Offer peer observation and teaching support to the instructors with ratings below 3.2.")
    if len(sig):
        rec.append("Advise registration not to place the risky course pairs in the same term.")
    if ew.get("ok"):
        rec.append("Contact the High-risk students in their first two terms; the model's main drivers are listed per student.")
    rec = rec or ["No urgent actions identified."]
    bullets(rec)

    p("Method note", H2)
    p("All figures are computed from the loaded dataset. Grade predictions, early-warning scores and the sentiment lexicon "
      "are decision-support tools; each reported effect is observational and should be reviewed by the committee.", S)

    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm, topMargin=1.5 * cm, bottomMargin=1.5 * cm,
                      title="QA Committee Report").build(story)
    return buf.getvalue()
