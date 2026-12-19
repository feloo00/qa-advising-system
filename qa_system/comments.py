"""Free-text survey comments: lexicon sentiment (with negation), themes and unsupervised topics.

Offline and transparent.  The lexicon is English plus a few common Arabic words; extend LEXICON for other wording.
The analysis is validated against the star ratings in the same survey rows (a good sentiment score must rise with them).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

from .data_loader import Dataset

POS = """great excellent helpful clear good useful supportive engaging interesting fair learned enjoyed amazing organized
well-organized fantastic best love loved perfect easy practical informative friendly patient respectful
ممتاز رائع جيد مفيد واضح ممتازة جميل""".split()
NEG = """unclear unfair boring outdated poor missing confusing hard difficult overwhelming heavy fast incomplete inconsistent
bad worst terrible useless disorganized late rude slow weak lacking harsh stressful confusing hopeless
سيء ضعيف صعب مش_واضح غير_واضح ممل متأخر""".split()
NEGATORS = {"not", "no", "never", "without", "hardly", "لا", "مش", "ليس", "غير"}
LEXICON_POS, LEXICON_NEG = set(POS), set(NEG)

THEMES = {
    "Teaching": r"instructor|lecture|lectures|explain|explanation|explanations|teaching|professor|doctor|taught|teacher|مدرس|دكتور|شرح",
    "Materials": r"slides|textbook|materials|notes|lab|labs|book|resources|examples|مادة|سلايد|مذكرة",
    "Assessment": r"exam|exams|grading|marking|assessment|questions|quiz|marks|grade|امتحان|درجات",
    "Workload": r"homework|workload|assignments|pace|projects|time|heavy|fast|overwhelming|واجب|مشاريع",
}


def _tokens(text: str) -> list[str]:
    return re.findall(r"[\w'\-]+", text.lower())


def sentiment(text: str) -> float:
    toks = _tokens(text)
    score, n = 0.0, 0
    for i, t in enumerate(toks):
        s = 1 if t in LEXICON_POS else -1 if t in LEXICON_NEG else 0
        if not s:
            continue
        if any(x in NEGATORS or x.endswith("n't") for x in toks[max(0, i - 3):i]):
            s = -s
        score += s
        n += 1
    return score / (n + 1) if n else 0.0


def analyze(ds: Dataset) -> dict:
    sv = ds.surveys
    if sv.empty or "comment" not in sv.columns:
        return dict(ok=False, message="This dataset has no survey comments (column 'comment').")
    d = sv[sv["comment"].astype(str).str.strip() != ""].copy()
    if len(d) < 30:
        return dict(ok=False, message="Too few comments to analyse.")
    d["sentiment"] = d["comment"].map(sentiment)
    d["label"] = pd.cut(d["sentiment"], [-2, -0.15, 0.15, 2], labels=["Negative", "Neutral", "Positive"])
    for th, pat in THEMES.items():
        d[th] = d["comment"].str.contains(pat, case=False, regex=True)
    # validation against star ratings
    rho = stats.spearmanr(d["sentiment"], d["q_overall"])[0] if "q_overall" in d else np.nan
    by_star = d.groupby("q_overall")["sentiment"].mean().reset_index() if "q_overall" in d else pd.DataFrame()
    # themes: negativity per theme
    tr = []
    for th in THEMES:
        sub = d[d[th]]
        tr.append(dict(theme=th, comments=len(sub), negative_share=float((sub["label"] == "Negative").mean()) if len(sub) else np.nan,
                       mean_sentiment=float(sub["sentiment"].mean()) if len(sub) else np.nan))
    themes = pd.DataFrame(tr)
    # course issues
    rows = []
    for cid, g in d.groupby("course_id"):
        if len(g) < 10:
            continue
        neg = g[g["label"] == "Negative"]
        worst = max(THEMES, key=lambda t: neg[t].sum()) if len(neg) else "–"
        rows.append(dict(course_id=cid, course=ds.bylaws.name(cid), comments=len(g), negative_share=len(neg) / len(g),
                         mean_sentiment=g["sentiment"].mean(), main_complaint=worst if len(neg) else "–",
                         example=neg["comment"].iloc[0] if len(neg) else ""))
    courses = pd.DataFrame(rows).sort_values("negative_share", ascending=False) if rows else pd.DataFrame()
    # unsupervised topics
    vec = TfidfVectorizer(stop_words="english", min_df=5, ngram_range=(1, 2))
    X = vec.fit_transform(d["comment"])
    k = 5
    nmf = NMF(n_components=k, random_state=0, init="nndsvda", max_iter=400).fit(X)
    names = np.array(vec.get_feature_names_out())
    topics = pd.DataFrame([{"topic": f"Topic {i + 1}", "top_words": ", ".join(names[np.argsort(-c)[:6]]),
                            "comments": int((nmf.transform(X).argmax(1) == i).sum())} for i, c in enumerate(nmf.components_)])
    return dict(ok=True, comments=d, validation=dict(spearman=float(rho), by_star=by_star), themes=themes,
                courses=courses, topics=topics)
