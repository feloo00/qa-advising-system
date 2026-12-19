"""Exploratory analysis helpers: descriptive stats, correlations, group-by, statistical tests, insights."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import profile as PF


def describe_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    if not cols:
        return pd.DataFrame()
    x = df[cols].apply(pd.to_numeric, errors="coerce")
    d = x.describe().T
    d["median"] = x.median()
    d["mode"] = [x[c].mode().iloc[0] if x[c].notna().any() else np.nan for c in cols]
    d["skew"] = x.skew()
    d["kurtosis"] = x.kurt()
    d["missing"] = x.isna().sum()
    return d[["count", "missing", "mean", "median", "mode", "std", "min", "25%", "75%", "max", "skew", "kurtosis"]].round(3)


def describe_categorical(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []
    for c in cols:
        vc = df[c].value_counts(dropna=True)
        rows.append(dict(column=c, unique=int(df[c].nunique()), mode=str(vc.index[0]) if len(vc) else "",
                         mode_freq=int(vc.iloc[0]) if len(vc) else 0,
                         mode_share=round(float(vc.iloc[0] / vc.sum()), 3) if len(vc) else 0,
                         missing=int(df[c].isna().sum())))
    return pd.DataFrame(rows)


def frequency(df: pd.DataFrame, col: str, top: int = 20) -> pd.DataFrame:
    vc = df[col].value_counts(dropna=False).head(top)
    out = vc.rename_axis(col).reset_index(name="count")
    out["share"] = (out["count"] / len(df)).round(4)
    return out


def correlation(df: pd.DataFrame, cols: list[str], method: str = "pearson") -> pd.DataFrame:
    return df[cols].apply(pd.to_numeric, errors="coerce").corr(method=method)


def top_correlations(corr: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    rows = []
    cs = list(corr.columns)
    for i, a in enumerate(cs):
        for b in cs[i + 1:]:
            v = corr.loc[a, b]
            if pd.notna(v):
                rows.append((a, b, round(float(v), 3)))
    out = pd.DataFrame(rows, columns=["feature A", "feature B", "r"])
    return out.reindex(out["r"].abs().sort_values(ascending=False).index).head(n).reset_index(drop=True)


def groupby_agg(df: pd.DataFrame, by: str, value: str, aggs: list[str]) -> pd.DataFrame:
    x = df.assign(**{value: pd.to_numeric(df[value], errors="coerce")})
    return x.groupby(by, observed=True)[value].agg(aggs).round(3).reset_index()


def association(df: pd.DataFrame, a: str, b: str) -> dict:
    """Pick the right statistical test for a pair of columns and return effect size + p-value."""
    ka, kb = PF.infer_kind(df[a]), PF.infer_kind(df[b])
    num = lambda k: k in ("numeric", "numeric_text")
    d = df[[a, b]].dropna()
    if len(d) < 8:
        return dict(test="n/a", note="Too few complete rows")
    if num(ka) and num(kb):
        x, y = pd.to_numeric(d[a], errors="coerce"), pd.to_numeric(d[b], errors="coerce")
        r, p = stats.pearsonr(x, y)
        rho, p2 = stats.spearmanr(x, y)
        return dict(test="Pearson / Spearman correlation", stat=round(r, 3), p=p, extra=f"Spearman rho={rho:.3f} (p={p2:.3g})",
                    note=_strength(abs(r)) + (" positive" if r > 0 else " negative") + " linear relationship")
    if num(ka) != num(kb):
        num_c, cat_c = (a, b) if num(ka) else (b, a)
        groups = [pd.to_numeric(g[num_c], errors="coerce").dropna().values for _, g in d.groupby(cat_c) if len(g) >= 3]
        if len(groups) < 2:
            return dict(test="n/a", note="Need at least 2 groups with 3+ rows")
        if len(groups) == 2:
            t, p = stats.ttest_ind(*groups, equal_var=False)
            pooled = np.sqrt((groups[0].var(ddof=1) + groups[1].var(ddof=1)) / 2)
            dd = (groups[0].mean() - groups[1].mean()) / pooled if pooled else 0
            return dict(test="Welch t-test", stat=round(t, 3), p=p, extra=f"Cohen d={dd:.2f}", note=_strength(abs(dd) / 2) + " group difference")
        f, p = stats.f_oneway(*groups)
        allv = np.concatenate(groups)
        eta = (sum(len(g) * (g.mean() - allv.mean()) ** 2 for g in groups) / ((allv - allv.mean()) ** 2).sum())
        h, p_kw = stats.kruskal(*groups)
        return dict(test="One-way ANOVA", stat=round(f, 3), p=p, extra=f"eta²={eta:.3f}; Kruskal-Wallis p={p_kw:.3g}",
                    note=_strength(np.sqrt(eta)) + " difference between groups")
    ct = pd.crosstab(d[a], d[b])
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return dict(test="n/a", note="Need 2+ categories in each column")
    chi, p, _, _ = stats.chi2_contingency(ct)
    v = np.sqrt(chi / (ct.values.sum() * (min(ct.shape) - 1)))
    return dict(test="Chi-square test of independence", stat=round(chi, 3), p=p, extra=f"Cramér's V={v:.3f}", note=_strength(v) + " association")


def _strength(v: float) -> str:
    return "Very weak" if v < 0.1 else "Weak" if v < 0.3 else "Moderate" if v < 0.5 else "Strong"


def normality(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []
    for c in cols:
        x = pd.to_numeric(df[c], errors="coerce").dropna()
        if len(x) < 8:
            continue
        s = x.sample(min(len(x), 5000), random_state=0)
        w, p = stats.shapiro(s)
        rows.append(dict(column=c, shapiro_W=round(w, 4), p_value=p, looks_normal="Yes" if p > 0.05 else "No", skew=round(float(x.skew()), 2)))
    return pd.DataFrame(rows)


def auto_insights(df: pd.DataFrame, target: str | None = None, limit: int = 8) -> list[str]:
    """Plain-language findings driven by the data (strongest correlations, skew, imbalance, outliers, target links)."""
    sp = PF.split_columns(df)
    nums = sp["numeric"]
    out: list[str] = []
    if len(nums) >= 2:
        for _, r in top_correlations(correlation(df, nums), 3).iterrows():
            if abs(r["r"]) >= 0.3:
                out.append(f"**{r['feature A']}** and **{r['feature B']}** are {'positively' if r['r'] > 0 else 'negatively'} correlated (r = {r['r']}).")
    for c in nums:
        x = pd.to_numeric(df[c], errors="coerce").dropna()
        if len(x) > 8 and abs(x.skew()) > 1.5:
            out.append(f"**{c}** is strongly skewed (skew {x.skew():.1f}); the median ({x.median():.3g}) is a better centre than the mean ({x.mean():.3g}).")
        o = PF.outlier_counts(df[c])
        if o["iqr"] and o["iqr"] / len(df) > 0.03:
            out.append(f"**{c}** has {o['iqr']} outliers ({o['iqr'] / len(df):.1%}) beyond the IQR fences.")
    for c in sp["categorical"]:
        vc = df[c].value_counts(normalize=True)
        if len(vc) > 1 and vc.iloc[0] > 0.8:
            out.append(f"**{c}** is dominated by '{vc.index[0]}' ({vc.iloc[0]:.0%} of rows).")
    if target and target in df.columns:
        scores = []
        for c in df.columns:
            if c == target or PF.infer_kind(df[c]) == "text" or (pd.api.types.is_integer_dtype(df[c]) and df[c].nunique() >= 0.95 * len(df)):
                continue
            try:
                a = association(df, c, target)
                if "p" in a and a["p"] < 0.05 and "stat" in a:
                    scores.append((c, a["p"], a["test"]))
            except Exception:
                pass
        scores.sort(key=lambda t: t[1])
        if scores:
            out.append(f"Features most clearly linked to **{target}**: " + ", ".join(f"**{c}**" for c, _, _ in scores[:4]) + ".")
    return out[:limit]
