"""Preprocessing + feature engineering as scikit-learn pipelines (fit on train only -> no leakage)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, f_classif, f_regression, mutual_info_classif, mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler

from . import profile as PF

SCALERS = {"StandardScaler": StandardScaler, "MinMaxScaler": MinMaxScaler, "RobustScaler": RobustScaler, "None": None}


def problem_type(y: pd.Series) -> str:
    if pd.api.types.is_numeric_dtype(y) and y.nunique() > max(10, 0.05 * len(y)):
        return "regression"
    return "classification"


def usable_features(df: pd.DataFrame, target: str) -> tuple[list[str], list[str], list[str]]:
    """(numeric, categorical, excluded-with-reason as 'col: reason')."""
    n = len(df)
    num, cat, skip = [], [], []
    for c in df.columns:
        if c == target:
            continue
        s = df[c]
        k = PF.infer_kind(s)
        if s.nunique(dropna=True) <= 1:
            skip.append(f"{c}: constant")
        elif k == "numeric" and pd.api.types.is_integer_dtype(s) and n > 30 and s.nunique() >= 0.95 * n:
            skip.append(f"{c}: looks like an ID")
        elif k in ("numeric", "numeric_text"):
            num.append(c)
        elif k in ("datetime", "date_text"):
            skip.append(f"{c}: date (use feature engineering to extract parts)")
        elif k == "text" or s.nunique() > max(50, 0.5 * n):
            skip.append(f"{c}: free text / too many categories")
        else:
            cat.append(c)
    return num, cat, skip


class Engineer(BaseEstimator, TransformerMixin):
    """Optional automated feature engineering on numeric columns: log1p for skewed, pairwise products of top-variance, squares."""

    def __init__(self, num_cols=None, log_skewed=True, interactions=False, squares=False, max_new=12):
        self.num_cols, self.log_skewed, self.interactions, self.squares, self.max_new = num_cols, log_skewed, interactions, squares, max_new

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        cols = [c for c in (self.num_cols or []) if c in X.columns]
        xn = X[cols].apply(pd.to_numeric, errors="coerce")
        self.log_cols_ = [c for c in cols if self.log_skewed and xn[c].min() >= 0 and abs(xn[c].skew()) > 1.0]
        top = list(xn.std().sort_values(ascending=False).index[:4]) if len(cols) else []
        self.pairs_ = [(a, b) for i, a in enumerate(top) for b in top[i + 1:]] if self.interactions else []
        self.sq_cols_ = top[:3] if self.squares else []
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        new = {}
        for c in self.log_cols_:
            new[f"log1p_{c}"] = np.log1p(pd.to_numeric(X[c], errors="coerce").clip(lower=0))
        for a, b in self.pairs_:
            new[f"{a}_x_{b}"] = pd.to_numeric(X[a], errors="coerce") * pd.to_numeric(X[b], errors="coerce")
        for c in self.sq_cols_:
            new[f"{c}_sq"] = pd.to_numeric(X[c], errors="coerce") ** 2
        for k, v in list(new.items())[: self.max_new]:
            X[k] = v
        return X

    def new_names(self):
        return [f"log1p_{c}" for c in self.log_cols_] + [f"{a}_x_{b}" for a, b in self.pairs_] + [f"{c}_sq" for c in self.sq_cols_]


def build_preprocessor(num: list[str], cat: list[str], scaler="StandardScaler", encoding="onehot", impute_num="median",
                       engineer: dict | None = None):
    """Returns (Pipeline: engineer -> ColumnTransformer). Columns created by Engineer are added to the numeric list."""
    eng = Engineer(num_cols=num, **(engineer or dict(log_skewed=False)))
    num_steps = [("imp", SimpleImputer(strategy=impute_num))]
    if SCALERS.get(scaler):
        num_steps.append(("scale", SCALERS[scaler]()))
    cat_enc = (OneHotEncoder(handle_unknown="ignore", min_frequency=0.01, sparse_output=False) if encoding == "onehot"
               else OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))
    return eng, num_steps, cat_enc


class FullPrep(BaseEstimator, TransformerMixin):
    """Engineering -> impute/scale numerics, impute/encode categoricals, optional feature selection (all fit on train only)."""

    def __init__(self, num=None, cat=None, scaler="StandardScaler", encoding="onehot", impute_num="median",
                 engineer=None, select_k=0, task="classification"):
        self.num, self.cat, self.scaler, self.encoding, self.impute_num = num, cat, scaler, encoding, impute_num
        self.engineer, self.select_k, self.task = engineer, select_k, task

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.eng_ = Engineer(num_cols=self.num, **(self.engineer or dict(log_skewed=False))).fit(X)
        Xe = self.eng_.transform(X)
        nums = list(self.num or []) + self.eng_.new_names()
        nums = [c for c in nums if c in Xe.columns]
        cats = [c for c in (self.cat or []) if c in Xe.columns]
        num_steps = [("imp", SimpleImputer(strategy=self.impute_num))]
        if SCALERS.get(self.scaler):
            num_steps.append(("scale", SCALERS[self.scaler]()))
        cat_enc = (OneHotEncoder(handle_unknown="ignore", min_frequency=0.01, sparse_output=False) if self.encoding == "onehot"
                   else OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))
        parts = []
        if nums:
            parts.append(("num", Pipeline(num_steps), nums))
        if cats:
            parts.append(("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("enc", cat_enc)]), cats))
        self.ct_ = ColumnTransformer(parts, remainder="drop", verbose_feature_names_out=False)
        Z = self.ct_.fit_transform(Xe.assign(**{c: pd.to_numeric(Xe[c], errors="coerce") for c in nums}), y)
        self.names_ = list(self.ct_.get_feature_names_out())
        self.sel_ = None
        if self.select_k and 0 < self.select_k < Z.shape[1] and y is not None:
            sc = (f_classif if self.task == "classification" else f_regression)
            self.sel_ = SelectKBest(sc, k=int(self.select_k)).fit(np.nan_to_num(Z), y)
            self.names_ = [n for n, m in zip(self.names_, self.sel_.get_support()) if m]
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        Xe = self.eng_.transform(X)
        for c in self.ct_.transformers_[0][2] if self.ct_.transformers_ and self.ct_.transformers_[0][0] == "num" else []:
            Xe[c] = pd.to_numeric(Xe[c], errors="coerce")
        Z = self.ct_.transform(Xe)
        return self.sel_.transform(np.nan_to_num(Z)) if self.sel_ is not None else Z

    def get_feature_names_out(self, input_features=None):
        return np.array(self.names_)


def feature_scores(Z: np.ndarray, y, names: list[str], task: str) -> pd.DataFrame:
    Z = np.nan_to_num(Z)
    mi = (mutual_info_classif if task == "classification" else mutual_info_regression)(Z, y, random_state=0)
    return pd.DataFrame({"feature": names, "mutual_info": mi.round(4)}).sort_values("mutual_info", ascending=False).reset_index(drop=True)


def class_balance(y: pd.Series) -> pd.DataFrame:
    vc = y.value_counts()
    return pd.DataFrame({"class": vc.index.astype(str), "count": vc.values, "share": (vc.values / vc.sum()).round(3)})
