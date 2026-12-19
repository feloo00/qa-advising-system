"""Model training, comparison, ensembles, tuning, clustering and persistence (leakage-free: preprocessing sits inside the pipeline)."""
from __future__ import annotations

import io
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import (AdaBoostClassifier, AdaBoostRegressor, BaggingClassifier, BaggingRegressor,
                              GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier,
                              RandomForestRegressor, StackingClassifier, StackingRegressor, VotingClassifier, VotingRegressor)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, confusion_matrix, davies_bouldin_score, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score, roc_auc_score, roc_curve,
                             silhouette_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, KFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from . import prep as PR

RS = 42

# model family: (kind, factory, why-it-is-in-the-menu)
def _clf_models():
    return {
        "Logistic Regression": ("Single", LogisticRegression(max_iter=2000), "Linear, interpretable baseline"),
        "Decision Tree": ("Single", DecisionTreeClassifier(max_depth=6, random_state=RS), "Rule-like, handles non-linearity, high variance"),
        "KNN": ("Single", KNeighborsClassifier(n_neighbors=7), "Distance based, needs scaling"),
        "SVM (RBF)": ("Single", SVC(probability=True, random_state=RS), "Flexible margin classifier"),
        "Neural Network (MLP)": ("Single", MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True, max_iter=800, random_state=RS), "Deep learning: 2 hidden layers; needs scaled inputs and enough rows"),
        "Naive Bayes": ("Single", GaussianNB(), "Fast probabilistic baseline"),
        "Random Forest": ("Ensemble: Bagging", RandomForestClassifier(n_estimators=150, random_state=RS, n_jobs=-1), "Averages many trees -> lower variance"),
        "Bagging (trees)": ("Ensemble: Bagging", BaggingClassifier(DecisionTreeClassifier(random_state=RS), n_estimators=30, random_state=RS, n_jobs=1), "Bootstrap-aggregated trees"),
        "AdaBoost": ("Ensemble: Boosting", AdaBoostClassifier(n_estimators=150, random_state=RS), "Sequentially re-weights hard examples"),
        "Gradient Boosting": ("Ensemble: Boosting", GradientBoostingClassifier(random_state=RS), "Sequentially fits residual errors"),
    }


def _reg_models():
    return {
        "Linear Regression": ("Single", LinearRegression(), "Interpretable baseline"),
        "Polynomial Regression (deg 2)": ("Single", Pipeline([("p", PolynomialFeatures(2, include_bias=False)), ("s", StandardScaler()), ("m", Ridge(alpha=1.0))]), "Captures curvature (ridge-regularised)"),
        "Decision Tree": ("Single", DecisionTreeRegressor(max_depth=6, random_state=RS), "Non-linear, high variance"),
        "Neural Network (MLP)": ("Single", MLPRegressor(hidden_layer_sizes=(64, 32), early_stopping=True, max_iter=800, random_state=RS), "Deep learning: 2 hidden layers; needs scaled inputs and enough rows"),
        "KNN": ("Single", KNeighborsRegressor(n_neighbors=7), "Distance based, needs scaling"),
        "SVR (RBF)": ("Single", SVR(), "Kernel regression"),
        "Random Forest": ("Ensemble: Bagging", RandomForestRegressor(n_estimators=150, random_state=RS, n_jobs=-1), "Averages many trees -> lower variance"),
        "Bagging (trees)": ("Ensemble: Bagging", BaggingRegressor(DecisionTreeRegressor(random_state=RS), n_estimators=30, random_state=RS, n_jobs=1), "Bootstrap-aggregated trees"),
        "AdaBoost": ("Ensemble: Boosting", AdaBoostRegressor(n_estimators=150, random_state=RS), "Sequentially re-weights hard examples"),
        "Gradient Boosting": ("Ensemble: Boosting", GradientBoostingRegressor(random_state=RS), "Sequentially fits residual errors"),
    }


def model_menu(task: str) -> dict:
    return _clf_models() if task == "classification" else _reg_models()


GRIDS = {
    "Random Forest": {"m__max_depth": [4, 8, None], "m__min_samples_leaf": [1, 3, 8]},
    "Gradient Boosting": {"m__n_estimators": [100, 200], "m__learning_rate": [0.05, 0.1], "m__max_depth": [2, 3]},
    "Decision Tree": {"m__max_depth": [3, 5, 8], "m__min_samples_leaf": [1, 5, 15]},
    "KNN": {"m__n_neighbors": [3, 7, 15, 25]},
    "Logistic Regression": {"m__C": [0.1, 1, 10]},
    "Neural Network (MLP)": {"m__hidden_layer_sizes": [(32,), (64, 32)], "m__alpha": [1e-4, 1e-2]},
    "SVM (RBF)": {"m__C": [0.5, 1, 5], "m__gamma": ["scale", 0.01]},
}


def _metrics_clf(y, pred, proba, classes) -> dict:
    avg = "binary" if len(classes) == 2 else "weighted"
    pos = classes[-1]
    kw = dict(pos_label=pos) if avg == "binary" else {}
    m = dict(Accuracy=accuracy_score(y, pred), Precision=precision_score(y, pred, average=avg, zero_division=0, **kw),
             Recall=recall_score(y, pred, average=avg, zero_division=0, **kw), F1=f1_score(y, pred, average=avg, zero_division=0, **kw))
    try:
        m["AUC"] = roc_auc_score(y, proba[:, 1]) if len(classes) == 2 else roc_auc_score(y, proba, multi_class="ovr", average="weighted", labels=classes)
    except Exception:
        m["AUC"] = np.nan
    return m


def _metrics_reg(y, pred) -> dict:
    mse = mean_squared_error(y, pred)
    return dict(MAE=mean_absolute_error(y, pred), MSE=mse, RMSE=float(np.sqrt(mse)), R2=r2_score(y, pred))


def _pipe(pre: PR.FullPrep, model):
    return Pipeline([("prep", pre), ("m", model)])


def prepare_xy(df: pd.DataFrame, target: str, task: str):
    d = df.dropna(subset=[target]).reset_index(drop=True)
    y = d[target]
    if task == "classification":
        y = y.astype(str)
    else:
        y = pd.to_numeric(y, errors="coerce")
        keep = y.notna()
        d, y = d[keep].reset_index(drop=True), y[keep].reset_index(drop=True)
    num, cat, skipped = PR.usable_features(d, target)
    return d[num + cat], y, num, cat, skipped


def train_compare(df: pd.DataFrame, target: str, task: str, models: list[str], pre_cfg: dict, test_size: float = 0.25,
                  cv: int = 5, balance: str = "none", progress=None) -> dict:
    """Train every chosen model on a train split, evaluate on a hold-out test split and with k-fold CV on train.
    Returns a dict with results, fitted pipelines and everything needed for plots."""
    X, y, num, cat, skipped = prepare_xy(df, target, task)
    if len(X) < 30:
        raise ValueError("Need at least 30 labelled rows to train and evaluate models.")
    if task == "classification":
        if y.nunique() < 2:
            raise ValueError("The target has only one class.")
        if y.value_counts().min() < 3:
            raise ValueError("Every class needs at least 3 rows (merge or drop rare classes first).")
    strat = y if task == "classification" and y.value_counts().min() >= 2 else None
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=RS, stratify=strat)
    classes = sorted(y.unique()) if task == "classification" else None
    menu = model_menu(task)
    cvobj = (StratifiedKFold(cv, shuffle=True, random_state=RS) if task == "classification" else KFold(cv, shuffle=True, random_state=RS))
    score = "f1_weighted" if task == "classification" else "r2"
    results, fitted, preds = [], {}, {}

    def make_pre():
        return PR.FullPrep(num=num, cat=cat, task=task, **pre_cfg)

    def make_model(name):
        base = menu[name][1]
        from sklearn.base import clone
        m = clone(base)
        if balance == "class_weight" and task == "classification" and hasattr(m, "class_weight"):
            m.set_params(class_weight="balanced")
        return m

    for i, name in enumerate(models):
        if progress:
            progress(i / max(len(models), 1), f"Training {name}")
        t0 = time.time()
        pipe = _pipe(make_pre(), make_model(name))
        Xfit, yfit = Xtr, ytr
        if balance == "oversample" and task == "classification":
            Xfit, yfit = _oversample(Xtr, ytr)
        try:
            cvs = cross_val_score(_pipe(make_pre(), make_model(name)), Xfit if balance != "oversample" else Xtr, yfit if balance != "oversample" else ytr,
                                  cv=cvobj, scoring=score, n_jobs=1)
            pipe.fit(Xfit, yfit)
        except Exception as e:
            results.append(dict(Model=name, Family=menu[name][0], Error=str(e)[:120]))
            continue
        pred = pipe.predict(Xte)
        if task == "classification":
            proba = pipe.predict_proba(Xte) if hasattr(pipe, "predict_proba") else None
            m = _metrics_clf(yte, pred, proba, classes)
            preds[name] = (pred, proba)
        else:
            m = _metrics_reg(yte, pred)
            preds[name] = (pred, None)
        trm = pipe.predict(Xtr)
        m["Train score"] = f1_score(ytr, trm, average="weighted") if task == "classification" else r2_score(ytr, trm)
        results.append(dict(Model=name, Family=menu[name][0], **m, **{f"CV {score}": cvs.mean(), "CV std": cvs.std(),
                                                                    "Seconds": time.time() - t0}))
        fitted[name] = pipe
    if progress:
        progress(1.0, "Done")
    res = pd.DataFrame(results)
    key = "F1" if task == "classification" else "R2"
    if key in res:
        res = res.sort_values(key, ascending=False).reset_index(drop=True)
    return dict(task=task, target=target, results=res, fitted=fitted, preds=preds, Xtr=Xtr, Xte=Xte, ytr=ytr, yte=yte,
                classes=classes, num=num, cat=cat, skipped=skipped, key=key, pre_cfg=pre_cfg, balance=balance)


def _oversample(X: pd.DataFrame, y: pd.Series):
    """Random oversampling of minority classes (train split only)."""
    mx = y.value_counts().max()
    parts = []
    for cl, g in y.groupby(y):
        idx = g.index.to_numpy()
        extra = np.random.default_rng(RS).choice(idx, mx - len(idx), replace=True) if len(idx) < mx else np.array([], dtype=int)
        parts.append(np.concatenate([idx, extra]))
    ix = np.concatenate(parts)
    return X.loc[ix].reset_index(drop=True), y.loc[ix].reset_index(drop=True)


def build_ensembles(out: dict, kinds=("Voting", "Stacking")) -> dict:
    """Add Voting and Stacking ensembles built from the best three trained base models; trained on the same split."""
    task, res = out["task"], out["results"]
    ok = [m for m in res["Model"] if m in out["fitted"]]
    base = [m for m in ok if res.set_index("Model").loc[m, "Family"] == "Single" or True][:4]
    if len(base) < 2:
        return out
    menu = model_menu(task)
    from sklearn.base import clone
    est = [(n.replace(" ", "_").replace("(", "").replace(")", ""), clone(menu[n][1])) for n in base]
    pre_cfg = out["pre_cfg"]
    for kind in kinds:
        if kind == "Voting":
            m = VotingClassifier(est, voting="soft") if task == "classification" else VotingRegressor(est)
        else:
            m = (StackingClassifier(est, final_estimator=LogisticRegression(max_iter=2000), cv=3) if task == "classification"
                 else StackingRegressor(est, final_estimator=Ridge(), cv=3))
        name = f"{kind} ({len(base)} models)"
        pipe = _pipe(PR.FullPrep(num=out["num"], cat=out["cat"], task=task, **pre_cfg), m)
        t0 = time.time()
        try:
            pipe.fit(out["Xtr"], out["ytr"])
        except Exception:
            continue
        pred = pipe.predict(out["Xte"])
        if task == "classification":
            proba = pipe.predict_proba(out["Xte"])
            met = _metrics_clf(out["yte"], pred, proba, out["classes"])
            out["preds"][name] = (pred, proba)
            met["Train score"] = f1_score(out["ytr"], pipe.predict(out["Xtr"]), average="weighted")
        else:
            met = _metrics_reg(out["yte"], pred)
            out["preds"][name] = (pred, None)
            met["Train score"] = r2_score(out["ytr"], pipe.predict(out["Xtr"]))
        row = dict(Model=name, Family="Ensemble: " + kind, **met, Seconds=time.time() - t0)
        out["results"] = pd.concat([out["results"], pd.DataFrame([row])], ignore_index=True)
        out["fitted"][name] = pipe
    out["results"] = out["results"].sort_values(out["key"], ascending=False).reset_index(drop=True)
    return out


def ensemble_verdict(res: pd.DataFrame, key: str) -> str:
    """Plain-language answer to 'did ensembling help?' from the results table."""
    r = res.dropna(subset=[key])
    single, ens = r[r["Family"] == "Single"], r[r["Family"].str.startswith("Ensemble")]
    if single.empty or ens.empty:
        return "Train at least one single model and one ensemble to compare them."
    bs, be = single.iloc[0], ens.iloc[0]
    diff = be[key] - bs[key]
    txt = (f"Best single model: **{bs['Model']}** ({key} {bs[key]:.3f}). Best ensemble: **{be['Model']}** ({key} {be[key]:.3f}). ")
    if diff > 0.005:
        txt += f"Ensembling improved {key} by **{diff:+.3f}**. "
    elif diff < -0.005:
        txt += f"Ensembling did **not** help here ({diff:+.3f}); a simple model was enough, so extra complexity is not justified. "
    else:
        txt += "Ensembles and the best single model are practically tied (difference < 0.005). "
    gap = (be["Train score"] - be[key]) if "Train score" in be else 0
    if gap > 0.1:
        txt += f"The ensemble shows a train/test gap of {gap:.2f}, so some overfitting remains."
    return txt


def tune(out: dict, name: str, cv: int = 3) -> dict:
    """Grid-search a model's key hyper-parameters on the training split and evaluate the tuned model on the test split."""
    task = out["task"]
    grid = GRIDS.get(name)
    if not grid:
        raise ValueError(f"No tuning grid defined for {name}.")
    from sklearn.base import clone
    pipe = _pipe(PR.FullPrep(num=out["num"], cat=out["cat"], task=task, **out["pre_cfg"]), clone(model_menu(task)[name][1]))
    score = "f1_weighted" if task == "classification" else "r2"
    gs = GridSearchCV(pipe, grid, cv=cv, scoring=score, n_jobs=1).fit(out["Xtr"], out["ytr"])
    pred = gs.predict(out["Xte"])
    if task == "classification":
        m = _metrics_clf(out["yte"], pred, gs.predict_proba(out["Xte"]), out["classes"])
    else:
        m = _metrics_reg(out["yte"], pred)
    return dict(best_params={k.replace("m__", ""): v for k, v in gs.best_params_.items()}, cv_score=gs.best_score_, test=m, model=gs.best_estimator_)


def curve_data(out: dict, name: str) -> dict:
    pred, proba = out["preds"][name]
    yte = out["yte"]
    if out["task"] == "classification":
        cl = out["classes"]
        cm = confusion_matrix(yte, pred, labels=cl)
        d = dict(cm=cm, labels=cl)
        if proba is not None and len(cl) == 2:
            fpr, tpr, _ = roc_curve(yte, proba[:, 1], pos_label=cl[1])
            d.update(fpr=fpr, tpr=tpr)
        return d
    return dict(y=np.asarray(yte), pred=np.asarray(pred))


def importance(out: dict, name: str, n_repeats: int = 5, top: int = 15) -> pd.DataFrame:
    """Permutation importance on the raw input columns (works for every model, measured on the hold-out set)."""
    pipe = out["fitted"][name]
    scoring = "f1_weighted" if out["task"] == "classification" else "r2"
    r = permutation_importance(pipe, out["Xte"], out["yte"], n_repeats=n_repeats, random_state=RS, scoring=scoring, n_jobs=1)
    df = pd.DataFrame({"feature": out["Xte"].columns, "importance": r.importances_mean, "std": r.importances_std})
    return df.sort_values("importance", ascending=False).head(top).reset_index(drop=True)


def predict_frame(pipe, X: pd.DataFrame, task: str, classes=None) -> pd.DataFrame:
    out = X.copy()
    out["prediction"] = pipe.predict(X)
    if task == "classification" and hasattr(pipe, "predict_proba"):
        pr = pipe.predict_proba(X)
        out["confidence"] = pr.max(axis=1).round(3)
    return out


def model_bytes(pipe, meta: dict) -> bytes:
    buf = io.BytesIO()
    joblib.dump({"pipeline": pipe, "meta": meta}, buf)
    return buf.getvalue()


# --------------------------------------------------------------------------- clustering
def cluster(df: pd.DataFrame, cols: list[str], method: str = "KMeans", k: int = 3, eps: float = 0.8, min_samples: int = 5,
            scaler: str = "StandardScaler") -> dict:
    x = df[cols].apply(pd.to_numeric, errors="coerce")
    x = x.fillna(x.median())
    keep = x.index
    Z = PR.SCALERS[scaler]().fit_transform(x) if PR.SCALERS.get(scaler) else x.values
    if method == "KMeans":
        lab = KMeans(k, n_init=10, random_state=RS).fit_predict(Z)
    elif method == "Hierarchical (Ward)":
        lab = AgglomerativeClustering(k).fit_predict(Z)
    else:
        lab = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(Z)
    n_cl = len(set(lab) - {-1})
    out = dict(labels=lab, n_clusters=n_cl, noise=int((lab == -1).sum()))
    mask = lab != -1
    if n_cl >= 2 and mask.sum() > n_cl:
        out["silhouette"] = float(silhouette_score(Z[mask], lab[mask]))
        out["davies_bouldin"] = float(davies_bouldin_score(Z[mask], lab[mask]))
    p = PCA(2, random_state=RS).fit(Z)
    xy = p.transform(Z)
    out["pca"] = xy
    out["explained"] = float(p.explained_variance_ratio_.sum())
    prof = x.assign(cluster=lab).groupby("cluster").agg(["mean"]).round(2)
    prof.columns = [c[0] for c in prof.columns]
    prof.insert(0, "size", pd.Series(lab).value_counts().sort_index().values)
    out["profile"] = prof.reset_index()
    return out


def k_sweep(df: pd.DataFrame, cols: list[str], kmax: int = 8, scaler: str = "StandardScaler") -> pd.DataFrame:
    x = df[cols].apply(pd.to_numeric, errors="coerce")
    Z = PR.SCALERS[scaler]().fit_transform(x.fillna(x.median())) if PR.SCALERS.get(scaler) else x.fillna(x.median()).values
    rows = []
    for k in range(2, kmax + 1):
        km = KMeans(k, n_init=10, random_state=RS).fit(Z)
        rows.append(dict(k=k, inertia=km.inertia_, silhouette=silhouette_score(Z, km.labels_), davies_bouldin=davies_bouldin_score(Z, km.labels_)))
    return pd.DataFrame(rows)
