"""Score a model the way the brief asks: train on earlier cohorts, test on a later one.

    from pipeline import evaluate, features, targets
    preds = evaluate.run("ridge", features.build("pre_midterm"), targets.table())
    evaluate.summarise(preds)          # one row per test cohort
    evaluate.bootstrap(preds)          # confidence intervals

Schemes:
    all_prior      every graded cohort before the test cohort (headline: what a teacher could deploy)
    previous_only  the single graded cohort before the test cohort
    in_cohort      cross-validation inside the test cohort. Needs that cohort's own labels, so it
                   cannot be deployed; it is the ceiling the other two are compared with.

`run` returns one row per test student with the prediction; every metric is computed from that
table, so tables, figures and intervals all come from the same predictions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.base import clone
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold

from . import models
from .features import FEATURE_SETS, KEY, columns
from .targets import RISK_THRESHOLD, letter_index

SCHEMES = ("all_prior", "previous_only", "in_cohort")
TEST_YEARS = (2022, 2023, 2024, 2025, 2026)
RECALL_TARGET = 0.70
KEEP_WINS = 4                 # a model is kept when it beats the reference in this many test cohorts
IN_COHORT_FOLDS = 5
IN_COHORT_REPEATS = 3


def train_years(test_year: int, labelled_years, scheme: str) -> list[int]:
    earlier = sorted(y for y in labelled_years if y < test_year)
    if scheme == "all_prior":
        return earlier
    if scheme == "previous_only":
        return earlier[-1:]
    raise ValueError(f"scheme {scheme!r} has no training cohorts; choose from {SCHEMES}")


def _check_split(train: pd.DataFrame, test_year: int) -> None:
    if len(train) == 0:
        raise ValueError(f"no training rows for test cohort {test_year}")
    if train["year"].max() >= test_year:
        raise ValueError(f"training rows from {train['year'].max()} for test cohort {test_year}: "
                         "a model may only see earlier cohorts")


def _risk_and_score(est, X: pd.DataFrame, is_classifier: bool) -> tuple[np.ndarray, np.ndarray]:
    """(predicted score, risk) where higher risk = more likely to fail or drop."""
    if is_classifier:
        p = est.predict_proba(X)[:, 1]
        return np.full(len(X), np.nan), p
    pred = est.predict(X)
    return pred, -pred


def _recall_threshold(risk: np.ndarray, at_risk: np.ndarray, recall: float = RECALL_TARGET) -> float:
    """Largest cut on `risk` that still flags `recall` of the at-risk students."""
    pos = np.sort(risk[at_risk.astype(bool)])
    if len(pos) == 0:
        return np.nan
    return float(pos[int(np.floor((1 - recall) * len(pos)))])


def _fitted_copy(est):
    """The chosen settings without the search, so out-of-fold predictions are cheap."""
    if isinstance(est, models.CohortSearch):
        return clone(est.best_)
    if isinstance(est, models.Hurdle):
        return models.Hurdle(_fitted_copy(est.classifier_) if est.has_low_ else est.classifier,
                             _fitted_copy(est.regressor_), est.threshold)
    if isinstance(est, models.Average):
        return models.Average([_fitted_copy(m) for m in est.members_])
    if isinstance(est, models.Residual):
        return models.Residual(_fitted_copy(est.model_))
    return clone(est)


def _tuned_threshold(est, Xtr: pd.DataFrame, ytr, risk_tr: np.ndarray, is_classifier: bool) -> tuple[float, float]:
    """Operating point reaching the recall target on training cohorts, from predictions made for
    each training cohort by a model that did not see it.

    Returns (threshold on the risk score, share of students that threshold flagged). The share
    transfers better: predicted scores drift between cohorts, so a fixed cut on them flags a
    different share of each new cohort, while "flag the riskiest 30%" does not depend on the drift.
    """
    years = Xtr["year"].to_numpy()
    if len(np.unique(years)) < 2:
        return np.nan, np.nan
    oof = np.full(len(Xtr), np.nan)
    for a, b in LeaveOneGroupOut().split(Xtr, groups=years):
        m = _fitted_copy(est).fit(Xtr.iloc[a], np.asarray(ytr)[a])
        oof[b] = _risk_and_score(m, Xtr.iloc[b], is_classifier)[1]
    # Pool cohorts by rank within cohort, so one cohort's offset does not set the cut for all.
    pct = pd.Series(oof).groupby(years).rank(pct=True).to_numpy()
    share = float((pct >= _recall_threshold(pct, risk_tr)).mean())
    return _recall_threshold(oof, risk_tr), share


def _in_cohort(make, test: pd.DataFrame, cols: list[str], label: str, is_clf: bool) -> dict:
    """Out-of-fold predictions inside the test cohort, averaged over repeated stratified folds."""
    y = test[label].to_numpy(dtype=float)
    strat = test["at_risk"].astype(int).to_numpy()
    preds, risks = [], []
    for rep in range(IN_COHORT_REPEATS):
        p, r = np.full(len(test), np.nan), np.full(len(test), np.nan)
        for a, b in StratifiedKFold(IN_COHORT_FOLDS, shuffle=True, random_state=rep).split(test, strat):
            est = make().fit(test.iloc[a][cols], y[a])
            p[b], r[b] = _risk_and_score(est, test.iloc[b][cols], is_clf)
        preds.append(p)
        risks.append(r)
    # No training cohorts, so no training mean to compare with.
    return {"pred": np.mean(preds, axis=0), "risk": np.mean(risks, axis=0),
            "n_train": int(len(test) * (IN_COHORT_FOLDS - 1) / IN_COHORT_FOLDS)}


def _from_earlier(make, train: pd.DataFrame, test: pd.DataFrame, cols: list[str], label: str, target: str,
                  is_clf: bool) -> dict:
    """Predictions from a model fitted on earlier cohorts, with the operating point tuned on them."""
    _check_split(train, int(test["year"].iloc[0]))
    ytr = train[label].to_numpy(dtype=float)
    est = make().fit(train[cols], ytr)
    pred, risk = _risk_and_score(est, test[cols], is_clf)
    threshold, flag_share = _tuned_threshold(est, train[cols], ytr, train["at_risk"].to_numpy(), is_clf)
    return {"pred": pred, "risk": risk, "p_low": est.predict_low(test[cols]) if hasattr(est, "predict_low") else np.nan,
            "base_pred": train[target].mean(), "threshold": threshold, "flag_share": flag_share,
            "n_train": len(train)}


def run(model: str, X: pd.DataFrame, T: pd.DataFrame, *, target: str = "score", scheme: str = "all_prior",
        feature_set: str = "combined", scaling: str = "rank", test_years=TEST_YEARS,
        estimator=None) -> pd.DataFrame:
    """Predictions for every test cohort. `estimator` overrides the registry (tests, experiments)."""
    if scheme not in SCHEMES:
        raise ValueError(f"scheme must be one of {SCHEMES}")
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"feature_set must be one of {tuple(FEATURE_SETS)}")
    is_clf = estimator is None and models.kind(model) == "classifier"
    label = "at_risk" if is_clf else target
    data = X.merge(T, on=KEY, how="inner", validate="one_to_one")
    data = data[data[label].notna()].reset_index(drop=True)
    cols = ["year", *columns(X, feature_set)]
    make = (lambda: clone(estimator)) if estimator is not None else (lambda: models.make(model, scaling))
    labelled = sorted(data["year"].unique())

    out = []
    for year in test_years:
        test = data[data["year"] == year]
        if test.empty:
            continue
        if scheme == "in_cohort":
            got = _in_cohort(make, test, cols, label, is_clf)
        else:
            train = data[data["year"].isin(train_years(year, labelled, scheme))]
            got = _from_earlier(make, train, test, cols, label, target, is_clf)
        out.append(pd.DataFrame({
            "year": year, "actor_id": test["actor_id"].to_numpy(), "y_true": test[target].to_numpy(dtype=float),
            "pred": got["pred"], "risk": got["risk"], "p_low": got.get("p_low", np.nan),
            "base_pred": got.get("base_pred", np.nan), "threshold": got.get("threshold", np.nan),
            "flag_share": got.get("flag_share", np.nan),
            "at_risk": test["at_risk"].to_numpy(), "dropout": test["dropout"].to_numpy(), "n_train": got["n_train"],
        }))
    res = pd.concat(out, ignore_index=True)
    return res.assign(model=model, target=target, scheme=scheme, feature_set=feature_set, scaling=scaling)


# ---------------------------------------------------------------- metrics

def auc(y: np.ndarray, score: np.ndarray) -> float:
    """ROC AUC by ranks: the chance a random positive is scored above a random negative."""
    y = np.asarray(y, dtype=bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(score)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def average_precision(y: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y, dtype=bool)
    if y.sum() == 0:
        return np.nan
    order = np.argsort(-score, kind="stable")
    hits = y[order]
    precision = np.cumsum(hits) / np.arange(1, len(y) + 1)
    return float(precision[hits].mean())


def _flag_metrics(y: np.ndarray, flag: np.ndarray, name: str) -> dict:
    tp = (flag & y).sum()
    return {f"recall_{name}": tp / y.sum() if y.sum() else np.nan,
            f"precision_{name}": tp / flag.sum() if flag.sum() else np.nan,
            f"flagged_{name}": flag.mean()}


def cohort_metrics(d: pd.DataFrame) -> dict:
    """All metrics for one test cohort's predictions."""
    y, p, risk = d["y_true"].to_numpy(), d["pred"].to_numpy(), d["risk"].to_numpy()
    at_risk, dropout = d["at_risk"].to_numpy(dtype=bool), d["dropout"].to_numpy(dtype=bool)
    m: dict = {"n": len(d), "n_train": d["n_train"].iloc[0], "at_risk_share": at_risk.mean()}
    if not np.isnan(p).all():
        err = p - y
        base = d["base_pred"].to_numpy()
        m["mae"] = np.abs(err).mean()
        m["rmse"] = np.sqrt((err ** 2).mean())
        m["r2"] = 1 - (err ** 2).sum() / ((y - y.mean()) ** 2).sum()
        m["mae_base"] = np.abs(base - y).mean()
        m["mae_gain"] = 1 - m["mae"] / m["mae_base"]
        if d["target"].iloc[0] == "score":
            lt, lp = letter_index(y), letter_index(p)
            m["letter_exact"] = (lt == lp).mean()
            m["letter_within1"] = (np.abs(lt - lp) <= 1).mean()
            m.update(_flag_metrics(at_risk, p < RISK_THRESHOLD, "at50"))
    if d["target"].iloc[0] == "score" and not np.isnan(risk).all():
        m["auc_at_risk"] = auc(at_risk, risk)
        m["ap_at_risk"] = average_precision(at_risk, risk)
        m["auc_dropout"] = auc(dropout, risk)
        m["auc_fail"] = auc(at_risk[~dropout], risk[~dropout])     # F against pass, among students who finished
        thr = d["threshold"].iloc[0]
        if not np.isnan(thr):
            m.update(_flag_metrics(at_risk, risk >= thr, "tuned"))
        share = d["flag_share"].iloc[0] if "flag_share" in d else np.nan
        if not np.isnan(share):
            pct = rankdata(risk) / len(risk)
            m.update(_flag_metrics(at_risk, pct > 1 - share, "share"))
    return m


GROUP = ["checkpoint", "variant", "target", "scheme", "feature_set", "scaling", "model"]


def summarise(preds: pd.DataFrame) -> pd.DataFrame:
    """One row per configuration and test cohort."""
    by = [c for c in GROUP if c in preds.columns] + ["year"]
    rows = [dict(zip(by, key if isinstance(key, tuple) else (key,))) | cohort_metrics(d)
            for key, d in preds.groupby(by, sort=False)]
    return pd.DataFrame(rows)


def average(summary: pd.DataFrame) -> pd.DataFrame:
    """Mean over test cohorts, plus how many cohorts each configuration was scored on."""
    by = [c for c in GROUP if c in summary.columns]
    num = summary.drop(columns=["year", "n", "n_train"]).groupby(by, sort=False).mean(numeric_only=True)
    return num.assign(cohorts=summary.groupby(by, sort=False).size()).reset_index()


def wins(summary: pd.DataFrame, model: str, reference: str = "ridge", metric: str = "mae",
         lower_is_better: bool = True) -> pd.DataFrame:
    """In how many test cohorts `model` beats `reference`. A model is kept at KEEP_WINS or more."""
    by = [c for c in GROUP if c in summary.columns and c != "model"]
    wide = summary[summary["model"].isin([model, reference])].pivot_table(index=[*by, "year"], columns="model",
                                                                         values=metric)
    better = wide[model] < wide[reference] if lower_is_better else wide[model] > wide[reference]
    return better.groupby(level=by).agg(wins="sum", cohorts="size").reset_index()


def bootstrap(preds: pd.DataFrame, metrics=("mae", "mae_gain", "auc_at_risk", "auc_fail"), n: int = 1000,
              seed: int = 0) -> pd.DataFrame:
    """95% interval per configuration and test cohort, resampling students within the cohort."""
    by = [c for c in GROUP if c in preds.columns] + ["year"]
    rng = np.random.default_rng(seed)
    rows = []
    for key, d in preds.groupby(by, sort=False):
        d = d.reset_index(drop=True)
        draws = {m: [] for m in metrics}
        for _ in range(n):
            s = cohort_metrics(d.iloc[rng.integers(0, len(d), len(d))])
            for m in metrics:
                draws[m].append(s.get(m, np.nan))
        row = dict(zip(by, key))
        for m in metrics:
            v = np.asarray(draws[m], dtype=float)
            if np.isnan(v).all():
                continue
            row[f"{m}_lo"], row[f"{m}_hi"] = np.nanpercentile(v, [2.5, 97.5])
        rows.append(row)
    return pd.DataFrame(rows)
