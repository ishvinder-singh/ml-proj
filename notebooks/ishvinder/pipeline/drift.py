"""Question 3: what goes wrong when a model meets a new cohort.

    from pipeline import drift
    drift.decompose(preds, ceiling)     # cohort offset vs ordering error, per test cohort
    drift.correlations(X, T)            # Spearman of each feature with the score, per year
    drift.shap_by_period(X, T)          # mean |SHAP| per feature, model trained on early vs late cohorts

A model's error on a new cohort splits into two parts:
    offset     the mean of (prediction - truth): the whole cohort is predicted too high or too low
    ordering   what is left after removing the offset: students ranked in the wrong places
A cohort-level offset cannot be learned from 5-6 training cohorts and does not touch AUC, which
depends on order only. Ordering error is what a better model can fix.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import models
from .features import KEY, columns

PERIODS = {"early": (2019, 2021, 2022), "late": (2024, 2025, 2026)}


def decompose(preds: pd.DataFrame, ceiling: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per checkpoint and test cohort: MAE, offset, MAE after removing the offset, and the
    in-cohort MAE (`ceiling`: predictions from scheme in_cohort) for comparison."""
    by = [c for c in ("checkpoint", "model") if c in preds.columns]
    d = preds.assign(err=preds["pred"] - preds["y_true"])
    g = d.groupby([*by, "year"])
    out = pd.DataFrame({
        "mae": g["err"].apply(lambda e: e.abs().mean()),
        "offset": g["err"].mean(),
        "mae_without_offset": g["err"].apply(lambda e: (e - e.mean()).abs().mean()),
        "true_mean": g["y_true"].mean(),
        "pred_mean": g["pred"].mean(),
    })
    if ceiling is not None:
        c = ceiling.assign(err=ceiling["pred"] - ceiling["y_true"])
        out["mae_in_cohort"] = c.groupby([*by, "year"])["err"].apply(lambda e: e.abs().mean())
    out["offset_share"] = 1 - out["mae_without_offset"] / out["mae"]
    return out.reset_index()


def correlations(X: pd.DataFrame, T: pd.DataFrame, target: str = "score") -> pd.DataFrame:
    """Spearman correlation of every feature with the target, per graded year. Long format."""
    d = X.merge(T[[*KEY, target]], on=KEY)
    rows = []
    for year, g in d.groupby("year"):
        for c in columns(X, "combined"):
            if g[c].nunique() > 1:
                rows.append({"year": year, "feature": c, "spearman": stats.spearmanr(g[c], g[target])[0]})
    return pd.DataFrame(rows)


def shap_by_period(X: pd.DataFrame, T: pd.DataFrame, periods=PERIODS, scaling: str = "rank",
                   feature_set: str = "combined") -> pd.DataFrame:
    """Mean |SHAP| per feature for a LightGBM score model fitted on each period's cohorts,
    explained on those same cohorts. A feature whose share of importance moves between periods
    is one whose link to the score changed."""
    import shap
    from lightgbm import LGBMRegressor

    d = X.merge(T[[*KEY, "score"]], on=KEY)
    cols = ["year", *columns(X, feature_set)]
    rows = []
    for name, years in periods.items():
        part = d[d["year"].isin(years)]
        scaler = models.CohortScaler(scaling).fit(part[cols])
        Z = scaler.transform(part[cols])
        model = models._lgbm("mae", LGBMRegressor).fit(Z, part["score"])
        values = shap.TreeExplainer(model).shap_values(Z)
        imp = np.abs(values).mean(axis=0)
        rows += [{"period": name, "feature": f, "mean_abs_shap": v, "share": v / imp.sum()}
                 for f, v in zip(Z.columns, imp)]
    return pd.DataFrame(rows)
