"""Named estimators. Every one takes a feature DataFrame that still carries `year`.

    from pipeline import models
    est = models.make("ridge", scaling="rank")
    est.fit(X_train, y_train); est.predict(X_test)

`year` is used for two things and then dropped: scaling features inside each cohort, and
splitting training cohorts for hyperparameter search. It is never a model input.

Regressors predict the course score. Classifiers predict P(at risk).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold, LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .targets import HURDLE_SCORE

SCALINGS = ("none", "z", "rank", "rank_all", "rank_hw")
SEED = 0
MAE = "neg_mean_absolute_error"     # grid-search scoring for regressors
AUC = "roc_auc"                     # and for classifiers
# Right-skewed counts: log before a linear model sees them.
_LOG_COLUMNS = ("act_n_", "act_sessions", "act_active_days", "act_events_per_active_day",
                "act_days_since_last", "act_first_day", "act_hw_lead_median_h", "hw_lead_median_h")


class CohortScaler(BaseEstimator, TransformerMixin):
    """Put features on a scale that means the same in a 430-events-per-student year and a
    1,054 one, then drop `year`.

    mode  "none"      log1p on counts, nothing per cohort
          "z"         z-score inside each cohort, activity columns
          "rank"      percentile rank inside each cohort, activity columns
          "rank_all"  rank activity and homework scores (for cohorts whose homework marks inflated)
          "rank_hw"   rank activity and homework scores, keep the midterm raw (paper exam, same meaning every year)

    Scaling a test cohort uses that cohort's features, never its labels. A teacher has the same
    information at the checkpoint.
    """

    def __init__(self, mode: str = "rank"):
        self.mode = mode

    def fit(self, X: pd.DataFrame, y=None):
        if self.mode not in SCALINGS:
            raise ValueError(f"scaling must be one of {SCALINGS}")
        self.columns_ = [c for c in X.columns if c != "year"]
        return self

    def _targets(self) -> list[str]:
        prefixes = {"z": ("act_",), "rank": ("act_",), "rank_hw": ("act_", "hw_score", "hw_lead")}.get(
            self.mode, ("act_", "hw_score", "hw_lead", "mt_score"))
        return [c for c in self.columns_ if c.startswith(prefixes)]

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X[self.columns_].astype(float)
        logs = [c for c in self.columns_ if c.startswith(_LOG_COLUMNS)]
        out[logs] = np.sign(out[logs]) * np.log1p(out[logs].abs())
        if self.mode == "none":
            return out
        cols = self._targets()
        if not cols:
            return out
        g = out[cols].groupby(X["year"].to_numpy())
        if self.mode == "z":
            sd = g.transform("std").replace(0, 1).fillna(1)
            out[cols] = (out[cols] - g.transform("mean")) / sd
        else:
            # (rank - 0.5) / n: a column that is constant inside a cohort becomes exactly 0.5 in
            # every cohort. rank / n would give (n + 1) / 2n, which differs between cohorts by
            # 0.001; the standardiser then divides by that and a feature that is all zeros in the
            # training years (a resource added later) explodes on the test cohort.
            out[cols] = (g.rank() - 0.5) / g.transform("count")
        return out

    def get_feature_names_out(self, input_features=None):
        return np.array(self.columns_)


class Select(BaseEstimator, TransformerMixin):
    """Keep `year` and the columns matching given names or prefixes. For fixed-input baselines."""

    def __init__(self, prefixes: tuple[str, ...] = ()):
        self.prefixes = prefixes

    def fit(self, X, y=None):
        self.columns_ = ["year"] + [c for c in X.columns if c != "year" and c.startswith(self.prefixes)]
        if len(self.columns_) == 1:
            raise ValueError(f"no feature column starts with {self.prefixes}")
        return self

    def transform(self, X):
        return X[self.columns_]


class CohortSearch(BaseEstimator):
    """Grid search whose folds are whole training cohorts (leave one cohort out).

    Pooled K-fold would validate on students from the same cohort the model trained on, which
    rewards settings that fit a cohort and not ones that transfer. With one training cohort
    there is nothing to leave out, so it falls back to 5-fold.
    """

    def __init__(self, estimator, grid: dict, scoring: str):
        self.estimator = estimator
        self.grid = grid
        self.scoring = scoring

    def fit(self, X: pd.DataFrame, y):
        years = X["year"].to_numpy()
        if len(np.unique(years)) >= 2:
            cv = list(LeaveOneGroupOut().split(X, y, groups=years))
        else:
            cv = list(KFold(5, shuffle=True, random_state=SEED).split(X))
        if self.scoring == AUC:      # a fold with one class has no AUC
            cv = [(a, b) for a, b in cv if len(np.unique(np.asarray(y)[b])) == 2] or 5
        self.search_ = GridSearchCV(self.estimator, self.grid, cv=cv, scoring=self.scoring).fit(X, y)
        self.best_ = self.search_.best_estimator_
        if hasattr(self.best_, "classes_"):
            self.classes_ = self.best_.classes_
        return self

    def predict(self, X):
        return self.best_.predict(X)

    def predict_proba(self, X):
        return self.best_.predict_proba(X)


class Hurdle(BaseEstimator, RegressorMixin):
    """Two-part score model. 65 student-years sit at 0-9 points, apart from everyone else, and a
    single regression bends toward them.

    Part 1: P(score below `threshold`). Part 2: score, fitted on the rest.
    Prediction: P(low) * mean low score + (1 - P(low)) * part-2 score.
    """

    def __init__(self, classifier, regressor, threshold: float = HURDLE_SCORE):
        self.classifier = classifier
        self.regressor = regressor
        self.threshold = threshold

    def fit(self, X: pd.DataFrame, y):
        y = np.asarray(y, dtype=float)
        low = y < self.threshold
        self.low_mean_ = float(y[low].mean()) if low.any() else 0.0
        self.has_low_ = bool(low.any()) and not low.all()
        if self.has_low_:
            self.classifier_ = clone(self.classifier).fit(X, low.astype(int))
        self.regressor_ = clone(self.regressor).fit(X[~low] if self.has_low_ else X,
                                                    y[~low] if self.has_low_ else y)
        return self

    def predict_low(self, X) -> np.ndarray:
        if not self.has_low_:
            return np.zeros(len(X))
        return self.classifier_.predict_proba(X)[:, 1]

    def predict(self, X) -> np.ndarray:
        p = self.predict_low(X)
        return p * self.low_mean_ + (1 - p) * self.regressor_.predict(X)


class Average(BaseEstimator, RegressorMixin):
    """Mean of several regressors' predictions. Ridge, random forest and LightGBM each pass the
    keep-rule at different checkpoints; their errors differ, so the mean is steadier than any one."""

    def __init__(self, members):
        self.members = members

    def fit(self, X, y):
        self.members_ = [clone(m).fit(X, y) for m in self.members]
        return self

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.members_], axis=0)


class Residual(BaseEstimator, RegressorMixin):
    """Fit `model` on the course score minus the points already earned (`hw_points + mt_points`), and add
    them back. Trees cannot add numbers; this leaves them only the part still to come."""

    EARNED = ("hw_points", "mt_points")

    def __init__(self, model):
        self.model = model

    def _earned(self, X: pd.DataFrame) -> np.ndarray:
        """0 for a feature set without them (clicks only)."""
        return X[[c for c in self.EARNED if c in X]].sum(axis=1).to_numpy(dtype=float)

    def fit(self, X: pd.DataFrame, y):
        self.model_ = clone(self.model).fit(X, np.asarray(y, dtype=float) - self._earned(X))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._earned(X) + self.model_.predict(X)


def _pipe(model, scaling: str, select: tuple[str, ...] | None = None) -> Pipeline:
    steps = [("select", Select(select))] if select else []
    return Pipeline([*steps, ("cohort", CohortScaler(scaling)), ("scale", StandardScaler()), ("model", model)])


def lgbm(objective: str):
    """LightGBM with the project's fixed settings: a classifier for objective "binary", else a regressor."""
    from lightgbm import LGBMClassifier, LGBMRegressor
    cls = LGBMClassifier if objective == "binary" else LGBMRegressor
    return cls(objective=objective, n_estimators=300, learning_rate=0.03, num_leaves=6, min_child_samples=20,
               subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0,
               random_state=SEED, n_jobs=1, verbose=-1)


RIDGE_GRID = {"model__alpha": np.logspace(-1, 3.5, 10)}
LGBM_GRID = {"model__n_estimators": [100, 300], "model__num_leaves": [4, 8]}


def _search(model, scaling: str, grid: dict, scoring: str, select: tuple[str, ...] | None = None) -> CohortSearch:
    return CohortSearch(_pipe(model, scaling, select), grid, scoring)


def _ridge(scaling):
    return _search(Ridge(), scaling, RIDGE_GRID, MAE)


def _logistic(scaling):
    return _search(LogisticRegression(max_iter=5000), scaling, {"model__C": np.logspace(-3, 1, 9)}, AUC)


def _rf(scaling):
    return _search(RandomForestRegressor(n_estimators=300, max_features=0.4, random_state=SEED, n_jobs=1), scaling,
                   {"model__min_samples_leaf": [5, 15]}, MAE)


def _lgbm(scaling):
    return _search(lgbm("mae"), scaling, LGBM_GRID, MAE)


def _hurdle(scaling):
    return Hurdle(_logistic(scaling), _ridge(scaling))


def _final(scaling):
    """The final model: mean of a two-part model and two tree models on the points still to come.
    Fixed hyperparameters; chosen by leave-one-cohort-out error inside the training cohorts."""
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=10, max_features=0.4, random_state=SEED, n_jobs=1)
    return Average([Hurdle(_pipe(LogisticRegression(C=0.1, max_iter=5000), scaling), _pipe(Ridge(alpha=30.0), scaling)),
                    Residual(_pipe(rf, scaling)), Residual(_pipe(lgbm("mae"), scaling))])


REGRESSORS: dict[str, Callable] = {
    # Baselines. Their inputs are fixed, whatever feature set is asked for.
    "mean": lambda s: Pipeline([("cohort", CohortScaler("none")), ("model", DummyRegressor())]),
    "hw_count": lambda s: _pipe(LinearRegression(), "none", select=("hw_sub_frac",)),
    "ridge_counts": lambda s: _search(Ridge(), "none", RIDGE_GRID, MAE, select=("act_n_",)),
    # Models.
    "ridge": _ridge,
    "lasso": lambda s: _search(Lasso(max_iter=20000), s, {"model__alpha": np.logspace(-2, 1, 10)}, MAE),
    "rf": _rf,
    "lgbm": _lgbm,
    "lgbm_huber": lambda s: _pipe(lgbm("huber").set_params(alpha=15.0), s),
    "hurdle": _hurdle,
    "ensemble": lambda s: Average([_ridge(s), _rf(s), _lgbm(s)]),
    "ensemble_hurdle": lambda s: Average([_hurdle(s), _rf(s), _lgbm(s)]),
    "final": _final,
}
CLASSIFIERS: dict[str, Callable] = {
    "logistic": _logistic,
    "lgbm_clf": lambda s: _search(lgbm("binary"), s, LGBM_GRID, AUC),
}


def kind(name: str) -> str:
    if name in REGRESSORS:
        return "regressor"
    if name in CLASSIFIERS:
        return "classifier"
    raise ValueError(f"unknown model {name!r}; choose from {[*REGRESSORS, *CLASSIFIERS]}")


def make(name: str, scaling: str = "rank"):
    return (REGRESSORS if kind(name) == "regressor" else CLASSIFIERS)[name](scaling)
