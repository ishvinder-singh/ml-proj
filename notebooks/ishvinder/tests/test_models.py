"""Cohort scaling, cohort-wise grid search and the hurdle model."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from pipeline import models

# Two cohorts of three and a cohort of one; a count, a homework score and a column that never varies.
X = pd.DataFrame({"year": [2021, 2021, 2021, 2022, 2022, 2022, 2023],
                  "act_n_events": [1.0, 3, 5, 10, 30, 50, 7],
                  "hw_score_mean": [0.2, 0.5, 0.8, 0.9, 0.95, 1.0, 0.4],
                  "act_flag": [0.0] * 7})


def scaled(mode):
    return models.CohortScaler(mode).fit(X).transform(X)


def test_none_only_logs_counts_and_drops_year():
    Z = scaled("none")
    assert list(Z.columns) == ["act_n_events", "hw_score_mean", "act_flag"]
    assert np.allclose(Z["act_n_events"], np.log1p(X["act_n_events"]))
    assert np.allclose(Z["hw_score_mean"], X["hw_score_mean"])


def test_z_scores_activity_inside_each_cohort():
    Z = scaled("z")
    g = Z.groupby(X["year"])["act_n_events"]
    assert np.allclose(g.mean(), 0) and np.allclose(g.std().loc[[2021, 2022]], 1)
    assert Z["act_n_events"].iloc[6] == 0                      # a cohort of one: no spread, no division by zero
    assert (Z["act_flag"] == 0).all()
    assert np.allclose(Z["hw_score_mean"], X["hw_score_mean"])  # homework scores keep their scale


def test_rank_puts_each_cohort_on_the_same_percentile_scale():
    Z = scaled("rank")
    assert np.allclose(Z["act_n_events"], [1 / 6, 1 / 2, 5 / 6, 1 / 6, 1 / 2, 5 / 6, 1 / 2])
    assert (Z["act_flag"] == 0.5).all()                         # constant inside a cohort: 0.5 in every cohort
    assert np.allclose(Z["hw_score_mean"], X["hw_score_mean"])
    assert np.allclose(scaled("rank_all")["hw_score_mean"], [1 / 6, 1 / 2, 5 / 6, 1 / 6, 1 / 2, 5 / 6, 1 / 2])


def test_unknown_scaling_is_refused():
    with pytest.raises(ValueError, match="scaling"):
        models.CohortScaler("minmax").fit(X)


def test_search_validates_on_whole_cohorts_and_skips_one_class_folds():
    rng = np.random.default_rng(0)
    data = pd.DataFrame({"year": np.repeat([2021, 2022, 2023], 20), "x": rng.normal(size=60)})
    y = np.array(data["x"] > 0, dtype=int)
    grid = {"C": [0.1, 1.0]}
    two = models.CohortSearch(LogisticRegression(), grid, models.AUC).fit(data[data["year"] < 2023], y[:40])
    assert two.search_.n_splits_ == 2                           # leave one cohort out
    y[40:] = 0                                                 # 2023 has one class: no AUC there
    three = models.CohortSearch(LogisticRegression(), grid, models.AUC).fit(data, y)
    assert three.search_.n_splits_ == 2
    one = models.CohortSearch(LogisticRegression(), grid, models.AUC).fit(data[data["year"] == 2021], y[:20])
    assert one.search_.n_splits_ == 5                           # one cohort: 5-fold


def test_hurdle_mixes_the_low_mean_and_the_regression():
    x = pd.DataFrame({"x": [0.0, 0.1, 0.2, 0.3, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5]})
    y = np.array([2.0, 4.0, 2.0, 4.0, 10.0, 50.0, 55.0, 60.0, 65.0, 70.0])     # 10 is not below the threshold
    h = models.Hurdle(LogisticRegression(), LinearRegression(), threshold=10).fit(x, y)
    assert h.low_mean_ == 3.0
    high = y >= 10
    assert np.allclose(h.regressor_.coef_, LinearRegression().fit(x[high], y[high]).coef_)
    p = h.classifier_.predict_proba(x)[:, 1]                   # P(low)
    assert p[0] > p[-1]
    assert np.allclose(h.predict(x), p * 3.0 + (1 - p) * h.regressor_.predict(x))


def test_hurdle_without_low_scores_is_the_regression():
    x = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})
    y = np.array([20.0, 40.0, 60.0, 80.0])
    h = models.Hurdle(LogisticRegression(), LinearRegression()).fit(x, y)
    assert not h.has_low_ and (h.predict_low(x) == 0).all()
    assert np.allclose(h.predict(x), y)
