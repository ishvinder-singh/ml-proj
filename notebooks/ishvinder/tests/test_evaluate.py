"""The evaluator must never let a model see the test cohort or a later one."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin

from pipeline import evaluate

YEARS = (2022, 2023, 2024)


class Recorder(BaseEstimator, RegressorMixin):
    """Predicts the training mean and remembers which cohorts it was fitted on."""
    seen: list = []

    def fit(self, X, y):
        Recorder.seen.append(sorted(X["year"].unique()))
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_)


class OneColumn(BaseEstimator, RegressorMixin):
    def __init__(self, column="hw_leak"):
        self.column = column

    def fit(self, X, y):
        self.coef_ = np.polyfit(X[self.column], y, 1)
        return self

    def predict(self, X):
        return np.polyval(self.coef_, X[self.column])


def test_all_prior_trains_only_on_earlier_cohorts(tiny):
    X = tiny.build("pre_midterm")
    for year in YEARS:
        Recorder.seen = []
        preds = evaluate.run("recorder", X, tiny.targets, estimator=Recorder(), test_years=(year,))
        # Every fit made while scoring this cohort, including the ones behind the tuned threshold.
        assert Recorder.seen and all(max(seen) < year for seen in Recorder.seen)
        assert any(seen == [y for y in (2021, 2022, 2023) if y < year] for seen in Recorder.seen)
        assert len(preds) == (tiny.targets["year"] == year).sum()


def test_previous_only_trains_on_one_cohort(tiny):
    preds = evaluate.run("mean", tiny.build("pre_midterm"), tiny.targets, scheme="previous_only", test_years=YEARS)
    assert (preds.groupby("year")["n_train"].first() == 60).all()


def test_first_cohort_cannot_be_a_test_cohort(tiny):
    with pytest.raises(ValueError, match="no training rows"):
        evaluate.run("mean", tiny.build("pre_midterm"), tiny.targets, test_years=(2021,))


def test_later_cohort_in_training_is_refused():
    train = pd.DataFrame({"year": [2021, 2024]})
    with pytest.raises(ValueError, match="earlier cohorts"):
        evaluate._check_split(train, 2023)


def test_unknown_scheme_and_feature_set_raise(tiny):
    X = tiny.build("early")
    with pytest.raises(ValueError):
        evaluate.run("mean", X, tiny.targets, scheme="random_split")
    with pytest.raises(ValueError):
        evaluate.run("mean", X, tiny.targets, feature_set="everything")


def test_a_feature_equal_to_the_target_gives_zero_error(tiny):
    X = tiny.build("early").merge(tiny.targets[["year", "actor_id", "score"]]).rename(columns={"score": "hw_leak"})
    s = evaluate.summarise(evaluate.run("leak", X, tiny.targets, estimator=OneColumn(), test_years=YEARS))
    assert s["mae"].max() < 1e-6 and s["mae_gain"].min() > 0.999


def test_a_noise_feature_gives_no_gain(tiny):
    X = tiny.build("early")
    X["hw_leak"] = np.random.default_rng(0).normal(size=len(X))
    s = evaluate.summarise(evaluate.run("noise", X, tiny.targets, estimator=OneColumn(), test_years=YEARS))
    assert s["mae_gain"].abs().max() < 0.1


def test_planted_engagement_signal_is_recovered(tiny):
    s = evaluate.summarise(evaluate.run("ridge", tiny.build("pre_midterm"), tiny.targets, test_years=YEARS))
    assert s["mae_gain"].mean() > 0.15
    assert s["auc_at_risk"].mean() > 0.75


def test_score_improves_once_the_midterm_is_known(tiny):
    mae = {cp: evaluate.summarise(evaluate.run("ridge", tiny.build(cp), tiny.targets, test_years=YEARS))["mae"].mean()
           for cp in ("early", "post_midterm")}
    assert mae["post_midterm"] < mae["early"]


def test_in_cohort_scores_every_student_once(tiny):
    preds = evaluate.run("ridge", tiny.build("pre_midterm"), tiny.targets, scheme="in_cohort", test_years=(2023,))
    assert len(preds) == 60 and preds["pred"].notna().all()


def test_classifier_and_hurdle_run(tiny):
    X = tiny.build("pre_midterm")
    clf = evaluate.summarise(evaluate.run("logistic", X, tiny.targets, test_years=YEARS))
    assert "mae" not in clf or clf["mae"].isna().all()
    assert clf["auc_at_risk"].between(0.5, 1).all()
    hurdle = evaluate.run("hurdle", X, tiny.targets, test_years=YEARS)
    assert hurdle["p_low"].between(0, 1).all()


def test_auc_matches_its_definition():
    y = np.array([1, 1, 0, 0, 0]); s = np.array([0.9, 0.4, 0.5, 0.1, 0.4])
    pairs = [(a > b) + 0.5 * (a == b) for a in s[y == 1] for b in s[y == 0]]
    assert evaluate.auc(y, s) == pytest.approx(np.mean(pairs))
    assert np.isnan(evaluate.auc(np.zeros(4), np.arange(4.0)))


def test_recall_threshold_flags_the_asked_share():
    risk = np.arange(100.0); at_risk = np.arange(100) >= 80
    thr = evaluate._recall_threshold(risk, at_risk, recall=0.7)
    assert ((risk >= thr) & at_risk).sum() / at_risk.sum() >= 0.7


def test_share_flagging_flags_the_training_share(tiny):
    preds = evaluate.run("ridge", tiny.build("pre_midterm"), tiny.targets, test_years=(2023, 2024))
    s = evaluate.summarise(preds)
    share = preds.groupby("year")["flag_share"].first()
    assert share.between(0.01, 0.99).all()
    assert np.allclose(s.set_index("year")["flagged_share"], share, atol=1 / 60 + 1e-9)


def test_ensemble_averages_its_members(tiny):
    from pipeline import models
    X = tiny.build("pre_midterm").merge(tiny.targets[["year", "actor_id", "score"]])
    cols = ["year", "hw_score_mean", "act_n_events"]
    ens = models.Average([models.make("ridge"), models.make("lgbm")]).fit(X[cols], X["score"])
    each = [m.predict(X[cols]) for m in ens.members_]
    assert np.allclose(ens.predict(X[cols]), np.mean(each, axis=0))


def test_offset_decomposition():
    from pipeline import drift
    preds = pd.DataFrame({"year": 2023, "y_true": [50.0, 60.0, 70.0], "pred": [60.0, 72.0, 78.0]})
    d = drift.decompose(preds).iloc[0]
    assert d["offset"] == pytest.approx(10.0)
    assert d["mae"] == pytest.approx(10.0)
    assert d["mae_without_offset"] == pytest.approx(4 / 3)


def test_bootstrap_intervals_bracket_each_cohorts_estimate(tiny):
    preds = evaluate.run("ridge", tiny.build("pre_midterm"), tiny.targets, test_years=(2023, 2024))
    point = evaluate.summarise(preds).set_index("year")
    ci = evaluate.bootstrap(preds, n=200).set_index("year")
    assert sorted(ci.index) == [2023, 2024]
    for m in ("mae", "auc_at_risk"):
        assert ((ci[f"{m}_lo"] <= point[m]) & (point[m] <= ci[f"{m}_hi"])).all()


def test_select_keeps_year_and_the_named_columns():
    from pipeline import models
    X = pd.DataFrame({"year": [2023], "hw_sub_frac": [0.5], "act_n_events": [3.0]})
    assert list(models.Select(("hw_",)).fit(X).transform(X).columns) == ["year", "hw_sub_frac"]
    with pytest.raises(ValueError, match="no feature column"):
        models.Select(("mt_",)).fit(X)


# ---------------------------------------------------------------- metrics, checked against scikit-learn and by hand

def _cohort(target="score"):
    y = np.array([95.0, 75, 55, 45, 20, 5])
    pred = np.array([95.0, 78, 40, 50, 30, 12])         # one prediction exactly on the at-risk line
    return pd.DataFrame({"year": 2024, "y_true": y, "pred": pred, "risk": -pred, "base_pred": 60.0,
                         "threshold": -50.0, "flag_share": 0.5, "n_train": 100, "target": target,
                         "at_risk": [False, False, False, True, True, True],
                         "dropout": [False, False, False, False, False, True]})


def test_cohort_metrics_match_their_definitions():
    from sklearn.metrics import average_precision_score, mean_absolute_error, r2_score, roc_auc_score
    d = _cohort()
    m = evaluate.cohort_metrics(d)
    y, p, risk, at_risk = d["y_true"], d["pred"], d["risk"], d["at_risk"]
    assert m["n"] == 6 and m["n_train"] == 100 and m["at_risk_share"] == 0.5
    assert m["mae"] == pytest.approx(mean_absolute_error(y, p))
    assert m["rmse"] == pytest.approx(np.sqrt(408 / 6))
    assert m["r2"] == pytest.approx(r2_score(y, p))
    assert m["mae_base"] == pytest.approx(27.5) and m["mae_gain"] == pytest.approx(1 - (40 / 6) / 27.5)
    assert m["auc_at_risk"] == pytest.approx(roc_auc_score(at_risk, risk))
    assert m["ap_at_risk"] == pytest.approx(average_precision_score(at_risk, risk))
    assert m["auc_dropout"] == pytest.approx(roc_auc_score(d["dropout"], risk))
    finished = ~d["dropout"]
    assert m["auc_fail"] == pytest.approx(roc_auc_score(at_risk[finished], risk[finished]))
    # Letters: true A C E F F F, predicted A C F E F F.
    assert m["letter_exact"] == pytest.approx(4 / 6) and m["letter_within1"] == 1.0
    # Flagged below 50 points (50 itself is not): rows 2, 4, 5.
    assert (m["recall_at50"], m["precision_at50"], m["flagged_at50"]) == pytest.approx((2 / 3, 2 / 3, 0.5))
    # risk >= -50: rows 2, 3, 4, 5.
    assert (m["recall_tuned"], m["precision_tuned"], m["flagged_tuned"]) == pytest.approx((1.0, 0.75, 4 / 6))
    # The riskiest half (strictly above the median rank): rows 2, 4, 5.
    assert (m["recall_share"], m["precision_share"], m["flagged_share"]) == pytest.approx((2 / 3, 2 / 3, 0.5))


def test_metrics_for_another_target_skip_letters_and_risk():
    m = evaluate.cohort_metrics(_cohort(target="final_best"))
    assert "mae" in m and not {"letter_exact", "auc_at_risk", "recall_share"} & set(m)


def test_auc_and_average_precision_edge_cases():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")                  # no 0/0 on a cohort with one class
        assert np.isnan(evaluate.auc(np.ones(4), np.arange(4.0)))
        assert np.isnan(evaluate.average_precision(np.zeros(4, dtype=bool), np.arange(4.0)))
    assert evaluate.auc(np.array([0, 1, 0]), np.array([0.1, 0.9, 0.2])) == 1.0
    assert evaluate.average_precision(np.array([0, 1, 0]), np.array([0.1, 0.2, 0.9])) == pytest.approx(0.5)


def test_recall_threshold_is_the_largest_cut_reaching_the_target():
    risk, at_risk = np.arange(100.0), np.arange(100) >= 80
    assert evaluate._recall_threshold(risk, at_risk, recall=0.7) == 86.0      # flags 86..99: 14 of 20
    assert np.isnan(evaluate._recall_threshold(risk, np.zeros(100, dtype=bool)))


def test_the_test_cohort_itself_is_refused_for_training():
    with pytest.raises(ValueError, match="earlier cohorts"):
        evaluate._check_split(pd.DataFrame({"year": [2021, 2023]}), 2023)


def test_predictions_are_numbered_from_zero_and_in_cohort_reports_its_training_size(tiny):
    preds = evaluate.run("ridge", tiny.build("pre_midterm"), tiny.targets, scheme="in_cohort", test_years=(2023, 2024))
    assert preds.index.equals(pd.RangeIndex(len(preds)))
    assert (preds["n_train"] == 48).all()                  # 4 of 5 folds of 60 students


def test_tuned_flagging_finds_most_at_risk_students(tiny):
    s = evaluate.summarise(evaluate.run("ridge", tiny.build("pre_midterm"), tiny.targets, test_years=YEARS))
    assert s["recall_tuned"].mean() > 0.5 and s["recall_share"].mean() > 0.5


def test_wins_count_strict_improvements_in_either_direction():
    s = pd.DataFrame({"checkpoint": "early", "year": [2022, 2023, 2024] * 2, "model": ["m"] * 3 + ["ridge"] * 3,
                      "mae": [9.0, 10.0, 12.0, 10.0, 10.0, 11.0], "auc_at_risk": [0.9, 0.8, 0.7, 0.8, 0.8, 0.8]})
    lower = evaluate.wins(s, "m").iloc[0]
    assert (lower["wins"], lower["cohorts"]) == (1, 3)                 # the tie is not a win
    assert evaluate.wins(s, "m", metric="auc_at_risk", lower_is_better=False).iloc[0]["wins"] == 1
