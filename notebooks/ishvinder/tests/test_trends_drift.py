"""Question 1 tests across periods; question 3 homework-exam link and feature correlations."""

import numpy as np
import pandas as pd
import pytest

from pipeline import drift, trends


def test_period_tests_find_a_planted_shift_and_correct_for_multiple_tests():
    rng = np.random.default_rng(0)
    t = pd.concat([pd.DataFrame({"year": year, "period": period,
                                 "shifted": rng.normal(2.0 if period == "hybrid" else 0.0, 1, 60),
                                 "same": rng.normal(0, 1, 60)})
                   for year, period in trends.PERIODS.items()])
    out = trends.period_tests(t, measures=("shifted", "same"))
    omnibus = out[out["test"] == "kruskal_wallis"].set_index("measure")
    assert omnibus.at["shifted", "significant"] and not omnibus.at["same", "significant"]
    pair = out[(out["measure"] == "shifted") & (out["a"] == "pre_covid") & (out["b"] == "hybrid")].iloc[0]
    assert pair["effect"] < -0.5                     # hybrid is higher: negative when the first period is lower
    assert (out["p_holm"] >= out["p"]).all()
    assert len(out) == 2 * (1 + 6)                   # per measure: one omnibus test, six pairs of periods


def test_homework_tracks_the_exam_in_every_synthetic_year(tiny):
    d = trends.homework_exam_link(tiny.homework, tiny.targets, n_boot=200)
    assert d["year"].tolist() == [2021, 2022, 2023, 2024]
    assert (d["spearman"] > 0.3).all()               # the generator drives both by ability
    assert ((d["spearman_lo"] <= d["spearman"]) & (d["spearman"] <= d["spearman_hi"])).all()
    assert (d["sat_final"] <= d["students"]).all()


def test_correlations_per_year_skip_constant_features(tiny):
    T = tiny.targets
    X = tiny.build("post_midterm").merge(T[["year", "actor_id", "score"]]).rename(columns={"score": "hw_planted"})
    X["act_constant"] = 1.0
    c = drift.correlations(X, T)
    planted = c[c["feature"] == "hw_planted"]
    assert planted["year"].tolist() == [2021, 2022, 2023, 2024] and np.allclose(planted["spearman"], 1)
    assert "act_constant" not in set(c["feature"])


def test_effect_sizes_match_their_definitions():
    from scipy import stats
    t = pd.DataFrame({"period": ["pre_covid"] * 3 + ["hybrid"] * 3, "x": [7.0, 8, 9, 1, 2, 3]})
    out = trends.period_tests(t, measures=("x",)).set_index("test")
    assert out.at["mann_whitney", "effect"] == 1.0          # every pre-COVID value above every hybrid one
    h = stats.kruskal([7, 8, 9], [1, 2, 3])[0]
    assert out.at["kruskal_wallis", "effect"] == pytest.approx((h - 2 + 1) / (6 - 2))   # epsilon squared, two periods


@pytest.mark.filterwarnings("ignore:An input array is constant")   # 4 students: some resamples tie
def test_homework_exam_link_by_hand():
    hw = pd.DataFrame({"year": 2023, "actor_id": np.repeat(["S1", "S2", "S3", "S4", "S5"], 2),
                       "score": [90, 90, 80, 80, 70, 70, 60, np.nan, np.nan, np.nan]})
    T = pd.DataFrame({"year": 2023, "actor_id": ["S1", "S2", "S3", "S4", "S5"],
                      "final_best": [85, 75, 65, 50, np.nan], "midterm_1": [80, 70, 60, 50, np.nan]})
    r = trends.homework_exam_link(hw, T, n_boot=300).iloc[0]
    assert (r["students"], r["sat_final"]) == (5, 4)
    assert r["hw_submitted_share"] == pytest.approx(0.7) and r["hw_mean_submitted"] == 75
    assert r["hw_share_90_plus"] == 0.25                   # 90 counts
    assert r["spearman"] == pytest.approx(1.0) and r["slope"] == pytest.approx(1.15)
    assert r["slope_lo"] <= 1.15 <= r["slope_hi"] and r["final_mean"] == 68.75 and r["midterm_mean"] == 65


def test_offset_decomposition_against_the_in_cohort_ceiling():
    preds = pd.DataFrame({"year": 2023, "y_true": [50.0, 60.0, 70.0], "pred": [60.0, 72.0, 78.0]})
    ceiling = preds.assign(pred=[52.0, 58.0, 71.0])
    d = drift.decompose(preds, ceiling).iloc[0]
    assert d["mae_in_cohort"] == pytest.approx(5 / 3)
    assert d["offset_share"] == pytest.approx(1 - (4 / 3) / 10)
    assert (d["true_mean"], d["pred_mean"]) == (60.0, 70.0)
