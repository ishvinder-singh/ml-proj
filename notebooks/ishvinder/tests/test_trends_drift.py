"""Question 1 tests across periods; question 3 homework-exam link and feature correlations."""

import numpy as np
import pandas as pd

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
