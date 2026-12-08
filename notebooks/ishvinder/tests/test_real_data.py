"""Checks on the real dataset. Skipped when it is not present."""

import numpy as np
import pandas as pd
import pytest

from pipeline import checkpoints, clean, features, homework, targets

from tcs import load, paths

try:
    paths.data_dir()
except FileNotFoundError:
    pytest.skip("tcs_dataset not found (set TCS_DATA_DIR)", allow_module_level=True)


def test_every_event_is_mapped():
    ev = clean.events()
    assert len(ev) == 972_372
    assert ev["action"].notna().all() and ev["category"].notna().all()


def test_target_counts_match_the_proposal():
    t = targets.table()
    assert len(t) == 843 and t["at_risk"].sum() == 127 and t["dropout"].sum() == 65
    assert 2020 not in set(t["year"])
    assert t.loc[t["dropout"], "score"].max() < targets.HURDLE_SCORE


def test_cutoffs_are_ordered_in_every_year():
    c = checkpoints.table()
    assert sorted(c.index) == paths.YEARS
    for a, b in zip(checkpoints.ALL, checkpoints.ALL[1:]):
        assert (c[a] < c[b]).all(), (a, b)


def test_feature_table_covers_the_whole_roster():
    X = features.build("pre_midterm")
    assert len(X) == 945 and not X.isna().any().any()


def test_homework_scores_match_the_grades_file():
    hw = homework.table()
    g = load.grades()
    cols = [c for c in g.columns if c.startswith("homework")]
    pairs = sum(g[[f"homework_{n:02d}_eng", f"homework_{n:02d}_est"]].notna().any(axis=1).sum() for n in range(1, 13))
    assert hw["score"].notna().sum() == pairs
    assert hw.loc[hw["score"].notna(), "known_at"].notna().all()
    assert len(cols) == 24


def test_course_score_is_the_documented_formula_in_2023():
    # 2023 has no bonus and reproduces exactly: 0.4 midterm + 0.4 final + homework sum / 60.
    g = load.grades(2023)
    t = targets.table().query("year == 2023").set_index("actor_id")
    hw = homework.table().query("year == 2023").groupby("actor_id")["score"].sum()
    formula = 0.4 * t["midterm_best"].fillna(0) + 0.4 * t["final_best"].fillna(0) + hw.reindex(t.index).fillna(0) / 60
    have = g.set_index("actor_id")["course_numeric_grade"].dropna()
    assert np.allclose(formula.loc[have.index], have, atol=0.02)


def test_role_filter_keeps_only_that_role():
    assert set(clean.events(role="teacher")["actor_role"]) == {"teacher"}


def test_strict_rule_hides_scores_not_yet_graded_at_the_midterm():
    strict, loose = features.build("pre_midterm"), features.build("pre_midterm", scores_known_at_deadline=True)
    assert strict["hw_known_frac"].mean() < loose["hw_known_frac"].mean()


@pytest.mark.parametrize("checkpoint", ["pre_midterm", "pre_final"])
def test_points_already_earned_never_exceed_the_course_score(checkpoint):
    """Earned points come only from scores visible at the cutoff, so the final score is at least that much.
    0.8 points of slack: 2021-2022 homework points are rounded in the grades file."""
    d = features.build(checkpoint).merge(targets.table(), on=["year", "actor_id"])
    d = d[~d["score_missing"]]
    assert (d["score"] - d["hw_points"] - d["mt_points"] >= -0.8).all()


@pytest.mark.slow
def test_final_notebook_builds_the_same_features_as_the_pipeline():
    """The final notebook keeps its own copy of the feature code; this catches the two drifting apart."""
    import nbformat
    from pipeline import HOME
    cells = [c.source for c in nbformat.read(HOME / "final_code/p2_final.ipynb", as_version=4).cells
             if c.cell_type == "code"]
    upto = next(i for i, src in enumerate(cells) if "FEATURES = {" in src)
    ns = {}
    exec("\n".join(cells[:upto + 1]), ns)
    for cp in checkpoints.ALL:
        pd.testing.assert_frame_equal(ns["FEATURES"][cp], features.build(cp), check_dtype=False, atol=1e-9)
