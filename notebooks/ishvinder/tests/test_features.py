"""The feature table at a checkpoint must depend only on what happened before the cutoff."""

import numpy as np
import pandas as pd
import pytest

from pipeline import features

CHECKPOINTS = ["early", "pre_midterm", "post_midterm", "pre_final"]


def assert_same(a, b):
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-12)


@pytest.mark.parametrize("checkpoint", CHECKPOINTS)
def test_one_complete_row_per_enrolled_student(tiny, checkpoint):
    X = tiny.build(checkpoint)
    roster = tiny.raw.grades[["year", "actor_id"]]
    assert len(X) == len(roster) and not X.duplicated(["year", "actor_id"]).any()
    assert not X.isna().any().any()
    assert np.isfinite(X.drop(columns=["year", "actor_id"]).to_numpy(dtype=float)).all()


@pytest.mark.parametrize("checkpoint", CHECKPOINTS)
def test_events_after_the_cutoff_change_nothing(tiny, checkpoint):
    cut = tiny.cutoffs(checkpoint)
    before = tiny.build(checkpoint)
    ev = tiny.events
    kept = ev[ev["event_time"] <= ev["year"].map(cut)]
    assert len(kept) < len(ev)
    assert_same(before, tiny.build(checkpoint, events=kept))

    # A planted event one minute after the cutoff, for every student.
    planted = ev.groupby(["year", "actor_id"], as_index=False).head(1).copy()
    planted["event_time"] = planted["year"].map(cut) + pd.Timedelta(minutes=1)
    assert_same(before, tiny.build(checkpoint, events=pd.concat([ev, planted])))


# Not pre_final: the generator has every homework due and graded before the final exam.
@pytest.mark.parametrize("checkpoint", CHECKPOINTS[:3])
def test_scores_and_submissions_after_the_cutoff_change_nothing(tiny, checkpoint):
    cut = tiny.cutoffs(checkpoint)
    before = tiny.build(checkpoint)
    hw = tiny.homework.copy()
    c = hw["year"].map(cut)
    # A score graded after the cutoff: its value must not matter.
    late_grade = hw["known_at"] > c
    hw.loc[late_grade, "score"] = 0.0
    hw.loc[late_grade, "score_norm"] = 0.0
    # A homework due after the cutoff: nothing about it may matter.
    not_due = hw["deadline"] > c
    assert (late_grade | not_due).any()
    hw.loc[not_due, ["score", "score_norm"]] = 130.0
    hw.loc[not_due, "submitted_at"] = pd.NaT
    assert_same(before, tiny.build(checkpoint, hw_table=hw))


def test_midterm_score_appears_only_once_it_is_known(tiny):
    assert not [c for c in tiny.build("pre_midterm").columns if c.startswith("mt_")]
    post = tiny.build("post_midterm")
    assert {"mt_score", "mt_taken"} <= set(post.columns)
    T = tiny.targets.merge(post, on=["year", "actor_id"])
    assert np.allclose(T["mt_score"], T["midterm_1"].fillna(0) / 100)


def test_exam_and_noise_events_are_ignored(tiny):
    ev = tiny.events
    extra = ev[ev["countable"]].head(500).assign(countable=False, is_exam=True)
    assert_same(tiny.build("pre_final"), tiny.build("pre_final", events=pd.concat([ev, extra])))


def test_student_with_no_events_gets_zero_activity(tiny):
    X = tiny.build("pre_final", events=tiny.events[tiny.events["actor_id"] != tiny.raw.grades["actor_id"].iloc[0]])
    row = X[X["actor_id"] == tiny.raw.grades["actor_id"].iloc[0]].iloc[0]
    assert row["act_n_events"] == 0 and row["act_active_days"] == 0
    assert row["act_days_since_last"] > 100          # never seen: days since the course began


def test_prior_attempts_count_only_earlier_cohorts(tiny):
    roster = tiny.raw.grades[["year", "actor_id"]]
    repeat = roster[roster["year"] == 2021].head(3).assign(year=2023)
    X = features.build_at(tiny.cutoffs("early"), tiny.events, tiny.homework, pd.concat([roster, repeat]),
                          tiny.raw.course_runs)
    ids = repeat["actor_id"]
    assert (X[X["actor_id"].isin(ids) & (X["year"] == 2021)]["ctx_prior_attempts"] == 0).all()
    assert (X[X["actor_id"].isin(ids) & (X["year"] == 2023)]["ctx_prior_attempts"] == 1).all()


def test_feature_sets_partition_the_columns(tiny):
    X = tiny.build("post_midterm")
    act, hw, both = (features.columns(X, s) for s in ("activity", "homework", "combined"))
    assert not set(act) & set(hw)
    assert set(act) | set(hw) <= set(both)
    assert "year" not in both and "actor_id" not in both
