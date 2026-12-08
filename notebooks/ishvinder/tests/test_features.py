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
    pre = tiny.build("pre_midterm")
    assert [c for c in pre.columns if c.startswith("mt_")] == ["mt_points"] and (pre["mt_points"] == 0).all()
    post = tiny.build("post_midterm")
    assert {"mt_score", "mt_taken"} <= set(post.columns)
    T = tiny.targets.merge(post, on=["year", "actor_id"])
    assert np.allclose(T["mt_score"], T["midterm_1"].fillna(0) / 100)
    assert np.allclose(T["mt_points"], 0.4 * T["midterm_1"].fillna(0))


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


# ---------------------------------------------------------------- every feature, computed by hand

def _t(s):
    return pd.Timestamp(s, tz="Europe/Tallinn")


CUT = _t("2025-02-23 12:00")         # a Sunday noon, 20.5 days after the course start: 3 weeks in the scaling


def _event(actor, time, day, category, action, context, lang=None, to_deadline=np.nan, countable=True):
    return {"year": 2025, "actor_id": actor, "event_time": _t(time), "course_day": day, "course_week": day // 7,
            "category": category, "action": action, "event_context": context, "lang": lang,
            "hours_to_deadline": to_deadline, "countable": countable}


EVENTS = pd.DataFrame([
    _event("S1", "2025-02-03 10:00", 0, "notes", "view", "URL: notes", lang="eng"),
    _event("S1", "2025-02-03 10:30", 0, "homework", "work", "Quiz: HW 1", lang="est", to_deadline=10.0),  # 30 min: same session
    _event("S1", "2025-02-03 11:01", 0, "forum", "post", "Forum: General"),                              # 31 min: new session
    _event("S1", "2025-02-08 03:00", 5, "grade_view", "grade_view", "Course: TCS"),                     # Saturday, night
    _event("S1", "2025-02-09 12:00", 6, "slides", "view", "File: slides"),                              # exactly 14 days before
    _event("S1", "2025-02-17 12:00", 14, "homework", "feedback_view", "Quiz: HW 1", lang="est", to_deadline=4.0),
    _event("S1", "2025-02-23 12:00", 20, "course_page", "view", "Course: TCS"),                         # at the cutoff: counts
    _event("S1", "2025-02-23 12:01", 20, "course_page", "view", "Course: TCS"),                         # after it: does not
    _event("S1", "2025-02-05 10:00", 2, "exam_prep", "view", "Quiz: exam", countable=False),
    _event("S2", "2025-02-10 06:00", 7, "recording", "watch_recording", "BigBlueButton: video", lang="eng"),
])


def _hw(actor, n, deadline, submitted=None, known=None, score=np.nan, logged=True):
    ts = lambda s: _t(s) if s else pd.NaT  # noqa: E731
    return {"year": 2025, "actor_id": actor, "homework_no": n, "deadline": ts(deadline), "submitted_at": ts(submitted),
            "known_at": ts(known), "score_norm": score, "submit_logged": logged and submitted is not None}


HOMEWORK = pd.DataFrame([
    _hw("S1", 1, "2025-02-09 23:59", "2025-02-09 20:59", "2025-02-12", 0.9),    # 3 h early: not last-minute
    _hw("S1", 2, "2025-02-16 23:59", "2025-02-16 23:00", "2025-02-20", 0.8),
    _hw("S1", 3, "2025-02-23 12:00", "2025-02-23 12:00", "2025-02-23 12:00", 0.6),   # due, handed in, graded at the cutoff
    _hw("S1", 4, "2025-02-23 13:00", "2025-02-20", "2025-02-21", 1.3),               # not due yet
    _hw("S2", 1, "2025-02-09 23:59", "2025-02-06 23:59", "2025-02-25", 0.7),          # handed in, graded after the cutoff
    _hw("S2", 2, "2025-02-16 23:59"),
    _hw("S2", 3, "2025-02-23 12:00"),
    *[_hw("S3", n, d) for n, d in ((1, "2025-02-09 23:59"), (2, "2025-02-16 23:59"), (3, "2025-02-23 12:00"))],
])

ROSTER = pd.DataFrame({"year": 2025, "actor_id": ["S3", "S1", "S4", "S2"]})      # S4: no events, no homework rows
RUNS = pd.DataFrame({"year": [2025], "course_start_date": [pd.Timestamp("2025-02-03")]})
MIDTERM = pd.DataFrame({"year": 2025, "actor_id": ["S1", "S2"], "midterm_1": [80.0, np.nan]})

NEVER = {"act_days_since_last": 20.5, "act_first_day": 20.5}
EXPECTED = {
    "S1": {"act_n_events": 7, "act_n_notes": 1, "act_n_homework": 2, "act_n_slides": 1, "act_n_forum": 1,
           "act_n_grade_view": 1, "act_n_course_page": 1, "act_n_recording": 0, "act_n_feedback_view": 1,
           "act_n_forum_post": 1, "act_n_contexts": 5, "act_active_days": 5, "act_active_weeks": 2, "act_sessions": 6,
           "act_days_since_last": 0.0, "act_recent_share": 3 / 7, "act_first_day": 0, "act_night_share": 1 / 7,
           "act_weekend_share": 3 / 7, "act_hw_lead_median_h": 7.0, "act_weekly_cv": np.sqrt(38 / 9) / (7 / 3),
           "act_active_weeks_frac": 2 / 3, "act_events_per_active_day": 1.4,
           "hw_sub_frac": 1.0, "hw_known_frac": 1.0, "hw_lead_median_h": 59 / 60, "hw_last_minute_frac": 2 / 3,
           "hw_score_mean": 0.7 + 0.2 / 3, "hw_score_mean_submitted": 0.7 + 0.2 / 3, "hw_score_last": 0.6,
           "hw_score_min": 0.6, "hw_score_trend": -0.15, "hw_sub_last2": 1.0, "hw_missed_streak": 0,
           "hw_any_submitted": 1.0, "mt_taken": 1.0, "mt_score": 0.8, "ctx_prior_attempts": 0, "ctx_lang_est": 2 / 3},
    "S2": {"act_n_events": 1, "act_n_recording": 1, "act_n_homework": 0, "act_active_days": 1, "act_active_weeks": 1,
           "act_sessions": 1, "act_days_since_last": 13.25, "act_recent_share": 1.0, "act_first_day": 7,
           "act_night_share": 0.0, "act_weekend_share": 0.0, "act_hw_lead_median_h": 0.0, "act_weekly_cv": np.sqrt(2),
           "act_active_weeks_frac": 1 / 3, "act_events_per_active_day": 1.0,
           "hw_sub_frac": 1 / 3, "hw_known_frac": 2 / 3, "hw_lead_median_h": 72.0, "hw_last_minute_frac": 0.0,
           "hw_score_mean": 0.0, "hw_score_mean_submitted": 0.0, "hw_score_last": 0.0, "hw_score_trend": 0.0,
           "hw_sub_last2": 0.0, "hw_missed_streak": 2, "hw_any_submitted": 1.0, "mt_taken": 0.0, "mt_score": 0.0,
           "ctx_lang_est": 0.0},
    "S3": {"act_n_events": 0, "act_recent_share": 0.0, "act_weekly_cv": 0.0, "act_active_weeks_frac": 0.0,
           "act_events_per_active_day": 0.0, **NEVER, "hw_sub_frac": 0.0, "hw_known_frac": 1.0, "hw_lead_median_h": 0.0,
           "hw_score_mean": 0.0, "hw_score_trend": 0.0, "hw_missed_streak": 3, "hw_any_submitted": 0.0,
           "ctx_lang_est": 0.5},
    "S4": {"act_n_events": 0, **NEVER, "hw_sub_frac": 0.0, "hw_known_frac": 0.0, "hw_missed_streak": 0,
           "hw_any_submitted": 0.0, "hw_score_mean": 0.0, "mt_taken": 0.0, "ctx_lang_est": 0.5},
}


def test_every_feature_matches_a_hand_count():
    X = features.build_at(pd.Series({2025: CUT}), EVENTS, HOMEWORK, ROSTER, RUNS, midterm=MIDTERM,
                          midterm_known=pd.Series({2025: _t("2025-02-20")}))
    assert X.index.equals(pd.RangeIndex(4)) and X["actor_id"].tolist() == ["S1", "S2", "S3", "S4"]
    assert not {"index", "level_0"} & set(X.columns)
    rows = X.set_index("actor_id")
    for actor, expected in EXPECTED.items():
        got = rows.loc[actor, list(expected)].astype(float).to_dict()
        assert got == pytest.approx(expected, abs=1e-9), actor


def test_midterm_columns_need_both_scores_and_the_time_they_were_known():
    X = features.build_at(pd.Series({2025: CUT}), EVENTS, HOMEWORK, ROSTER, RUNS, midterm=MIDTERM)
    assert [c for c in X.columns if c.startswith("mt_")] == ["mt_points"] and (X["mt_points"] == 0).all()


def test_homework_with_no_submit_event_counts_as_handed_in_once_its_score_shows():
    hw = pd.DataFrame([_hw("S1", 1, "2025-02-09 23:59", "2025-02-09 23:59", "2025-02-25", 0.7, logged=False)])
    before = features.as_of(pd.Series({2025: CUT}), EVENTS, hw).homework
    after = features.as_of(pd.Series({2025: _t("2025-02-26")}), EVENTS, hw).homework
    assert before[["submitted", "score"]].values.tolist() == [[False, 0.0]]
    assert after[["submitted", "score"]].values.tolist() == [[True, 0.7]]
