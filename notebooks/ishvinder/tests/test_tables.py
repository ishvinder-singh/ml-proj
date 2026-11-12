"""Homework table, targets and checkpoints on synthetic data."""

import numpy as np
import pandas as pd

from pipeline import checkpoints, homework, targets


def test_cutoffs_are_ordered_in_every_year(tiny):
    c = pd.DataFrame({n: tiny.cutoffs(n) for n in checkpoints.ALL})
    for a, b in zip(checkpoints.ALL, checkpoints.ALL[1:]):
        assert (c[a] < c[b]).all(), (a, b)


def test_post_midterm_cutoff_follows_the_grading_events(tiny):
    mt_end = tiny.raw.calendar.query("activity_name == 'midterm_attempt_1'").set_index("year")["end_time"]
    lag = (tiny.cutoffs("post_midterm") - mt_end).dt.total_seconds() / 86400
    assert lag.between(3.8, 4.2).all()          # the generator grades the midterm 4 days after it starts


def test_homework_table_has_one_row_per_student_and_homework(tiny):
    hw = tiny.homework
    assert not hw.duplicated(["year", "actor_id", "homework_no"]).any()
    assert len(hw) == len(tiny.raw.grades) * 12


def test_quiz_and_assignment_years_give_the_same_shape(tiny):
    hw = tiny.homework[tiny.homework["score"].notna()]
    by_tool = hw.groupby("tool")
    assert set(by_tool.groups) == {"Quiz", "Assignment"}
    assert hw["submit_logged"].all()
    assert (hw["submitted_at"] < hw["deadline"]).all()
    assert (hw["known_at"] > hw["deadline"]).all()
    assert set(hw.loc[hw["tool"] == "Assignment", "known_rule"]) == {"student_event"}
    assert set(hw.loc[hw["tool"] == "Quiz", "known_rule"]) == {"homework_quantile"}


def test_language_versions_merge_into_one_score(tiny):
    hw = tiny.homework[tiny.homework["score"].notna()]
    assert set(hw["lang"]) == {"eng", "est"}
    g = tiny.raw.grades.set_index(["year", "actor_id"])
    row = hw.iloc[0]
    assert row["score"] == g.loc[(row["year"], row["actor_id"]), f"homework_{row['homework_no']:02d}_{row['lang']}"]


def test_unsubmitted_homework_has_no_score_and_no_known_time(tiny):
    missing = tiny.homework[tiny.homework["score"].isna()]
    assert len(missing) and missing["known_at"].isna().all() and missing["submitted_at"].isna().all()


def test_outcomes(tiny):
    grades = pd.DataFrame({
        "year": 2023, "actor_id": ["S1", "S2", "S3", "S4"],
        "course_numeric_grade": [72.0, 31.0, np.nan, 4.0],
        "course_letter_grade": pd.array(["C", "F", pd.NA, pd.NA], dtype="string"),
        "midterm_attempt_1_eng": [60.0, 20.0, np.nan, np.nan], "midterm_attempt_2_est": [80.0, np.nan, np.nan, np.nan],
        "final_exam_attempt_1_eng": [70.0, 30.0, np.nan, np.nan], "bonus": np.nan,
    })
    t = targets.from_grades(grades)
    assert t["outcome"].tolist() == ["pass", "fail", "no_grade", "no_grade"]
    assert t["at_risk"].tolist() == [False, True, True, True]
    assert t["score"].tolist() == [72.0, 31.0, 0.0, 4.0] and t["score_missing"].tolist() == [False, False, True, False]
    assert t["midterm_1"].iloc[0] == 60 and t["midterm_best"].iloc[0] == 80


def test_a_year_without_grades_has_no_targets():
    grades = pd.DataFrame({"year": [2020, 2021], "actor_id": ["S1", "S2"], "course_numeric_grade": [np.nan, 55.0],
                           "course_letter_grade": pd.array([pd.NA, "E"], dtype="string"), "bonus": np.nan})
    assert targets.from_grades(grades)["year"].tolist() == [2021]


def test_letter_scale():
    assert targets.letter_index([0, 49.9, 50, 59.9, 60, 70, 80, 90, 110]).tolist() == [0, 0, 1, 1, 2, 3, 4, 5, 5]


def _ts(s):
    return pd.Timestamp(s, tz="Europe/Tallinn")


def test_midterm_known_when_nine_in_ten_grading_events_are_done():
    def graded(year, offsets):
        return [{"year": year, "event_name": "Question manually graded", "event_context": "Quiz: Midterm exam",
                 "event_time": MT_END[year] + off} for off in offsets]
    MT_END = {y: _ts(f"{y}-04-10 14:00") for y in (2023, 2024, 2025)}
    hours = [pd.Timedelta(hours=h) for h in range(1, 31)]
    events = pd.DataFrame(
        graded(2023, [pd.Timedelta(0), *hours, pd.Timedelta(days=21), pd.Timedelta(days=21, minutes=1)])
        + graded(2024, hours[:20])                                      # exactly 20: enough to take the quantile
        + graded(2025, hours[:19])                                      # 19: fall back to 14 days
        + [{"year": 2023, "event_name": "Question manually graded", "event_context": "Quiz: Midterm retake",
            "event_time": MT_END[2023] + pd.Timedelta(hours=2)}])
    calendar = pd.DataFrame([{"year": y, "activity_type": t, "start_time": s, "end_time": e}
                             for y, end in MT_END.items()
                             for t, s, e in (("midterm_exam", end - pd.Timedelta(hours=2), end),
                                             ("final_exam", end + pd.Timedelta(days=60), end + pd.Timedelta(days=60)))])
    known = checkpoints.midterm_known_at(events, calendar)
    # 2023: 31 events after the end and within 21 days (1..30 h and 21 days exactly); the 28th is at 28 h.
    assert known[2023] == MT_END[2023] + pd.Timedelta(hours=28)
    assert known[2024] == MT_END[2024] + pd.Timedelta(hours=18)        # 20 events: the 18th
    assert known[2025] == MT_END[2025] + pd.Timedelta(days=14)


def test_end_checkpoint_is_the_day_after_the_course_ends(tiny):
    end = tiny.raw.course_runs.set_index("year")["course_end_date"]
    assert (tiny.cutoffs("end") == (end + pd.Timedelta(days=1)).dt.tz_localize("Europe/Tallinn")).all()


def test_homework_table_by_hand():
    d1, d2 = _ts("2025-03-01 23:59"), _ts("2025-03-08 23:59")
    calendar = pd.DataFrame({"year": 2025, "activity_type": "homework", "activity_name": ["homework_01", "homework_02"],
                             "start_time": pd.NaT, "end_time": [d1, d2]})
    grades = pd.DataFrame({"year": 2025, "actor_id": ["S2", "S1"],
                           "homework_01_eng": [90.0, 80.0], "homework_01_est": [np.nan, 80.0],   # a tie goes to est
                           "homework_02_eng": [np.nan, np.nan], "homework_02_est": [np.nan, 0.0]})
    ctx = "Assignment: Homework assignment 1 (English version)"
    events = pd.DataFrame([
        {"actor_id": "S1", "actor_role": "student", "event_name": "A submission has been submitted.",
         "event_time": d1 - pd.Timedelta(hours=2), "affected_actor_id": None},
        {"actor_id": "T", "actor_role": "teacher", "event_name": "The submission has been graded.",
         "event_time": d1 + pd.Timedelta(days=45), "affected_actor_id": "S1"},       # last moment of the window
        {"actor_id": "T", "actor_role": "teacher", "event_name": "The submission has been graded.",
         "event_time": d1 + pd.Timedelta(days=3), "affected_actor_id": "S2"},
    ]).assign(year=2025, homework_no=1.0, event_context=ctx)
    hw = homework.build(events, grades, calendar)
    assert hw.index.equals(pd.RangeIndex(4))
    assert hw[["actor_id", "homework_no"]].values.tolist() == [["S1", 1], ["S1", 2], ["S2", 1], ["S2", 2]]
    assert hw["lang"].tolist()[:3] == ["est", "est", "eng"] and pd.isna(hw["lang"].iloc[3])
    assert hw["score_norm"].tolist()[:3] == [0.8, 0.0, 0.9] and np.isnan(hw["score_norm"].iloc[3])
    assert hw["n_submits"].tolist() == [1, 0, 0, 0]
    assert hw["submitted_at"].tolist()[:3] == [d1 - pd.Timedelta(hours=2), d2, d1]      # no event: the deadline
    assert hw["submit_logged"].tolist() == [True, False, False, False]
    assert hw["known_at"].tolist()[:3] == [d1 + pd.Timedelta(days=45), d2, d1 + pd.Timedelta(days=3)]
    assert hw["known_rule"].tolist()[:3] == ["student_event", "deadline", "student_event"]
    assert hw["tool"].tolist()[0] == "Assignment"
