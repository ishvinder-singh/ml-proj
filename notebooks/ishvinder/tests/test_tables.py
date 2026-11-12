"""Homework table, targets and checkpoints on synthetic data."""

import numpy as np
import pandas as pd

from pipeline import checkpoints, targets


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
