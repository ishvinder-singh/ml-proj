import pandas as pd
import pytest

from pipeline import clean

RUNS = pd.DataFrame({"year": [2025], "course_start_date": [pd.Timestamp("2025-02-10")]})
CAL = pd.DataFrame({
    "year": [2025], "activity_type": ["homework"], "activity_name": ["homework_03"],
    "start_time": [pd.NaT], "end_time": [pd.Timestamp("2025-04-01 23:59", tz="Europe/Tallinn")],
})
ACTIONS = pd.DataFrame({
    "component": ["Quiz", "Quiz", "BigBlueButton", "BigBlueButtonBN", "System"],
    "event_name": ["Quiz attempt viewed", "Quiz attempt updated", "BigBlueButton session joined",
                   "BigBlueButtonBN meeting joined", "Course viewed"],
    "action": ["work", "system", "join_live", "join_live", "view"],
})


def events(rows):
    df = pd.DataFrame(rows, columns=["event_time", "event_context", "component", "event_name"])
    df["event_time"] = pd.to_datetime(df["event_time"]).dt.tz_localize("Europe/Tallinn")
    return df.assign(year=2025, actor_id="S1", actor_role="student")


def annotate(rows):
    return clean.annotate(events(rows), CAL, RUNS, ACTIONS)


def test_course_week_is_not_shifted_by_the_clock_change():
    # Clocks go forward on 30 March 2025. Monday 31 March 00:30 is the first hour of week 7.
    ev = annotate([("2025-03-30 23:30", "Course: TCS", "System", "Course viewed"),
                   ("2025-03-31 00:30", "Course: TCS", "System", "Course viewed")])
    assert ev["course_week"].tolist() == [6, 7]


def test_hours_to_deadline_is_positive_before_the_deadline():
    ctx = "Quiz: Homework assignment 3 (Estonian version)"
    ev = annotate([("2025-04-01 21:59", ctx, "Quiz", "Quiz attempt viewed"),
                   ("2025-04-02 01:59", ctx, "Quiz", "Quiz attempt viewed")])
    assert ev["hours_to_deadline"].round(6).tolist() == [2.0, -2.0]
    assert ev["homework_no"].tolist() == [3, 3]
    assert ev["lang"].tolist() == ["est", "est"]


def test_unmapped_event_raises():
    with pytest.raises(ValueError, match="event_actions.csv"):
        annotate([("2025-03-01 10:00", "Course: TCS", "System", "Brand new event")])


def test_duplicate_row_in_the_action_map_raises():
    twice = pd.concat([ACTIONS, ACTIONS.iloc[[0]].assign(action="view")])
    with pytest.raises(ValueError, match="Quiz attempt viewed"):
        clean.annotate(events([("2025-03-01 10:00", "Course: TCS", "Quiz", "Quiz attempt viewed")]), CAL, RUNS, twice)


def test_renamed_bigbluebutton_maps_to_the_same_category():
    ev = annotate([("2025-03-01 10:00", "BigBlueButton: Lecture on Friday, March 7, 12:15", "BigBlueButton", "BigBlueButton session joined"),
                   ("2025-03-01 10:00", "BigBlueButtonBN: Lecture on Friday, March 7, 12:15", "BigBlueButtonBN", "BigBlueButtonBN meeting joined")])
    assert ev["category"].nunique() == 1 and ev["action"].nunique() == 1


def test_exam_and_autosave_events_are_not_countable():
    ev = annotate([("2025-04-11 12:30", "Quiz: Midterm exam 11.04 (English version)", "Quiz", "Quiz attempt viewed"),
                   ("2025-03-01 10:00", "Quiz: Homework assignment 3 (English version)", "Quiz", "Quiz attempt updated"),
                   ("2025-03-01 10:00", "Quiz: Homework assignment 3 (English version)", "Quiz", "Quiz attempt viewed")])
    assert ev["is_exam"].tolist() == [True, False, False]
    assert ev["countable"].tolist() == [False, False, True]


@pytest.mark.parametrize("context, resource", [
    ("Quiz: Sample of the midterm (English version)", "exam_prep"),
    ("Assignment: Retake of the final exam 13.06 (Estonian version)", "exam"),
    ("File: Midterm exam 14 April 2023 (Estonian)", "exam_prep"),
    ("File: Sample solutions", "solutions"),
    ("URL: Lecture and tutorial notes (in Estonian)", "notes"),
    ("BigBlueButton: Video of Tutorial 4 (English group)", "recording"),
    ("BigBlueButton: Midterm exam helpline", "live_session"),
    (None, "other"),
])
def test_resource_rules(context, resource):
    assert clean.resource_of(context) == resource
