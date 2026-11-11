"""Checks that run against the real dataset. Skipped when the dataset is not present."""

import pytest

from tcs import load, paths

try:
    paths.data_dir()
except FileNotFoundError:
    pytest.skip("tcs_dataset not found (set TCS_DATA_DIR)", allow_module_level=True)


def test_dataset_matches_manifest():
    assert load.check_dataset()["ok"].all()


def test_events_all_years_concat():
    e = load.events(columns=["event_time", "actor_id"])
    assert sorted(e["year"].unique()) == paths.YEARS
    assert str(e["event_time"].dt.tz) == paths.TZ


def test_role_filter():
    s = load.events(2025, role="student")
    t = load.events(2025, role="teacher")
    assert s["actor_id"].str.startswith("S").all()
    assert (t["actor_id"] == "T").all()
    assert len(s) + len(t) == len(load.events(2025))


def test_events_inside_course_run():
    runs = load.course_runs().set_index("year")
    e = load.events(columns=["event_time"])
    day = e["event_time"].dt.tz_localize(None).dt.normalize()
    start = e["year"].map(runs["course_start_date"])
    end = e["year"].map(runs["course_end_date"])
    assert day.between(start, end).all()


def test_grades_2020_empty():
    g = load.grades(2020)
    assert len(g) > 0 and g["course_numeric_grade"].isna().all()


def test_calendar_times_parsed():
    c = load.calendar()
    assert c["end_time"].notna().all()
    assert c.loc[c["activity_type"] == "homework", "start_time"].isna().all()


def test_unknown_year_rejected():
    with pytest.raises(ValueError):
        load.events(2018)


def test_role_filter_without_actor_column():
    s = load.events(2025, role="student", columns=["event_time"])
    assert list(s.columns) == ["year", "event_time", "actor_role"]
    assert (s["actor_role"] == "student").all()
