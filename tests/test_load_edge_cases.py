"""Edge cases in the loaders, run against a small fake dataset (no real data needed)."""

import warnings

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tcs import load, paths
from tcs.load import DataQualityWarning

TZ = paths.TZ
EVENT_SCHEMA = pa.schema([
    ("course_run_id", pa.string()), ("event_id", pa.string()),
    ("event_time", pa.timestamp("us", tz=TZ)), ("actor_id", pa.string()),
    ("affected_actor_id", pa.string()), ("event_context", pa.string()),
    ("component", pa.string()), ("event_name", pa.string()), ("origin", pa.string()),
])
GRADE_COLS = (["course_run_id", "actor_id"]
              + [f"homework_{i:02d}_{l}" for i in range(1, 13) for l in ("eng", "est")]
              + ["bonus", "course_numeric_grade", "course_letter_grade"])


def _events(year, n=4, **overrides):
    t = pd.Timestamp(f"{year}-03-01 10:00", tz=TZ)
    cols = {
        "course_run_id": [f"TCS_{year}"] * n,
        "event_id": [f"E_{year}_{i:06d}" for i in range(1, n + 1)],
        "event_time": [t + pd.Timedelta(minutes=i) for i in range(n)],
        "actor_id": ["T", "Sabc123", "Sdef456", "Sabc123"][:n],
        "affected_actor_id": [None, None, "Sabc123", None][:n],
        "event_context": ["Course: TCS"] * n,
        "component": ["System"] * n,
        "event_name": ["Course viewed"] * n,
        "origin": ["web"] * n,
    }
    cols.update(overrides)
    return cols


def _write_events(root, year, cols, schema=EVENT_SCHEMA):
    pq.write_table(pa.table(cols, schema=schema), root / "data" / str(year) / "events.parquet")


def _grades(year, rows):
    df = pd.DataFrame(rows, columns=GRADE_COLS)
    df["course_run_id"] = df["course_run_id"].fillna(f"TCS_{year}")
    return df


@pytest.fixture
def ds(tmp_path, monkeypatch):
    """Clean fake dataset for 2024 and 2025. Tests overwrite single files to plant problems."""
    root = tmp_path / "tcs_dataset"
    for y in (2024, 2025):
        (root / "data" / str(y)).mkdir(parents=True)
        _write_events(root, y, _events(y))
        _grades(y, [[None, "Sabc123", 100, None] + [None] * 22 + [1, 95.5, "A"],
                    [None, "Sdef456", None, 50.5] + [None] * 22 + [None, 40, "F"]]
                ).to_csv(root / "data" / str(y) / "grades.csv", index=False)
        pd.DataFrame({
            "course_run_id": [f"TCS_{y}"] * 2,
            "activity_type": ["lecture", "homework"],
            "activity_name": ["lecture_01", "homework_01"],
            "start_time": [f"{y}-02-16T12:15:00+02:00", None],
            "end_time": [f"{y}-02-16T14:00:00+02:00", f"{y}-04-01T23:59:00+03:00"],
        }).to_csv(root / "data" / str(y) / "calendar.csv", index=False)
    pd.DataFrame({
        "course_run_id": ["TCS_2024", "TCS_2025"],
        "course_start_date": ["2024-02-12", "2025-02-10"],
        "course_end_date": ["2024-06-30", "2025-06-29"],
        "delivery_mode": ["hybrid", "in_person"],
        "student_count": [2, 2], "teacher_count": [1, 1], "homework_count": [12, 11],
        "grade_data_status": ["available", "available"], "notes": ["", "x"],
    }).to_csv(root / "data" / "course_runs.csv", index=False)
    manifest = [{"path": f"data/{y}/{f}", "file_type": f.split(".")[1], "row_count": n}
                for y in (2024, 2025) for f, n in
                [("events.parquet", 4), ("grades.csv", 2), ("calendar.csv", 2)]]
    manifest.append({"path": "README.md", "file_type": "markdown", "row_count": None})
    pd.DataFrame(manifest).to_csv(root / "manifest.csv", index=False)
    monkeypatch.setenv("TCS_DATA_DIR", str(root))
    return root


def _messages(record):
    return " | ".join(str(w.message) for w in record if issubclass(w.category, DataQualityWarning))


# ---------------------------------------------------------------- clean data

def test_clean_data_gives_no_warnings(ds):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        e = load.events([2024, 2025])
        g = load.grades([2024, 2025])
        c = load.calendar([2024, 2025])
        load.course_runs()
        load.check_dataset()
    assert len(e) == 8 and str(e["event_time"].dt.tz) == TZ
    assert e["affected_actor_id"].isna().sum() == 6           # optional column, no warning
    assert g["homework_01_est"].isna().sum() == 2 and g.dtypes["bonus"] == "float64"
    assert c.loc[c["activity_type"] == "homework", "start_time"].isna().all()


# ---------------------------------------------------------------- arguments

@pytest.mark.parametrize("years, expected", [
    (np.int64(2024), [2024]), ("2025", [2025]), ([2025, 2024, 2024], [2024, 2025]),
    (np.array([2024]), [2024]), (2024.0, [2024]), (range(2024, 2026), [2024, 2025]),
])
def test_year_argument_forms(ds, years, expected):
    assert sorted(load.events(years)["year"].unique()) == expected


@pytest.mark.parametrize("years, exc", [
    ([], ValueError), (2018, ValueError), (True, TypeError), (2024.5, TypeError),
    ([2024, None], TypeError), ("twenty", TypeError), ([np.nan], TypeError),
])
def test_bad_year_argument(ds, years, exc):
    with pytest.raises(exc):
        load.events(years)


def test_role_argument(ds):
    assert (load.events(2024, role=" Student ")["actor_role"] == "student").all()
    with pytest.raises(ValueError, match="role"):
        load.events(2024, role="students")      # typo used to silently return everything
    with pytest.raises(ValueError):
        load.events(2024, role=None)


def test_columns_argument(ds):
    e = load.events(2024, columns="event_time")
    assert list(e.columns) == ["year", "event_time", "actor_role"]
    e = load.events(2024, columns=["event_name", "year", "event_name", "actor_role", "actor_id"])
    assert list(e.columns) == ["year", "event_name", "actor_id", "actor_role"]
    with pytest.raises(ValueError, match="Unknown event column"):
        load.events(2024, columns=["event_tim"])
    with pytest.raises(TypeError):
        load.events(2024, columns=[1])


def test_missing_file_names_the_year(ds):
    (ds / "data" / "2025" / "events.parquet").unlink()
    with pytest.raises(FileNotFoundError, match="2025"):
        load.events([2024, 2025])


def test_corrupt_parquet_raises_clear_error(ds):
    (ds / "data" / "2024" / "events.parquet").write_bytes(b"not parquet")
    with pytest.raises(OSError, match="Could not read"):
        load.events(2024)


def test_empty_csv_raises_clear_error(ds):
    (ds / "data" / "2024" / "grades.csv").write_text("")
    with pytest.raises(ValueError, match="empty"):
        load.grades(2024)


# ---------------------------------------------------------------- events

def test_events_blank_and_unknown_actor(ds):
    _write_events(ds, 2024, _events(2024, actor_id=["T", "  ", "X999", " Sabc123 "],
                                    event_name=["Course viewed", "", "Course viewed", "Course viewed"]))
    with pytest.warns(DataQualityWarning) as rec:
        e = load.events(2024)
    msg = _messages(rec)
    assert "blank value(s) in 'actor_id'" in msg and "neither 'T' nor 'S...'" in msg
    assert e["actor_id"].tolist()[3] == "Sabc123"               # whitespace stripped
    assert e["actor_id"].isna().sum() == 1 and e["event_name"].isna().sum() == 1
    assert e["actor_role"].isna().sum() == 2                    # blank and "X999"
    with pytest.warns(DataQualityWarning):
        s, t, a = (load.events(2024, role=r) for r in ("student", "teacher", "all"))
    assert len(s) == 1 and len(t) == 1 and len(a) == 4          # unknowns only in "all"


def test_events_naive_timestamps_are_localized(ds):
    cols = _events(2024)
    cols["event_time"] = [pd.Timestamp("2024-03-01 10:00"), pd.Timestamp("2024-07-01 10:00"), None, None]
    schema = EVENT_SCHEMA.set(2, pa.field("event_time", pa.timestamp("us")))
    _write_events(ds, 2024, cols, schema)
    with pytest.warns(DataQualityWarning) as rec:
        e = load.events(2024)
    assert "no timezone" in _messages(rec) and "required column 'event_time'" in _messages(rec)
    assert str(e["event_time"].dt.tz) == TZ
    assert e["event_time"].iloc[0] == pd.Timestamp("2024-03-01 10:00", tz=TZ)
    assert e["event_time"].iloc[1].utcoffset() == pd.Timedelta(hours=3)  # summer time
    assert e["event_time"].isna().sum() == 2


def test_events_column_missing_in_one_year(ds):
    cols = _events(2025)
    del cols["origin"]
    _write_events(ds, 2025, cols, EVENT_SCHEMA.remove(8))
    with pytest.warns(DataQualityWarning, match="origin"):
        e = load.events([2024, 2025])
    assert e.loc[e["year"] == 2025, "origin"].isna().all()
    assert e.loc[e["year"] == 2024, "origin"].notna().all()


def test_events_wrong_course_run_id(ds):
    _write_events(ds, 2024, _events(2024, course_run_id=["TCS_2023"] * 4))
    with pytest.warns(DataQualityWarning, match="TCS_2024"):
        load.events(2024)


# ---------------------------------------------------------------- grades

def test_grades_bad_values_become_nan(ds):
    rows = [
        [None, "Sabc123", "12,5", "abc"] + [None] * 22 + [5, 95, "a"],
        [None, "Sdef456", -3, 200] + [None] * 22 + [2, "121", "Z"],
        [None, " ", "  ", np.inf] + [None] * 22 + [None, None, None],
        [None, "Sdef456", 10, 20] + [None] * 22 + [None, 50, "E"],
    ]
    _grades(2024, rows).to_csv(ds / "data" / "2024" / "grades.csv", index=False)
    with pytest.warns(DataQualityWarning) as rec:
        g = load.grades(2024)
    msg = _messages(rec)
    for expected in ("non-numeric", "outside 0-130", "outside 0-3", "outside 0-120",
                     "unknown letter grade", "required column 'actor_id'", "share an actor_id"):
        assert expected in msg, expected
    assert g["homework_01_eng"].iloc[0] == 12.5                # decimal comma
    assert g["homework_01_eng"].iloc[1:3].isna().all()         # -3, blank
    assert g["homework_01_est"].iloc[:3].isna().all()          # "abc", 200, inf
    assert g["bonus"].isna().iloc[0] and g["course_numeric_grade"].isna().iloc[1]
    assert g["course_letter_grade"].tolist()[0] == "A"         # lowercase fixed
    assert g["course_letter_grade"].isna().iloc[1]             # "Z" dropped
    assert len(g) == 4                                         # rows never dropped
    assert (g.dtypes.drop(["year", "course_run_id", "actor_id", "course_letter_grade"]) == "float64").all()


def test_grades_all_empty_year_is_quiet(ds):
    _grades(2024, [[None, "Sabc123"] + [None] * 27]).to_csv(
        ds / "data" / "2024" / "grades.csv", index=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        g = load.grades([2024, 2025])
    assert g.loc[g["year"] == 2024, "course_numeric_grade"].isna().all()
    assert g.dtypes["course_numeric_grade"] == "float64"


# ---------------------------------------------------------------- calendar

def test_calendar_bad_times(ds):
    pd.DataFrame({
        "course_run_id": ["TCS_2024"] * 4,
        "activity_type": ["Lecture", "lab", "homework", "party"],
        "activity_name": ["lecture_01", "lab_01", "homework_01", "x"],
        "start_time": ["2024-02-16T12:15:00", "2024-02-19T10:00:00+02:00", " ", None],
        "end_time": ["2024-02-16T14:00:00+02:00", "2024-02-19T08:00:00+02:00", "not a date", "2024-03-01T00:00:00Z"],
    }).to_csv(ds / "data" / "2024" / "calendar.csv", index=False)
    with pytest.warns(DataQualityWarning) as rec:
        c = load.calendar(2024)
    msg = _messages(rec)
    for expected in ("no UTC offset", "unreadable time", "end before they start",
                     "unexpected value", "non-homework row(s) have no start_time",
                     "required column 'end_time'"):
        assert expected in msg, expected
    assert c["start_time"].iloc[0] == pd.Timestamp("2024-02-16 12:15", tz=TZ)
    assert c["activity_type"].iloc[0] == "lecture"
    assert c["end_time"].isna().iloc[2]
    assert c["end_time"].iloc[3] == pd.Timestamp("2024-03-01 02:00", tz=TZ)
    assert str(c["end_time"].dt.tz) == TZ


# ---------------------------------------------------------------- course runs

def test_course_runs_broken_values(ds):
    pd.DataFrame({
        "course_run_id": ["TCS_2024", None, "junk"],
        "course_start_date": ["2024-02-12", "2025-02-10", "not a date"],
        "course_end_date": ["2024-01-01", "2025-06-29", "2026-06-28"],
        "delivery_mode": ["hybrid", "zoom", "in_person"],
        "student_count": [2, "", 3], "teacher_count": [0, 1, 1], "homework_count": [12, 11, 11],
        "grade_data_status": ["available"] * 3, "notes": [None] * 3,
    }).to_csv(ds / "data" / "course_runs.csv", index=False)
    with pytest.warns(DataQualityWarning) as rec:
        r = load.course_runs()
    msg = _messages(rec)
    for expected in ("dropped 1 row", "unreadable date", "before course_start_date",
                     "'delivery_mode'", "below 1"):
        assert expected in msg, expected
    assert r["year"].tolist() == [2024, 2025]                  # 2025 taken from start date
    assert r["year"].dtype == "int64"
    assert r["student_count"].dtype == "Int64" and r["student_count"].isna().iloc[1]
    assert r["teacher_count"].isna().iloc[0]                   # 0 teachers is not allowed
    assert list(r.columns) == ["year", "course_run_id", "course_start_date", "course_end_date", "delivery_mode",
                               "student_count", "teacher_count", "homework_count", "grade_data_status", "notes"]
    assert r.index.equals(pd.RangeIndex(2))                    # the dropped row leaves no trace


def _quiet(read):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return read()


def test_zero_students_and_a_one_day_run_are_valid(ds):
    pd.DataFrame({
        "course_run_id": ["TCS_2024", "TCS_2025"], "course_start_date": ["2024-02-12", "2025-02-10"],
        "course_end_date": ["2024-02-12", "2025-06-29"], "delivery_mode": ["hybrid", "in_person"],
        "student_count": [0, 2], "teacher_count": [1, 1], "homework_count": [12, 11],
        "grade_data_status": ["available"] * 2, "notes": ["", "x"],
    }).to_csv(ds / "data" / "course_runs.csv", index=False)
    assert _quiet(load.course_runs)["student_count"].tolist() == [0, 2]


def test_activity_ending_when_it_starts_is_valid(ds):
    pd.DataFrame({"course_run_id": ["TCS_2024"], "activity_type": ["lecture"], "activity_name": ["lecture_01"],
                  "start_time": ["2024-02-16T12:15:00+02:00"], "end_time": ["2024-02-16T12:15:00+02:00"],
                  }).to_csv(ds / "data" / "2024" / "calendar.csv", index=False)
    assert len(_quiet(lambda: load.calendar(2024))) == 1


def test_missing_letter_grade_is_quiet(ds):
    # An empty letter grade means the student did not show up: documented, so no warning.
    _grades(2024, [[None, "Sabc123", 100, None] + [None] * 22 + [1, 95.5, "A"],
                   [None, "Sdef456"] + [None] * 27]).to_csv(ds / "data" / "2024" / "grades.csv", index=False)
    assert _quiet(lambda: load.grades(2024))["course_letter_grade"].isna().tolist() == [False, True]


def test_every_table_starts_with_year_and_numbers_rows_from_zero(ds):
    years = [2024, 2025]                                       # the fake dataset's
    for df in (load.events(years), load.events(years, role="student"), load.grades(years), load.calendar(years),
               load.course_runs()):
        assert df.columns[0] == "year"
        assert df.index.equals(pd.RangeIndex(len(df)))          # unique labels across years


def test_unknown_year_names_the_years_covered(ds):
    with pytest.raises(ValueError, match="dataset covers 2019-2026"):
        load.grades(2030)


# ---------------------------------------------------------------- check_dataset and paths

def test_check_dataset_reports_problems_without_crashing(ds):
    (ds / "data" / "2024" / "events.parquet").write_bytes(b"broken")
    (ds / "data" / "2025" / "calendar.csv").unlink()
    with pytest.raises(AssertionError) as err:
        load.check_dataset()
    assert "unreadable" in str(err.value) and "file missing" in str(err.value)


def test_check_dataset_counts_an_empty_file_as_zero_rows(ds):
    (ds / "data" / "2024" / "extra.csv").write_text("")
    man = pd.read_csv(ds / "manifest.csv")
    extra = pd.DataFrame([{"path": "data/2024/extra.csv", "file_type": "csv", "row_count": 0}])
    pd.concat([man, extra]).to_csv(ds / "manifest.csv", index=False)
    assert load.check_dataset()["ok"].all()


def test_data_dir_accepts_inner_data_folder(ds, monkeypatch):
    monkeypatch.setenv("TCS_DATA_DIR", f"  {ds / 'data'}  ")
    assert paths.data_dir() == ds


def test_work_dir_from_environment_creates_its_folders(tmp_path, monkeypatch):
    monkeypatch.setenv("TCS_WORK_DIR", str(tmp_path / "work"))
    root = paths.work_dir()
    assert root == tmp_path / "work"
    assert (root / "interim").is_dir() and (root / "processed").is_dir()



@pytest.fixture
def nowhere(tmp_path, monkeypatch):
    """No dataset next to the repo, no Colab Drive, no environment variables: only what a test makes."""
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path / "repo")
    monkeypatch.setattr(paths, "COLAB_DRIVE", tmp_path / "drive")
    monkeypatch.delenv("TCS_DATA_DIR", raising=False)
    monkeypatch.delenv("TCS_WORK_DIR", raising=False)
    return tmp_path


def _dataset(root):
    (root / "data").mkdir(parents=True)
    (root / "manifest.csv").write_text("path\n")
    (root / "data" / "course_runs.csv").write_text("course_run_id\n")
    return root


def test_a_folder_needs_manifest_and_course_runs_to_be_the_dataset(nowhere, monkeypatch):
    (nowhere / "half").mkdir()
    (nowhere / "half" / "manifest.csv").write_text("path\n")
    monkeypatch.setenv("TCS_DATA_DIR", str(nowhere / "half"))
    with pytest.raises(FileNotFoundError, match="contains manifest.csv"):
        paths.data_dir()


def test_dataset_on_colab_drive_is_found(nowhere):
    on_drive = _dataset(nowhere / "drive" / "tcs_dataset")
    assert paths.data_dir() == on_drive


def test_a_wrong_tcs_data_dir_falls_back_with_a_warning(nowhere, monkeypatch):
    repo_copy = _dataset(nowhere / "repo" / "tcs_dataset")
    monkeypatch.setenv("TCS_DATA_DIR", str(nowhere / "nowhere"))
    with pytest.warns(UserWarning, match="has no dataset"):
        assert paths.data_dir() == repo_copy


def test_work_dir_is_in_the_repo_or_on_colab_drive(nowhere):
    assert paths.work_dir() == paths.work_dir() == nowhere / "repo" / "data"      # twice: idempotent
    (nowhere / "drive").mkdir()
    assert paths.work_dir() == nowhere / "drive" / "tcs_work"
    assert (nowhere / "drive" / "tcs_work" / "processed").is_dir()
