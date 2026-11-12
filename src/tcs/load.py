"""Load the raw dataset, one or many years at a time.

Every table gets an integer `year` column so years can be concatenated and filtered.
All timestamps come back as timezone-aware `Europe/Tallinn` datetimes.

    from tcs import load
    events = load.events()                    # all 8 years, students + teacher
    events = load.events([2024, 2025], role="student")
    grades = load.grades()
    cal    = load.calendar()
    runs   = load.course_runs()

How problems are handled:
- Bad arguments (unknown year, role or column) raise ValueError / TypeError.
- A missing or unreadable file raises, naming the file.
- Bad values inside the data (blank strings, unparseable numbers or times, scores out of range,
  unknown IDs) become missing (NaN / NaT / <NA>) and raise a `DataQualityWarning` saying how many
  and where. Rows are kept, so row counts always match the manifest.
- Gaps the dataset documents as normal give no warning: homework `start_time`,
  `affected_actor_id`, empty scores, empty letter grade (student did not show up), all of 2020's grades.

To make warnings fail loudly, e.g. in a test:
    warnings.simplefilter("error", load.DataQualityWarning)
"""

from __future__ import annotations

import sys
import warnings
from collections.abc import Iterable
from numbers import Integral
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from .paths import TZ, YEARS, data_dir, year_dir

Role = Literal["all", "student", "teacher"]
ROLES = ("all", "student", "teacher")

# Allowed values and ranges, from docs/data_dictionary.csv.
SCORE_MAX = 130          # homework, midterm and exam columns
BONUS_MAX = 3
COURSE_GRADE_MAX = 120
LETTER_GRADES = ("A", "B", "C", "D", "E", "F")
ACTIVITY_TYPES = ("lecture", "lab", "homework", "midterm_exam", "final_exam", "other")
DELIVERY_MODES = ("in_person", "remote", "hybrid", "other")
GRADE_DATA_STATUS = ("available", "unavailable")

EVENTS_REQUIRED = ("course_run_id", "event_id", "event_time", "actor_id",
                   "component", "event_name", "origin")
DERIVED_EVENT_COLUMNS = ("year", "actor_role")   # added by events(), not stored in the files

_PKG_DIR = str(Path(__file__).resolve().parent)


class DataQualityWarning(UserWarning):
    """A value in the raw data looks wrong and was set to missing (or kept and flagged)."""


def _warn(msg: str) -> None:
    # Point the warning at the caller's notebook line, not at this file.
    if sys.version_info >= (3, 12):
        warnings.warn(msg, DataQualityWarning, skip_file_prefixes=(_PKG_DIR,))
    else:
        warnings.warn(msg, DataQualityWarning, stacklevel=4)


def _examples(values: pd.Series, n: int = 3) -> str:
    return ", ".join(repr(v) for v in pd.unique(values)[:n])


# ---------------------------------------------------------------- argument checks

def _one_year(y: object) -> int:
    if isinstance(y, (bool, np.bool_)):
        raise TypeError(f"Year must be an integer, got {y!r}")
    if isinstance(y, Integral):
        return int(y)
    if isinstance(y, str) and y.strip().isdigit():
        return int(y.strip())
    if isinstance(y, float) and y.is_integer():
        return int(y)
    raise TypeError(f"Year must be an integer like 2024, got {y!r}")


def _years(years: int | Iterable[int] | None) -> list[int]:
    if years is None:
        return list(YEARS)
    if isinstance(years, (str, bytes)) or not isinstance(years, Iterable):
        years = [years]
    out = sorted({_one_year(y) for y in years})
    if not out:
        raise ValueError("No years given; pass None for all years")
    bad = [y for y in out if y not in YEARS]
    if bad:
        raise ValueError(f"Unknown year(s) {bad}; dataset covers {YEARS[0]}-{YEARS[-1]}")
    return out


def _check_role(role: str) -> str:
    if not isinstance(role, str) or role.strip().lower() not in ROLES:
        raise ValueError(f"role must be one of {ROLES}, got {role!r}")
    return role.strip().lower()


def _check_columns(columns: str | Iterable[str] | None) -> list[str] | None:
    if columns is None:
        return None
    if isinstance(columns, str):
        columns = [columns]
    out: list[str] = []
    for c in columns:
        if not isinstance(c, str):
            raise TypeError(f"Column names must be strings, got {c!r}")
        if c not in out and c not in DERIVED_EVENT_COLUMNS:
            out.append(c)
    return out


# ---------------------------------------------------------------- value cleaning

def _blank_to_na(df: pd.DataFrame, where: str) -> pd.DataFrame:
    """Strip text columns and turn empty strings into missing values."""
    for col in df.columns:
        s = df[col]
        if not (pd.api.types.is_string_dtype(s) or s.dtype == object) or s.isna().all():
            continue
        if s.dtype == object and not s.dropna().map(type).eq(str).all():
            continue  # mixed object column, leave it alone
        stripped = s.str.strip()
        blank = stripped.eq("").fillna(False).astype(bool)
        if blank.any():
            _warn(f"{where}: {int(blank.sum())} blank value(s) in '{col}' set to missing")
        df[col] = stripped.mask(blank)
    return df


def _to_tallinn(s: pd.Series, where: str = "") -> pd.Series:
    """Any timestamp column (aware, naive or ISO 8601 text) -> datetime64[us, Europe/Tallinn].

    Text with a UTC offset (the dataset uses +02:00 / +03:00) is parsed via UTC. Naive values
    are assumed to be Tallinn wall-clock time. Unparseable values become NaT with a warning.
    """
    target = pd.DatetimeTZDtype("us", TZ)
    if isinstance(s.dtype, pd.DatetimeTZDtype):
        return s.dt.tz_convert(TZ).astype(target)
    if pd.api.types.is_datetime64_dtype(s):
        _warn(f"{where}: timestamps have no timezone; assuming {TZ} local time")
        out = s.dt.tz_localize(TZ, ambiguous="NaT", nonexistent="NaT").astype(target)
        lost = int((s.notna() & out.isna()).sum())
        if lost:
            _warn(f"{where}: {lost} time(s) fall in a DST gap/overlap and were set to NaT")
        return out

    text = s.astype("string").str.strip()
    text = text.mask(text.eq(""))
    out = pd.Series(pd.NaT, index=s.index, dtype=target)
    has_offset = text.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True, na=False)
    if has_offset.any():
        parsed = pd.to_datetime(text[has_offset], utc=True, format="ISO8601", errors="coerce")
        out[has_offset] = parsed.dt.tz_convert(TZ).astype(target)
    naive = text.notna() & ~has_offset
    if naive.any():
        _warn(f"{where}: {int(naive.sum())} time(s) have no UTC offset; assuming {TZ} local time")
        parsed = pd.to_datetime(text[naive], format="ISO8601", errors="coerce")
        out[naive] = parsed.dt.tz_localize(TZ, ambiguous="NaT", nonexistent="NaT").astype(target)
    bad = text.notna() & out.isna()
    if bad.any():
        _warn(f"{where}: {int(bad.sum())} unreadable time(s) set to NaT, e.g. {_examples(text[bad])}")
    return out


def _to_number(s: pd.Series, where: str) -> pd.Series:
    """Coerce a score column to float64. Accepts '12,5' (Estonian decimal comma)."""
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        return s.astype("float64")
    text = s.astype("string").str.strip().str.replace(",", ".", regex=False)
    text = text.mask(text.eq(""))
    out = pd.to_numeric(text, errors="coerce").astype("float64")
    bad = text.notna() & out.isna()
    if bad.any():
        _warn(f"{where}: {int(bad.sum())} non-numeric value(s) set to NaN, e.g. {_examples(text[bad])}")
    return out


def _mask_out_of_range(s: pd.Series, lo: float, hi: float, where: str) -> pd.Series:
    bad = s.notna() & (~np.isfinite(s) | ~s.between(lo, hi))
    if bad.any():
        rng = f"below {lo}" if hi == np.inf else f"outside {lo}-{hi}"
        _warn(f"{where}: {int(bad.sum())} value(s) {rng} set to NaN, e.g. {_examples(s[bad])}")
        s = s.mask(bad)
    return s


def _check_allowed(s: pd.Series, allowed: Iterable[str], where: str) -> None:
    bad = s.notna() & ~s.isin(list(allowed))
    if bad.any():
        _warn(f"{where}: {int(bad.sum())} unexpected value(s), e.g. {_examples(s[bad])}; "
              f"allowed: {', '.join(allowed)}")


def _check_required(df: pd.DataFrame, cols: Iterable[str], where: str) -> None:
    for col in cols:
        if col in df.columns and (n := int(df[col].isna().sum())):
            _warn(f"{where}: {n} missing value(s) in required column '{col}'")


def _check_run_id(df: pd.DataFrame, year: int, where: str) -> None:
    if "course_run_id" not in df.columns:
        return
    wrong = df["course_run_id"].notna() & df["course_run_id"].ne(f"TCS_{year}")
    if wrong.any():
        _warn(f"{where}: {int(wrong.sum())} row(s) have course_run_id other than TCS_{year}, "
              f"e.g. {_examples(df.loc[wrong, 'course_run_id'])}")


def _file(year: int, name: str) -> Path:
    path = year_dir(year) / name
    if not path.is_file():
        raise FileNotFoundError(f"{name} for {year} not found at {path}. "
                                "Run load.check_dataset() to see what is missing.")
    return path


def _read_csv(path: Path, **kw) -> pd.DataFrame:
    try:
        return pd.read_csv(path, **kw)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"{path} is empty (no header row)") from exc


def _concat(frames: list[pd.DataFrame]) -> pd.DataFrame:
    frames = [f for f in frames if len(f.columns)]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ---------------------------------------------------------------- tables

def _to_date(s: pd.Series, col: str, where: str) -> pd.Series:
    parsed = pd.to_datetime(s, format="ISO8601", errors="coerce").astype("datetime64[us]")
    bad = s.notna() & parsed.isna()
    if bad.any():
        _warn(f"{where}: {int(bad.sum())} unreadable date(s) in '{col}' set to NaT")
    return parsed


def _with_run_year(df: pd.DataFrame, where: str) -> pd.DataFrame:
    """Year from "TCS_2024"; if the id is broken, the start date's year; rows with neither are dropped."""
    year = pd.to_numeric(df["course_run_id"].str.extract(r"(\d{4})\s*$")[0], errors="coerce")
    if "course_start_date" in df.columns:
        year = year.fillna(df["course_start_date"].dt.year)
    no_year = year.isna()
    if no_year.any():
        _warn(f"{where}: dropped {int(no_year.sum())} row(s) with no readable year")
        df, year = df[~no_year].reset_index(drop=True), year[~no_year].reset_index(drop=True)
    df.insert(0, "year", year.astype("int64"))
    if df["year"].duplicated().any():
        _warn(f"{where}: duplicate year(s) {sorted(df.loc[df['year'].duplicated(), 'year'])}")
    return df


def _to_count(s: pd.Series, col: str, where: str) -> pd.Series:
    num = _to_number(s, f"{where} '{col}'")
    num = _mask_out_of_range(num, 1 if col == "teacher_count" else 0, np.inf, f"{where} '{col}'")
    return num.astype("int64") if num.notna().all() else num.round().astype("Int64")


def _check_runs(df: pd.DataFrame, where: str) -> None:
    if {"course_start_date", "course_end_date"} <= set(df.columns):
        flipped = df["course_end_date"] < df["course_start_date"]
        if flipped.any():
            _warn(f"{where}: course_end_date before course_start_date for year(s) "
                  f"{df.loc[flipped, 'year'].tolist()}")
    for col, allowed in (("delivery_mode", DELIVERY_MODES), ("grade_data_status", GRADE_DATA_STATUS)):
        if col in df.columns:
            _check_allowed(df[col], allowed, f"{where} '{col}'")
    _check_required(df, ["course_run_id", "course_start_date", "course_end_date"], where)


def course_runs() -> pd.DataFrame:
    """One row per year: dates, delivery mode, counts, grade availability."""
    where = "course_runs.csv"
    df = _blank_to_na(_read_csv(data_dir() / "data" / "course_runs.csv"), where)
    for col in ("course_start_date", "course_end_date"):
        if col in df.columns:
            df[col] = _to_date(df[col], col, where)
    df = _with_run_year(df, where)
    for col in ("student_count", "teacher_count", "homework_count"):
        if col in df.columns:
            df[col] = _to_count(df[col], col, where)
    _check_runs(df, where)
    return df


def _schema(path: Path) -> list[str]:
    import pyarrow.parquet as pq

    try:
        return pq.read_schema(path).names
    except Exception as exc:
        raise OSError(f"Could not read {path}: {exc}") from exc


def _missing_column(name: str, index: pd.Index) -> pd.Series:
    if name == "event_time":
        return pd.Series(pd.NaT, index=index, dtype=pd.DatetimeTZDtype("us", TZ))
    return pd.Series(None, index=index, dtype=object)


def _event_year(year: int, path: Path, schema: list[str], read_cols: list[str]) -> pd.DataFrame:
    present = [c for c in read_cols if c in schema]
    missing = [c for c in read_cols if c not in schema]
    if missing:
        _warn(f"events {year}: column(s) {missing} not in the file; filled with missing values")
    try:
        df = pd.read_parquet(path, columns=present)
    except Exception as exc:
        raise OSError(f"Could not read {path}: {exc}") from exc
    for c in missing:
        df[c] = _missing_column(c, df.index)
    where = f"events {year}"
    df = _blank_to_na(df, where)
    if "event_time" in df.columns:
        df["event_time"] = _to_tallinn(df["event_time"], where)
    _check_required(df, [c for c in EVENTS_REQUIRED if c in present], where)
    _check_run_id(df, year, where)
    df.insert(0, "year", year)
    return df


def _actor_role(aid: pd.Series) -> pd.Series:
    """"teacher" for actor_id T, "student" for S..., missing (with a warning) for anything else."""
    is_teacher = aid.eq("T").fillna(False).astype(bool)
    is_student = aid.str.startswith("S", na=False).astype(bool)
    unknown = aid.notna() & ~is_teacher & ~is_student
    if unknown.any():
        _warn(f"events: {int(unknown.sum())} row(s) with actor_id that is neither 'T' nor 'S...', "
              f"e.g. {_examples(aid[unknown])}; actor_role left missing")
    return is_teacher.map({True: "teacher", False: "student"}).where(is_teacher | is_student)


def events(years: int | Iterable[int] | None = None, role: Role = "all",
           columns: str | list[str] | None = None) -> pd.DataFrame:
    """Moodle event logs, in original order within each year.

    role: "student" keeps actor_id S*, "teacher" keeps actor_id == "T".
    Adds `year` and `actor_role` ("student" / "teacher"; missing if the actor_id is
    neither, in which case the row is only returned with role="all").
    """
    role = _check_role(role)
    wanted = _check_columns(columns)
    paths = {y: _file(y, "events.parquet") for y in _years(years)}
    schemas = {y: _schema(path) for y, path in paths.items()}

    all_cols = list(dict.fromkeys(c for names in schemas.values() for c in names))
    unknown = [c for c in wanted or () if c not in all_cols]
    if unknown:
        raise ValueError(f"Unknown event column(s) {unknown}; available: {all_cols}")
    out_cols = all_cols if wanted is None else wanted
    read_cols = list(dict.fromkeys([*out_cols, "actor_id"]))  # actor_id is needed for actor_role

    df = _concat([_event_year(y, path, schemas[y], read_cols) for y, path in paths.items()])
    df["actor_role"] = _actor_role(df["actor_id"])
    if role != "all":
        df = df[df["actor_role"].eq(role).fillna(False).astype(bool)].reset_index(drop=True)
    return df[["year", *out_cols, "actor_role"]]


GRADE_IDS = ("course_run_id", "actor_id")
SCORE_LIMITS = {"bonus": BONUS_MAX, "course_numeric_grade": COURSE_GRADE_MAX}   # every other score: SCORE_MAX


def _letter_grades(s: pd.Series, where: str) -> pd.Series:
    letter = s.str.upper()
    bad = letter.notna() & ~letter.isin(LETTER_GRADES)
    if bad.any():
        _warn(f"{where}: {int(bad.sum())} unknown letter grade(s) set to missing, e.g. {_examples(letter[bad])}")
    return letter.mask(bad)


def _check_one_row_per_student(df: pd.DataFrame, where: str) -> None:
    if "actor_id" in df.columns:
        dup = df["actor_id"].notna() & df["actor_id"].duplicated(keep=False)
        if dup.any():
            _warn(f"{where}: {int(dup.sum())} row(s) share an actor_id, e.g. {_examples(df.loc[dup, 'actor_id'])}")


def _grades_year(year: int) -> pd.DataFrame:
    where = f"grades {year}"
    df = _read_csv(_file(year, "grades.csv"),
                   dtype={"course_run_id": "string", "actor_id": "string", "course_letter_grade": "string"})
    df = _blank_to_na(df, where)
    for col in [c for c in df.columns if c not in (*GRADE_IDS, "course_letter_grade")]:
        hi = SCORE_LIMITS.get(col, SCORE_MAX)
        df[col] = _mask_out_of_range(_to_number(df[col], f"{where} '{col}'"), 0, hi, f"{where} '{col}'")
    if "course_letter_grade" in df.columns:
        df["course_letter_grade"] = _letter_grades(df["course_letter_grade"], where)
    _check_required(df, GRADE_IDS, where)
    _check_run_id(df, year, where)
    _check_one_row_per_student(df, where)
    df.insert(0, "year", year)
    return df


def grades(years: int | Iterable[int] | None = None) -> pd.DataFrame:
    """One row per student per year. 2020 rows exist but every score is empty.

    Scores are float64 with NaN for "no result". Values that are not numbers or fall outside the
    ranges in the data dictionary become NaN with a warning. Empty letter grade = did not show up.
    """
    return _concat([_grades_year(y) for y in _years(years)])


def calendar(years: int | Iterable[int] | None = None) -> pd.DataFrame:
    """Lectures, labs, homework deadlines, exams. Homework rows only have end_time."""
    frames = []
    for y in _years(years):
        where = f"calendar {y}"
        df = _read_csv(_file(y, "calendar.csv"))
        df = _blank_to_na(df, where)
        for col in ("start_time", "end_time"):
            df[col] = (_to_tallinn(df[col], f"{where} '{col}'") if col in df.columns
                       else pd.Series(pd.NaT, index=df.index, dtype=pd.DatetimeTZDtype("us", TZ)))
        if "activity_type" in df.columns:
            df["activity_type"] = df["activity_type"].str.lower()
            _check_allowed(df["activity_type"], ACTIVITY_TYPES, f"{where} 'activity_type'")
            no_start = df["start_time"].isna() & df["activity_type"].ne("homework")
            if no_start.any():
                _warn(f"{where}: {int(no_start.sum())} non-homework row(s) have no start_time")
        flipped = df["end_time"] < df["start_time"]
        if flipped.any():
            _warn(f"{where}: {int(flipped.sum())} row(s) end before they start")
        _check_required(df, ["course_run_id", "activity_type", "activity_name", "end_time"], where)
        _check_run_id(df, y, where)
        df.insert(0, "year", y)
        frames.append(df)
    return _concat(frames)


def data_dictionary() -> pd.DataFrame:
    path = data_dir() / "docs" / "data_dictionary.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Data dictionary not found at {path}")
    return _read_csv(path)


def check_dataset() -> pd.DataFrame:
    """Compare row counts with manifest.csv. Raises if a file is missing, unreadable or truncated.

    Run this once after downloading the dataset, so everyone knows they have the same copy.
    """
    import pyarrow.parquet as pq

    root = data_dir()
    man = _read_csv(root / "manifest.csv")
    man["row_count"] = pd.to_numeric(man["row_count"], errors="coerce")
    man = man.dropna(subset=["row_count", "path"])
    rows = []
    for rec in man.itertuples():
        path = root / str(rec.path).strip()
        actual, error = None, None
        if not path.is_file():
            error = "file missing"
        else:
            try:
                if rec.file_type == "parquet":
                    actual = pq.ParquetFile(path).metadata.num_rows
                else:
                    actual = len(pd.read_csv(path))
            except pd.errors.EmptyDataError:
                actual = 0
            except Exception as exc:
                error = f"unreadable: {exc}"
        rows.append({"path": rec.path, "expected": int(rec.row_count), "actual": actual, "error": error})
    out = pd.DataFrame(rows, columns=["path", "expected", "actual", "error"])
    out["ok"] = out["expected"].eq(out["actual"])
    if not out["ok"].all():
        raise AssertionError("Dataset does not match manifest:\n" + out[~out["ok"]].to_string())
    return out
