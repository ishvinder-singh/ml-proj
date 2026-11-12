"""Synthetic dataset in the real file format, with a planted link from engagement to score.

    from pipeline import synth
    raw = synth.dataset(years=(2021, 2022, 2023), n_students=80, seed=0)
    raw.events, raw.grades, raw.calendar, raw.course_runs      # same columns and dtypes as tcs.load

No real student row is used: every value is drawn from the distributions below. It exists to
test code. Accuracy numbers in the report never come from it.

Each student has a hidden `ability` and `engagement` (kept in `raw.truth`). Engagement drives
click volume, homework submission and dropping out; ability and engagement together drive
scores. A pipeline that works recovers the link; one that leaks finds more than was planted.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from tcs.paths import TZ
from .targets import LETTERS, letter_index

_COURSE = "Course: Theoretical Computer Science (LTAT.04.001)"
_BROWSE = [("System", "Course viewed", _COURSE), ("URL", "Course module viewed", "URL: Lecture and tutorial notes (in English)"),
           ("User report", "Grade user report viewed", _COURSE), ("Forum", "Course module viewed", "Forum: General discussion"),
           ("File", "Course module viewed", "File: Lecture 3 slides")]
N_HOMEWORK = 12
MIDTERM_WEEK = 9
FINAL_WEEK = 16


@dataclass
class Raw:
    events: pd.DataFrame
    grades: pd.DataFrame
    calendar: pd.DataFrame
    course_runs: pd.DataFrame
    truth: pd.DataFrame


def _ts(values) -> pd.Series:
    return (pd.Series(pd.to_datetime(values)).dt.floor("s")
            .dt.tz_localize(TZ, nonexistent="shift_forward", ambiguous=True).astype(f"datetime64[us, {TZ}]"))


@dataclass
class _Course:
    """One synthetic cohort's schedule."""
    year: int
    run: str
    start: pd.Timestamp
    tool: str                       # where students do homework: both Moodle tools get exercised
    deadlines: list[pd.Timestamp]
    midterm: pd.Timestamp
    finals: list[pd.Timestamp]


def _course(year: int) -> _Course:
    start = pd.Timestamp(year, 2, 1) + pd.offsets.Week(weekday=0)        # first Monday of February
    return _Course(year, f"TCS_{year}", start, "Quiz" if year % 2 else "Assignment",
                   [start + pd.Timedelta(weeks=3 + i, hours=23, minutes=59) for i in range(N_HOMEWORK)],
                   start + pd.Timedelta(weeks=MIDTERM_WEEK, days=4, hours=12, minutes=15),
                   [start + pd.Timedelta(weeks=FINAL_WEEK + w, days=4, hours=12, minutes=15) for w in (0, 2, 3)])


def _calendar(c: _Course) -> list[tuple]:
    rows = [(c.year, c.run, "homework", f"homework_{i:02d}", pd.NaT, d) for i, d in enumerate(c.deadlines, 1)]
    for k in range(3):
        mt = c.midterm if k == 0 else c.finals[k - 1] + pd.Timedelta(hours=3)
        rows.append((c.year, c.run, "midterm_exam", f"midterm_attempt_{k + 1}", mt, mt + pd.Timedelta(minutes=105)))
        rows.append((c.year, c.run, "final_exam", f"final_attempt_{k + 1}", c.finals[k],
                     c.finals[k] + pd.Timedelta(hours=2)))
    return rows


def _browsing(rng, c: _Course, sid: str, engagement: float, weeks: int, events_scale: float) -> list[tuple]:
    rows = []
    for week in range(weeks):
        for _ in range(rng.poisson(events_scale * np.exp(1.8 + 0.5 * engagement))):
            comp, name, ctx = _BROWSE[rng.integers(len(_BROWSE))]
            t = c.start + pd.Timedelta(weeks=week, minutes=int(rng.integers(0, 7 * 24 * 60)))
            rows.append((c.year, c.run, t, sid, None, ctx, comp, name, "student"))
    return rows


def _homework_events(rng, c: _Course, sid: str, n: int, lang: str, deadline: pd.Timestamp) -> list[tuple]:
    """Open, submit, and the teacher's grading event, as each Moodle tool logs them."""
    ctx = f"{c.tool}: Homework assignment {n} ({'Estonian' if lang == 'est' else 'English'} version)"
    t_sub = deadline - pd.Timedelta(hours=float(rng.exponential(12)) + 0.1)
    t_grade = deadline + pd.Timedelta(days=float(rng.uniform(2, 6)))
    if c.tool == "Quiz":
        submit, graded = (sid, "Quiz attempt submitted"), (None, "Question manually graded")
    else:
        submit, graded = (None, "A submission has been submitted."), (sid, "The submission has been graded.")
    return [(c.year, c.run, t_sub - pd.Timedelta(hours=1), sid, None, ctx, c.tool, "Course module viewed", "student"),
            (c.year, c.run, t_sub, sid, submit[0], ctx, c.tool, submit[1], "student"),
            (c.year, c.run, t_grade, "T", graded[0], ctx, c.tool, graded[1], "teacher")]


def _homework(rng, c: _Course, s: int, sid: str, ability: float, engagement: float,
              drop_week: int | None) -> tuple[dict, float, list[tuple]]:
    """Scores (grades-file columns), their sum, and the events behind them."""
    scores, total, rows = {}, 0.0, []
    lang = "est" if s % 3 else "eng"
    for n, deadline in enumerate(c.deadlines, 1):
        active = drop_week is None or n + 2 < drop_week
        if not (active and rng.random() < 1 / (1 + np.exp(-(2 + engagement)))):
            continue
        score = float(np.clip(65 + 12 * ability + 10 * engagement + rng.normal(0, 10), 0, 110))
        scores[f"homework_{n:02d}_{lang}"] = round(score, 1)
        total += score
        rows += _homework_events(rng, c, sid, n, lang, deadline)
    return scores, total, rows


def _student(rng, c: _Course, s: int, events_scale: float) -> tuple[list[tuple], dict, tuple]:
    """One student's events, grades row and hidden truth."""
    sid = f"S{c.year % 100:02d}{s:04d}"
    ability, engagement = rng.normal(size=2)
    drop_week = rng.integers(2, 12) if rng.random() < 1 / (1 + np.exp(2.3 + 1.5 * engagement)) else None
    truth = (c.year, sid, ability, engagement, drop_week is not None)
    events = _browsing(rng, c, sid, engagement, 20 if drop_week is None else drop_week, events_scale)
    scores, hw_total, hw_events = _homework(rng, c, s, sid, ability, engagement, drop_week)
    g = {"year": c.year, "course_run_id": c.run, "actor_id": sid, **scores}
    hw_part = hw_total / (N_HOMEWORK * 100) * 20
    if drop_week is not None:
        g["course_numeric_grade"] = round(hw_part, 2)
        return events + hw_events, g, truth
    mt, fe = (float(np.clip(base + 14 * ability + 5 * engagement + rng.normal(0, 8), 0, 110)) for base in (70, 65))
    g["midterm_attempt_1_eng"], g["final_exam_attempt_1_eng"] = round(mt, 1), round(fe, 1)
    total = round(0.4 * mt + 0.4 * fe + hw_part, 2)
    g["course_numeric_grade"], g["course_letter_grade"] = total, LETTERS[letter_index(total)]
    graded = (c.year, c.run, c.midterm + pd.Timedelta(days=4), "T", sid, "Assignment: Midterm exam (English version)",
              "Assignment", "The submission has been graded.", "teacher")
    return events + hw_events + [graded], g, truth


def dataset(years=(2021, 2022, 2023), n_students: int = 80, seed: int = 0, events_scale: float = 1.0) -> Raw:
    rng = np.random.default_rng(seed)
    ev_rows, grade_rows, cal_rows, run_rows, truth_rows = [], [], [], [], []
    for year in years:
        c = _course(year)
        cal_rows += _calendar(c)
        run_rows.append((year, c.run, c.start, c.start + pd.Timedelta(weeks=20), "hybrid", n_students, 3, N_HOMEWORK,
                         "available", ""))
        for s in range(n_students):
            events, grades, truth = _student(rng, c, s, events_scale)
            ev_rows += events
            grade_rows.append(grades)
            truth_rows.append(truth)
    return _frames(ev_rows, grade_rows, cal_rows, run_rows, truth_rows)


def _frames(ev_rows, grade_rows, cal_rows, run_rows, truth_rows) -> Raw:
    events = pd.DataFrame(ev_rows, columns=["year", "course_run_id", "event_time", "actor_id", "affected_actor_id",
                                            "event_context", "component", "event_name", "actor_role"])
    events["event_time"] = _ts(events["event_time"])
    events = events.sort_values(["year", "event_time"], ignore_index=True)
    events.insert(2, "event_id", [f"E_{y}_{i:06d}" for y, i in zip(events["year"], events.groupby("year").cumcount() + 1)])
    events["origin"] = "web"
    events = events[["year", "course_run_id", "event_id", "event_time", "actor_id", "affected_actor_id",
                     "event_context", "component", "event_name", "origin", "actor_role"]]

    score_cols = ([f"homework_{n:02d}_{l}" for n in range(1, 13) for l in ("eng", "est")]
                  + [f"{e}_attempt_{k}_{l}" for e in ("midterm", "final_exam") for k in (1, 2, 3) for l in ("eng", "est")])
    grades = pd.DataFrame(grade_rows).reindex(columns=["year", "course_run_id", "actor_id", *score_cols, "bonus",
                                                       "course_numeric_grade", "course_letter_grade"])
    calendar = pd.DataFrame(cal_rows, columns=["year", "course_run_id", "activity_type", "activity_name",
                                               "start_time", "end_time"])
    calendar["start_time"], calendar["end_time"] = _ts(calendar["start_time"]), _ts(calendar["end_time"])
    course_runs = pd.DataFrame(run_rows, columns=["year", "course_run_id", "course_start_date", "course_end_date",
                                                  "delivery_mode", "student_count", "teacher_count", "homework_count",
                                                  "grade_data_status", "notes"])
    truth = pd.DataFrame(truth_rows, columns=["year", "actor_id", "ability", "engagement", "dropped"])
    return Raw(events, grades, calendar, course_runs, truth)
