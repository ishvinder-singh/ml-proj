"""A checkpoint is a point in the course at which a prediction is made. It resolves to one
cutoff timestamp per cohort; nothing after the cutoff may enter a feature.

    from pipeline import checkpoints
    checkpoints.cutoffs("pre_midterm")     # Series: year -> Timestamp

Checkpoints follow course events, not calendar weeks: the first homework deadline falls
anywhere from 4 to 12 March depending on the year, so "week 4" holds different information
each year.

    early          second homework deadline
    pre_midterm    start of the midterm day
    post_midterm   midterm 1 scores visible (grading events in the log; fallback: midterm + 14 days)
    pre_final      start of the first final exam day
    end            end of the course run. For yearly trends only, never for prediction.
"""

from __future__ import annotations

import pandas as pd

from tcs import load
from . import clean

PREDICTION = ("early", "pre_midterm", "post_midterm", "pre_final")
ALL = (*PREDICTION, "end")
MIDTERM_FALLBACK_DAYS = 14
MIDTERM_GRADING_WINDOW_DAYS = 21
MIDTERM_GRADING_QUANTILE = 0.9
_GRADE_EVENTS = ("The submission has been graded.", "Question manually graded")


def _first(calendar: pd.DataFrame, activity_type: str, column: str) -> pd.Series:
    rows = calendar[calendar["activity_type"] == activity_type]
    return rows.sort_values("end_time").groupby("year")[column].first()


def midterm_known_at(events: pd.DataFrame, calendar: pd.DataFrame) -> pd.Series:
    """Per year: when midterm 1 scores were visible."""
    end = _first(calendar, "midterm_exam", "end_time")
    first_final = _first(calendar, "final_exam", "start_time")
    ctx = events["event_context"].fillna("")
    graded = events[events["event_name"].isin(_GRADE_EVENTS)
                    & ctx.str.contains("midterm", case=False)
                    & ~ctx.str.contains("retake|sample", case=False)]
    out = {}
    for year, mt_end in end.items():
        t = graded.loc[graded["year"] == year, "event_time"]
        t = t[(t > mt_end) & (t <= mt_end + pd.Timedelta(days=MIDTERM_GRADING_WINDOW_DAYS))]
        known = (t.sort_values().iloc[int(MIDTERM_GRADING_QUANTILE * (len(t) - 1))] if len(t) >= 20
                 else mt_end + pd.Timedelta(days=MIDTERM_FALLBACK_DAYS))
        out[year] = min(known, first_final[year].normalize())
    return pd.Series(out, name="cutoff")


def resolve(name: str, events: pd.DataFrame, calendar: pd.DataFrame, course_runs: pd.DataFrame) -> pd.Series:
    if name == "early":
        dl = clean.homework_deadlines(calendar)
        return dl[dl["homework_no"] == 2].set_index("year")["deadline"].rename("cutoff")
    if name == "pre_midterm":
        return _first(calendar, "midterm_exam", "start_time").dt.normalize().rename("cutoff")
    if name == "post_midterm":
        return midterm_known_at(events, calendar)
    if name == "pre_final":
        return _first(calendar, "final_exam", "start_time").dt.normalize().rename("cutoff")
    if name == "end":
        end = course_runs.set_index("year")["course_end_date"] + pd.Timedelta(days=1)
        return end.dt.tz_localize("Europe/Tallinn").rename("cutoff")
    raise ValueError(f"unknown checkpoint {name!r}; choose from {ALL}")


def cutoffs(name: str) -> pd.Series:
    return resolve(name, clean.events(), load.calendar(), load.course_runs())


def table() -> pd.DataFrame:
    """Every checkpoint's cutoff per year, one column per checkpoint."""
    return pd.DataFrame({n: cutoffs(n) for n in ALL})
