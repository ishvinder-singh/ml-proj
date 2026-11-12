"""Raw events -> events that mean the same thing in every year.

    from pipeline import clean
    ev = clean.events()            # all years, cached in memory
    ev = clean.annotate(raw, calendar, course_runs)   # same, on tables you pass in (tests, synthetic data)

Columns added:
    action        what was done, from mappings/event_actions.csv keyed on (component, event_name)
    resource      what it was done to, from the event context
    category      the label features and trends count by
    homework_no   1..12 for events in a homework context
    lang          "est" / "eng" where the context names a language version
    is_exam       event sits in a midterm or final exam context. Exams ran inside Moodle in
                  2020-2022 only, so these events are excluded from activity measures.
    is_noise      event was written by Moodle, not by a click (autosave, duplicate submission rows)
    countable     student click that counts as activity: not is_exam, not is_noise
    course_week   whole weeks since the course start date (0 = first week), on local dates
    hours_to_deadline   for homework events: that homework's deadline minus the event time
"""

from __future__ import annotations

import re
from functools import lru_cache

import numpy as np
import pandas as pd

from tcs import load
from tcs.paths import TZ
from . import HOME

ACTIONS_CSV = HOME / "mappings" / "event_actions.csv"
NOISE_ACTIONS = ("system", "duplicate")
SUBMIT_EVENTS = ("A submission has been submitted.", "Quiz attempt submitted", "Quiz submitted automatically")
GRADE_EVENTS = ("The submission has been graded.", "Question manually graded")

# First match wins. Checked against the full context string, e.g. "Quiz: Homework assignment 3 (Estonian version)".
_RESOURCE_RULES: list[tuple[str, str]] = [
    (r"helpline|consultation", "live_session"),
    (r"^(Quiz|Assignment): .*(sample|practice)", "exam_prep"),
    (r"^(Quiz|Assignment): .*(midterm|final exam|exam)", "exam"),
    (r"homework assignment", "homework"),
    (r"sample solutions|solution hints|hints for solutions", "solutions"),
    (r"past year|midterm|exam|^File: Quiz", "exam_prep"),
    (r"^BigBlueButton.*(video|recording)|lecture video", "recording"),
    (r"^BigBlueButton", "live_session"),
    (r"slides|board", "slides"),
    (r"notes|dictionary", "notes"),
    (r"^Forum", "forum"),
    (r"^Course:", "course_page"),
]
_RESOURCE_RULES = [(re.compile(p, re.I), r) for p, r in _RESOURCE_RULES]


def resource_of(context: str | None) -> str:
    if not isinstance(context, str):
        return "other"
    for pat, res in _RESOURCE_RULES:
        if pat.search(context):
            return res
    return "other"


def _homework_no(context: str | None) -> float:
    if isinstance(context, str) and (m := re.search(r"homework assignment (\d+)", context, re.I)):
        return float(m.group(1))
    return np.nan


def _lang(context: str | None) -> str | None:
    if isinstance(context, str):
        if re.search(r"estonian", context, re.I):
            return "est"
        if re.search(r"english", context, re.I):
            return "eng"
    return None


def actions() -> pd.DataFrame:
    return pd.read_csv(ACTIONS_CSV)


def homework_deadlines(calendar: pd.DataFrame) -> pd.DataFrame:
    """One row per (year, homework_no) with its deadline."""
    hw = calendar[calendar["activity_type"] == "homework"]
    return pd.DataFrame({
        "year": hw["year"].to_numpy(),
        "homework_no": hw["activity_name"].str.extract(r"(\d+)")[0].astype(int).to_numpy(),
        "deadline": hw["end_time"].to_numpy(),
    }).assign(deadline=lambda d: pd.to_datetime(d["deadline"], utc=True).dt.tz_convert(TZ))


def annotate(events: pd.DataFrame, calendar: pd.DataFrame, course_runs: pd.DataFrame,
             action_map: pd.DataFrame | None = None) -> pd.DataFrame:
    ev = events.copy()
    amap = actions() if action_map is None else action_map
    key = ["component", "event_name"]
    twice = amap[amap.duplicated(key, keep=False)]
    if len(twice):
        raise ValueError("Pairs with more than one row in mappings/event_actions.csv:\n" + twice.to_string(index=False))
    ev = ev.merge(amap[[*key, "action"]], on=key, how="left")
    if ev["action"].isna().any():
        missing = ev.loc[ev["action"].isna(), ["component", "event_name"]].drop_duplicates()
        raise ValueError("Events with no row in mappings/event_actions.csv (run scripts/build_event_actions.py, "
                         "then review):\n" + missing.to_string(index=False))

    # Context rules run once per distinct context (681), not once per row.
    ctx = pd.Series(ev["event_context"].unique())
    lookup = pd.DataFrame({
        "event_context": ctx,
        "resource": ctx.map(resource_of),
        "homework_no": ctx.map(_homework_no),
        "lang": ctx.map(_lang),
    })
    ev = ev.merge(lookup, on="event_context", how="left")

    ev["is_exam"] = ev["resource"].eq("exam")
    ev["is_noise"] = ev["action"].isin(NOISE_ACTIONS)
    category = ev["resource"].where(~ev["is_exam"], "exam")
    category = category.mask(ev["action"].eq("grade_view"), "grade_view")
    category = category.mask(ev["action"].eq("watch_recording"), "recording")
    ev["category"] = category
    ev["countable"] = ev["actor_role"].eq("student") & ~ev["is_exam"] & ~ev["is_noise"]

    start = course_runs.set_index("year")["course_start_date"]
    local_day = ev["event_time"].dt.tz_localize(None).dt.normalize()
    ev["course_day"] = (local_day - ev["year"].map(start)).dt.days
    ev["course_week"] = ev["course_day"] // 7

    dl = homework_deadlines(calendar)
    ev = ev.merge(dl, on=["year", "homework_no"], how="left")
    ev["hours_to_deadline"] = (ev["deadline"] - ev["event_time"]).dt.total_seconds() / 3600
    return ev.drop(columns="deadline")


@lru_cache(maxsize=1)
def _events_cached() -> pd.DataFrame:
    return annotate(load.events(), load.calendar(), load.course_runs())


def events(years: list[int] | None = None, role: str = "all") -> pd.DataFrame:
    """Annotated events for the real dataset. Returns a copy, so callers can add columns."""
    ev = _events_cached()
    if years is not None:
        ev = ev[ev["year"].isin(years)]
    if role != "all":
        ev = ev[ev["actor_role"] == role]
    return ev.copy()
