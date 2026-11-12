"""One row per student-year and homework, whichever Moodle tool the homework used.

    from pipeline import homework
    hw = homework.table()

The tool differs between years and inside a year (2019: 10 Assignment + 2 Quiz, 2021-2024: all
Quiz, 2025-2026: 5 Assignment + 6 Quiz), so everything downstream reads this table and never the
raw submission events.

Columns:
    deadline       from the calendar
    tool           "Assignment" or "Quiz": where students did this homework that year
    lang           language version the score sits in
    score          0..130, larger of the English and Estonian columns; missing = not submitted
    score_norm     score / 100 (homeworks are out of 100 plus bonus points)
    submitted_at   first submission event in the log; the deadline if a score exists with no event
    known_at       when the score became visible (see KNOWN_RULES)
    known_rule     which rule produced known_at
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tcs import load
from . import clean

FULL_MARKS = 100
GRADING_QUANTILE = 0.9
GRADING_WINDOW_DAYS = 45
KNOWN_RULES = {
    "student_event": "Assignment: the first 'submission has been graded' event naming the student",
    "homework_quantile": f"time by which {GRADING_QUANTILE:.0%} of that homework's grading events had happened "
                         "(Quiz manual grading does not name the student)",
    "deadline": "no grading events: auto-graded quiz, score visible when the quiz closes",
}
_SUBMIT_EVENTS = ("A submission has been submitted.", "Quiz attempt submitted", "Quiz submitted automatically")
_GRADE_EVENTS = ("The submission has been graded.", "Question manually graded")


def build(events: pd.DataFrame, grades: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    """`events` must come from clean.annotate (needs homework_no)."""
    deadlines = clean.homework_deadlines(calendar)
    roster = grades[["year", "actor_id"]].drop_duplicates()
    out = roster.merge(deadlines, on="year")

    # Scores: wide grades file -> long, merging language versions.
    long = []
    for n in range(1, 13):
        eng, est = f"homework_{n:02d}_eng", f"homework_{n:02d}_est"
        if eng not in grades:
            continue
        score = grades[[eng, est]].max(axis=1)
        lang = np.where(grades[est].notna() & (grades[est] >= grades[eng].fillna(-1)), "est",
                        np.where(grades[eng].notna(), "eng", None))
        long.append(pd.DataFrame({"year": grades["year"], "actor_id": grades["actor_id"], "homework_no": n,
                                  "score": score, "lang": lang}))
    out = out.merge(pd.concat(long), on=["year", "actor_id", "homework_no"], how="left")
    out["score_norm"] = out["score"] / FULL_MARKS

    hw_ev = events[events["homework_no"].notna()].assign(homework_no=lambda d: d["homework_no"].astype(int))
    hw_ev = hw_ev.assign(tool=hw_ev["event_context"].str.split(":").str[0])
    key = ["year", "homework_no"]

    students = hw_ev[hw_ev["actor_role"] == "student"]
    tool = (students.groupby(key + ["tool"]).size().rename("n").reset_index()
                    .sort_values("n").drop_duplicates(key, keep="last")[key + ["tool"]])
    out = out.merge(tool, on=key, how="left")

    sub = students[students["event_name"].isin(_SUBMIT_EVENTS)]
    first_sub = (sub.groupby(key + ["actor_id"])["event_time"].agg(submitted_at="min", n_submits="size")
                    .reset_index())
    out = out.merge(first_sub, on=key + ["actor_id"], how="left")
    out["n_submits"] = out["n_submits"].fillna(0).astype(int)
    no_event = out["score"].notna() & out["submitted_at"].isna()
    out["submitted_at"] = out["submitted_at"].where(~no_event, out["deadline"])
    out["submit_logged"] = ~no_event & out["submitted_at"].notna()

    graded = hw_ev[hw_ev["event_name"].isin(_GRADE_EVENTS)].merge(deadlines, on=key)
    # Regrading weeks later must not push known_at past the first release.
    graded = graded[graded["event_time"] <= graded["deadline"] + pd.Timedelta(days=GRADING_WINDOW_DAYS)]
    per_student = (graded[graded["affected_actor_id"].notna()]
                   .groupby(key + ["affected_actor_id"])["event_time"].min()
                   .rename("known_student").reset_index().rename(columns={"affected_actor_id": "actor_id"}))
    # Quantiles on integer nanoseconds: tz-aware quantile is slow and loses the timezone in a groupby.
    per_hw = (graded.assign(ns=graded["event_time"].astype("int64"))
                    .groupby(key)["ns"].quantile(GRADING_QUANTILE).rename("known_hw").reset_index())
    unit = str(graded["event_time"].dt.unit) if len(graded) else "us"
    per_hw["known_hw"] = pd.to_datetime(per_hw["known_hw"].astype("int64"), unit=unit, utc=True) \
                           .dt.tz_convert("Europe/Tallinn")
    out = out.merge(per_student, on=key + ["actor_id"], how="left").merge(per_hw, on=key, how="left")

    known = out["known_student"]
    rule = pd.Series(np.where(known.notna(), "student_event", None), index=out.index, dtype=object)
    use_hw = known.isna() & out["known_hw"].notna()
    known = known.where(~use_hw, out["known_hw"])
    rule = rule.where(~use_hw, "homework_quantile")
    use_dl = known.isna()
    known = known.where(~use_dl, out["deadline"])
    rule = rule.where(~use_dl, "deadline")
    # A score cannot be known before the work was handed in.
    known = pd.concat([known, out["submitted_at"]], axis=1).max(axis=1)
    has_score = out["score"].notna()
    out["known_at"] = known.where(has_score)
    out["known_rule"] = rule.where(has_score)
    return (out.drop(columns=["known_student", "known_hw"])
               .sort_values(["year", "actor_id", "homework_no"], ignore_index=True))


def table() -> pd.DataFrame:
    return build(clean.events(), load.grades(), load.calendar())
