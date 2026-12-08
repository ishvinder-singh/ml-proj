"""One feature row per student-year at a checkpoint.

    from pipeline import features
    X = features.build("pre_midterm")                 # real data
    X = features.build_at(cutoffs, events, hw, roster, course_runs)   # any tables (tests, synthetic)

Leakage is prevented in one place: `as_of` cuts every input at the cohort's cutoff, and the
feature code below only ever sees what `as_of` returns.

Column prefixes name the feature set:
    act_   Moodle clicks: volume, regularity, recency, timing. Exam contexts and Moodle-written
           rows (autosave, duplicate submission rows) are not counted.
    hw_    homework submission and scores known at the cutoff
    mt_    midterm 1 score, from the post_midterm checkpoint on
    ctx_   known before the course starts: earlier attempts, language
    hw_points, mt_points   course points already earned (visible homework scores, 0.4 x midterm 1).
           The course score is exact arithmetic on its parts, so a model can predict the rest.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from tcs import load
from tcs.paths import TZ
from . import checkpoints, clean, homework, targets

KEY = ["year", "actor_id"]
SESSION_GAP_MIN = 30
RECENT_DAYS = 14
COUNT_CATEGORIES = ("homework", "notes", "slides", "recording", "live_session", "forum", "grade_view",
                    "course_page", "solutions", "exam_prep")
FEATURE_SETS = {
    "activity": ("act_",),
    "homework": ("hw_", "mt_"),
    "combined": ("act_", "hw_", "mt_", "ctx_"),
}


def columns(X: pd.DataFrame, feature_set: str) -> list[str]:
    prefixes = FEATURE_SETS[feature_set]
    return [c for c in X.columns if c.startswith(prefixes)]


@dataclass
class Known:
    """Everything visible at the cutoff. Feature code takes this and nothing else."""
    events: pd.DataFrame      # countable student events up to the cutoff, with `cutoff`
    homework: pd.DataFrame    # homeworks due by the cutoff: submitted (bool), score (NaN unless known), lead_h
    midterm: pd.DataFrame     # year, actor_id, midterm_1 for cohorts whose midterm score is visible
    midterm_years: list       # cohorts whose midterm 1 score is visible at the cutoff
    cutoffs: pd.Series


def as_of(cutoffs: pd.Series, events: pd.DataFrame, hw: pd.DataFrame,
          midterm: pd.DataFrame | None = None, midterm_known: pd.Series | None = None) -> Known:
    ev = events[events["countable"]].copy()
    ev["cutoff"] = ev["year"].map(cutoffs)
    ev = ev[ev["event_time"] <= ev["cutoff"]]

    h = hw.copy()
    cut = h["year"].map(cutoffs)
    h = h[h["deadline"] <= cut].copy()
    cut = cut.loc[h.index]
    visible = h["known_at"].notna() & (h["known_at"] <= cut)
    # With no submit event in the log, only a visible score shows the homework was handed in.
    h["submitted"] = h["submitted_at"].notna() & (h["submitted_at"] <= cut) & (h["submit_logged"] | visible)
    # A homework not handed in by its deadline scores 0, and that is known at the deadline.
    h["score"] = np.where(visible, h["score_norm"], np.where(h["submitted"], np.nan, 0.0))
    h["lead_h"] = ((h["deadline"] - h["submitted_at"]).dt.total_seconds() / 3600).where(h["submitted"])
    h = h[[*KEY, "homework_no", "submitted", "score", "lead_h"]]

    visible_years: list = []
    m = pd.DataFrame(columns=[*KEY, "midterm_1"])
    if midterm is not None and midterm_known is not None:
        visible_years = [y for y, t in midterm_known.items() if y in cutoffs.index and t <= cutoffs[y]]
        m = midterm.loc[midterm["year"].isin(visible_years), [*KEY, "midterm_1"]]
    return Known(ev, h, m, visible_years, cutoffs)


def _activity(k: Known, roster: pd.DataFrame, course_runs: pd.DataFrame) -> pd.DataFrame:
    ev = k.events.sort_values([*KEY, "event_time"])
    g = ev.groupby(KEY, sort=False)
    out = pd.DataFrame({"act_n_events": g.size()})
    for cat in COUNT_CATEGORIES:
        out[f"act_n_{cat}"] = ev[ev["category"] == cat].groupby(KEY).size()
    out["act_n_feedback_view"] = ev[ev["action"] == "feedback_view"].groupby(KEY).size()
    out["act_n_forum_post"] = ev[ev["action"] == "post"].groupby(KEY).size()
    out["act_n_contexts"] = g["event_context"].nunique()
    out["act_active_days"] = g["course_day"].nunique()
    out["act_active_weeks"] = g["course_week"].nunique()

    gap = ev.groupby(KEY, sort=False)["event_time"].diff().dt.total_seconds() / 60
    new_session = gap.isna() | (gap > SESSION_GAP_MIN)
    out["act_sessions"] = new_session.groupby([ev["year"], ev["actor_id"]]).sum()

    days_before = (ev["cutoff"] - ev["event_time"]).dt.total_seconds() / 86400
    out["act_days_since_last"] = days_before.groupby([ev["year"], ev["actor_id"]]).min()
    out["act_recent_share"] = (days_before <= RECENT_DAYS).groupby([ev["year"], ev["actor_id"]]).mean()
    out["act_first_day"] = g["course_day"].min()

    hour = ev["event_time"].dt.hour
    out["act_night_share"] = (hour < 6).groupby([ev["year"], ev["actor_id"]]).mean()
    out["act_weekend_share"] = (ev["event_time"].dt.dayofweek >= 5).groupby([ev["year"], ev["actor_id"]]).mean()

    weekly = ev.groupby([*KEY, "course_week"]).size()
    sumsq = (weekly ** 2).groupby(level=[0, 1]).sum()
    hw_work = ev[(ev["category"] == "homework") & ev["hours_to_deadline"].notna()]
    out["act_hw_lead_median_h"] = hw_work.groupby(KEY)["hours_to_deadline"].median()

    out = roster[KEY].merge(out.reset_index(), on=KEY, how="left")
    start = course_runs.set_index("year")["course_start_date"].dt.tz_localize(TZ)
    elapsed_days = (out["year"].map(k.cutoffs) - out["year"].map(start)).dt.total_seconds() / 86400
    weeks = np.ceil(elapsed_days / 7).clip(lower=1)

    never = out["act_n_events"].isna()
    out["act_days_since_last"] = out["act_days_since_last"].where(~never, elapsed_days)
    out["act_first_day"] = out["act_first_day"].where(~never, elapsed_days)
    out = out.fillna(0)

    mean = out["act_n_events"] / weeks
    ss = out.set_index(KEY).index.map(sumsq).to_numpy(dtype=float)
    var = np.nan_to_num(ss) / weeks - mean ** 2
    out["act_weekly_cv"] = np.where(mean > 0, np.sqrt(var.clip(lower=0)) / mean.where(mean > 0, 1), 0.0)
    out["act_active_weeks_frac"] = out["act_active_weeks"] / weeks
    out["act_events_per_active_day"] = out["act_n_events"] / out["act_active_days"].where(out["act_active_days"] > 0, 1)
    return out


def _slope(d: pd.DataFrame) -> pd.Series:
    """Least-squares slope of score on homework number, per student-year. 0 with fewer than 3 scores."""
    d = d.assign(x=d["homework_no"].astype(float), xy=d["homework_no"] * d["score"], xx=d["homework_no"] ** 2.0)
    s = d.groupby(KEY).agg(n=("x", "size"), sx=("x", "sum"), sy=("score", "sum"), sxy=("xy", "sum"), sxx=("xx", "sum"))
    den = s["n"] * s["sxx"] - s["sx"] ** 2
    slope = (s["n"] * s["sxy"] - s["sx"] * s["sy"]) / den.where(den != 0)
    return slope.where(s["n"] >= 3, 0.0).fillna(0.0)


def _homework(k: Known, roster: pd.DataFrame) -> pd.DataFrame:
    h = k.homework.sort_values([*KEY, "homework_no"])
    g = h.groupby(KEY)
    out = pd.DataFrame({
        # Shares, not counts: the number of homeworks due at a checkpoint differs by year (4 to 6
        # before the midterm), and a count would encode the calendar.
        "hw_sub_frac": g["submitted"].mean(),
        "hw_known_frac": g["score"].count() / g.size(),
        "hw_lead_median_h": g["lead_h"].median(),
        "hw_last_minute_frac": h.assign(lm=h["lead_h"] < 3).groupby(KEY)["lm"].sum() / g["submitted"].sum().clip(lower=1),
    })
    out["hw_score_mean"] = g["score"].mean()            # over every due homework with a known score
    sub = h[h["submitted"] & h["score"].notna()]
    out["hw_score_mean_submitted"] = sub.groupby(KEY)["score"].mean()
    out["hw_score_last"] = sub.groupby(KEY)["score"].last()
    out["hw_score_min"] = g["score"].min()
    out["hw_score_trend"] = _slope(h[h["score"].notna()])

    last2 = h.groupby(KEY).tail(2)
    out["hw_sub_last2"] = last2.groupby(KEY)["submitted"].mean()
    rev = h.iloc[::-1]
    missed = (~rev["submitted"]).astype(int)
    out["hw_missed_streak"] = missed.groupby([rev["year"], rev["actor_id"]]).cumprod() \
                                    .groupby([rev["year"], rev["actor_id"]]).sum()

    out = roster[KEY].merge(out.reset_index(), on=KEY, how="left")
    out["hw_any_submitted"] = (out["hw_sub_frac"].fillna(0) > 0).astype(float)
    return out.fillna(0)


def _midterm(k: Known, roster: pd.DataFrame) -> pd.DataFrame:
    visible = roster["year"].isin(k.midterm_years)
    if not visible.any():
        return roster[KEY].copy()
    if not visible.all():
        # Mixing cohorts with and without a visible midterm would give the column two meanings.
        raise ValueError("midterm score is visible for some cohorts and not others at this cutoff")
    out = roster[KEY].merge(k.midterm, on=KEY, how="left")
    out["mt_taken"] = out["midterm_1"].notna().astype(float)
    out["mt_score"] = out["midterm_1"].fillna(0) / 100
    return out.drop(columns="midterm_1")


def _context(roster: pd.DataFrame, k: Known) -> pd.DataFrame:
    out = roster[KEY].copy()
    # Earlier cohorts the student appears in. Known on day one, and never looks forward.
    out["ctx_prior_attempts"] = out.sort_values("year").groupby("actor_id").cumcount().reindex(out.index)
    lang = k.events[k.events["lang"].notna()]
    est = lang["lang"].eq("est").groupby([lang["year"], lang["actor_id"]]).mean().rename("ctx_lang_est")
    out = out.merge(est.reset_index(), on=KEY, how="left")
    out["ctx_lang_est"] = out["ctx_lang_est"].fillna(0.5)
    return out


def _points(k: Known, X: pd.DataFrame, n_homeworks: pd.Series) -> pd.DataFrame:
    """Course points earned by the cutoff: 20 / (homeworks that year) per full-marks homework, 0.4 per midterm point."""
    h = k.homework
    pts = (h["score"].fillna(0) * 20 / h["year"].map(n_homeworks)).groupby([h["year"], h["actor_id"]]).sum()
    X = X.merge(pts.rename("hw_points").reset_index(), on=KEY, how="left").fillna({"hw_points": 0.0})
    X["mt_points"] = 40 * X["mt_score"] if "mt_score" in X else 0.0
    return X


def build_at(cutoffs: pd.Series, events: pd.DataFrame, hw: pd.DataFrame, roster: pd.DataFrame,
             course_runs: pd.DataFrame, midterm: pd.DataFrame | None = None,
             midterm_known: pd.Series | None = None) -> pd.DataFrame:
    """`roster`: year, actor_id for every enrolled student, including those with no events.
    Pass the full roster of all years so prior attempts are counted."""
    roster = roster[KEY].drop_duplicates().reset_index(drop=True)
    k = as_of(cutoffs, events, hw, midterm, midterm_known)
    X = roster
    for part in (_activity(k, roster, course_runs), _homework(k, roster), _midterm(k, roster), _context(roster, k)):
        X = X.merge(part, on=KEY, how="left")
    n_homeworks = hw.groupby("year")["homework_no"].nunique()
    return _points(k, X, n_homeworks).sort_values(KEY, ignore_index=True)


def build(checkpoint: str, scores_known_at_deadline: bool = False) -> pd.DataFrame:
    """Features for the real dataset.

    scores_known_at_deadline: treat every homework score as visible at its deadline, ignoring
    grading time. Optimistic; only for measuring how much the strict rule costs.
    """
    ev, cal, runs, grades = clean.events(), load.calendar(), load.course_runs(), load.grades()
    hw = homework.build(ev, grades, cal)
    if scores_known_at_deadline:
        hw["known_at"] = hw["deadline"].where(hw["score"].notna())
    return build_at(
        checkpoints.resolve(checkpoint, ev, cal, runs), ev, hw,
        grades[KEY], runs, midterm=targets.from_grades(grades),
        midterm_known=checkpoints.midterm_known_at(ev, cal),
    )
