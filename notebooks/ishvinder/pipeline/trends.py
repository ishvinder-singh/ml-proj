"""Question 1: how activity changed across cohorts and periods.

    from pipeline import trends
    trends.yearly()               # one row per year: raw and cleaned activity side by side
    trends.student_year()         # one row per student-year, full-course measures
    trends.period_tests()         # Kruskal-Wallis across periods + pairwise Mann-Whitney, Holm-corrected
    trends.weekly("student")      # events per enrolled student by course week
    trends.teacher_yearly()       # teacher events per student by kind of work
    trends.homework_exam_link()   # per year: does homework still predict the exam?
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from tcs import load
from . import clean, features, homework, targets

PERIODS = {2019: "pre_covid", 2020: "remote", 2021: "remote", 2022: "hybrid", 2023: "hybrid", 2024: "hybrid",
           2025: "in_person_streamed", 2026: "in_person_streamed"}
PERIOD_ORDER = ("pre_covid", "remote", "hybrid", "in_person_streamed")
MEASURES = ("act_n_events", "act_active_days", "act_sessions", "act_n_homework", "act_n_notes",
            "act_n_recording", "act_n_live_session", "act_n_forum", "act_n_grade_view", "act_weekly_cv",
            "act_night_share", "act_weekend_share", "hw_sub_frac", "hw_lead_median_h", "hw_last_minute_frac")


def student_year() -> pd.DataFrame:
    """Full-course measures per student-year (features at the `end` checkpoint), all 8 years."""
    X = features.build("end")
    return X.assign(period=X["year"].map(PERIODS))


def yearly() -> pd.DataFrame:
    """Raw events per student next to cleaned ones. The gap is exams taken inside Moodle
    (2020-2022) and rows Moodle writes by itself (autosave from 2024, duplicate submission rows)."""
    ev = clean.events(role="student")
    n = load.grades().groupby("year").size().rename("students")
    sy = student_year()
    out = pd.DataFrame({
        "students": n,
        "delivery": load.course_runs().set_index("year")["delivery_mode"],
        "events_per_student_raw": ev.groupby("year").size() / n,
        "events_per_student": ev[ev["countable"]].groupby("year").size() / n,
        "share_exam": ev.groupby("year")["is_exam"].mean(),
        "share_noise": ev.groupby("year")["is_noise"].mean(),
        "median_active_days": sy.groupby("year")["act_active_days"].median(),
        "median_sessions": sy.groupby("year")["act_sessions"].median(),
        "never_active": sy["act_n_events"].eq(0).groupby(sy["year"]).sum(),
    })
    return out.reset_index()


def _rank_biserial(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    return 2 * u / (len(a) * len(b)) - 1, p          # +1: every value in a is above every value in b


def period_tests(table: pd.DataFrame | None = None, measures=MEASURES) -> pd.DataFrame:
    """Every measure: one Kruskal-Wallis test across the four periods (effect size epsilon squared)
    and Mann-Whitney tests between each pair of periods (effect size rank-biserial r, signed:
    positive = first period higher). p-values are Holm-corrected across all tests in the table."""
    t = student_year() if table is None else table
    rows = []
    for m in measures:
        groups = {p: t.loc[t["period"] == p, m].dropna().to_numpy() for p in PERIOD_ORDER}
        groups = {p: v for p, v in groups.items() if len(v)}
        if len(groups) < 2:
            continue
        h, p = stats.kruskal(*groups.values())
        n = sum(map(len, groups.values()))
        rows.append({"measure": m, "test": "kruskal_wallis", "a": "all", "b": "", "effect": (h - len(groups) + 1) / (n - len(groups)),
                     "p": p, **{f"median_{k}": np.median(v) for k, v in groups.items()}})
        for a, b in combinations(groups, 2):
            r, p = _rank_biserial(groups[a], groups[b])
            rows.append({"measure": m, "test": "mann_whitney", "a": a, "b": b, "effect": r, "p": p})
    out = pd.DataFrame(rows)
    out["p_holm"] = multipletests(out["p"], method="holm")[1]
    out["significant"] = out["p_holm"] < 0.05
    return out


def weekly(role: str = "student") -> pd.DataFrame:
    """Events per enrolled student by year, course week and category (students) or action (teachers)."""
    ev = clean.events(role=role)
    n = load.grades().groupby("year").size()
    if role == "student":
        ev, by = ev[ev["countable"]], "category"
    else:
        ev, by = ev[~ev["is_noise"]], "action"
    out = ev.groupby(["year", "course_week", by]).size().rename("events").reset_index()
    out["per_student"] = out["events"] / out["year"].map(n)
    return out.rename(columns={by: "kind"})


def teacher_yearly() -> pd.DataFrame:
    """Teacher events per enrolled student, by kind of work. Teachers share one ID, so this is
    the staff as a whole."""
    ev = clean.events(role="teacher")
    ev = ev[ev["action"] != "system"]
    n = load.grades().groupby("year").size()
    wide = ev.groupby(["year", "action"]).size().unstack(fill_value=0)
    out = wide.div(n, axis=0).add_prefix("per_student_")
    out["events_per_student"] = wide.sum(axis=1) / n
    out["active_days"] = ev.groupby("year")["course_day"].nunique()
    out["forum_posts"] = ev[ev["action"] == "post"].groupby("year").size()
    return out.reset_index().fillna(0)


def homework_exam_link(hw: pd.DataFrame | None = None, T: pd.DataFrame | None = None, n_boot: int = 2000,
                       seed: int = 0) -> pd.DataFrame:
    """Per graded year: homework results next to exam results, and how strongly one tracks the
    other among students who sat the final. A homework mark that stops tracking the exam has
    stopped measuring what the exam measures. `hw`, `T`: homework and target tables, the real
    data's by default."""
    hw = homework.table() if hw is None else hw
    T = targets.table() if T is None else T
    per = hw.groupby(["year", "actor_id"]).agg(hw_sub_frac=("score", lambda s: s.notna().mean()),
                                               hw_mean_submitted=("score", "mean")).reset_index()
    d = per.merge(T, on=["year", "actor_id"])
    rng = np.random.default_rng(seed)
    rows = []
    for year, g in d.groupby("year"):
        s = g.dropna(subset=["final_best", "hw_mean_submitted"])
        x, y = s["hw_mean_submitted"].to_numpy(), s["final_best"].to_numpy()
        idx = rng.integers(0, len(s), (n_boot, len(s)))
        rho = np.array([stats.spearmanr(x[i], y[i])[0] for i in idx])
        slope = np.array([np.polyfit(x[i], y[i], 1)[0] if np.ptp(x[i]) > 0 else np.nan for i in idx])
        rows.append({
            "year": year, "students": len(g), "sat_final": len(s),
            "hw_submitted_share": g["hw_sub_frac"].mean(), "hw_mean_submitted": g["hw_mean_submitted"].mean(),
            "hw_share_90_plus": (s["hw_mean_submitted"] >= 90).mean(),
            "midterm_mean": g["midterm_1"].mean(), "final_mean": g["final_best"].mean(),
            "spearman": stats.spearmanr(x, y)[0], "spearman_lo": np.nanpercentile(rho, 2.5),
            "spearman_hi": np.nanpercentile(rho, 97.5),
            "slope": np.polyfit(x, y, 1)[0], "slope_lo": np.nanpercentile(slope, 2.5),
            "slope_hi": np.nanpercentile(slope, 97.5),
        })
    return pd.DataFrame(rows)
