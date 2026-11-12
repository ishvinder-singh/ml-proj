"""Labels, one row per graded student-year.

    from pipeline import targets
    t = targets.table()            # 843 rows: every year except 2020

Columns:
    score          course score, missing set to 0 (the student earned no points)
    score_missing  the score was missing in the grades file
    letter         final letter grade, missing for students who did not finish
    outcome        "pass", "fail" (letter F) or "no_grade"
    at_risk        outcome is not "pass"
    dropout        outcome is "no_grade"
    midterm_1      first midterm attempt (retakes happen in June, after every checkpoint)
    midterm_best, final_best   best attempt across attempts and language versions
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tcs import load

LETTERS = ("F", "E", "D", "C", "B", "A")
LETTER_FLOORS = (50, 60, 70, 80, 90)      # E from 50 ... A from 90
RISK_THRESHOLD = 50
HURDLE_SCORE = 10                         # every no-grade student scored below this


def letter_index(score) -> np.ndarray:
    """0 = F ... 5 = A, from the fixed scale."""
    return np.searchsorted(LETTER_FLOORS, np.asarray(score, dtype=float), side="right")


def _best(df: pd.DataFrame, prefix: str) -> pd.Series:
    return df[[c for c in df.columns if c.startswith(prefix)]].max(axis=1)


def from_grades(grades: pd.DataFrame) -> pd.DataFrame:
    g = grades[grades.groupby("year")["course_numeric_grade"].transform("count") > 0]
    letter = g["course_letter_grade"]
    outcome = np.where(letter.isna().to_numpy(), "no_grade",
                       np.where(letter.eq("F").fillna(False).to_numpy(dtype=bool), "fail", "pass"))
    return pd.DataFrame({
        "year": g["year"].to_numpy(),
        "actor_id": g["actor_id"].to_numpy(),
        "score": g["course_numeric_grade"].fillna(0).to_numpy(),
        "score_missing": g["course_numeric_grade"].isna().to_numpy(),
        "letter": letter.to_numpy(),
        "outcome": outcome,
        "at_risk": outcome != "pass",
        "dropout": outcome == "no_grade",
        "midterm_1": _best(g, "midterm_attempt_1").to_numpy(),
        "midterm_best": _best(g, "midterm_attempt").to_numpy(),
        "final_best": _best(g, "final_exam_attempt").to_numpy(),
        "bonus": g["bonus"].to_numpy(),
    })


def table() -> pd.DataFrame:
    return from_grades(load.grades())
