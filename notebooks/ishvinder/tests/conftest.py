"""Shared fixtures: a small synthetic dataset pushed through the pipeline. No real data needed."""

import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import pytest

matplotlib.use("Agg")                                # figures are drawn, never shown
sys.path.insert(0, str(Path(__file__).parents[1]))   # notebooks/ishvinder: the pipeline package (not resolved:
                                                     # mutation workers link this file to the original tree)

from pipeline import checkpoints, clean, features, homework, synth, targets


def pipeline(raw):
    """Raw tables -> everything the feature builder and the evaluator take."""
    ev = clean.annotate(raw.events, raw.calendar, raw.course_runs)
    hw = homework.build(ev, raw.grades, raw.calendar)
    T = targets.from_grades(raw.grades)
    known = checkpoints.midterm_known_at(ev, raw.calendar)

    def cutoffs(name):
        return checkpoints.resolve(name, ev, raw.calendar, raw.course_runs)

    def build(name, events=None, hw_table=None):
        return features.build_at(cutoffs(name), ev if events is None else events, hw if hw_table is None else hw_table,
                                 raw.grades[["year", "actor_id"]], raw.course_runs, midterm=T, midterm_known=known)

    return SimpleNamespace(raw=raw, events=ev, homework=hw, targets=T, cutoffs=cutoffs, build=build)


@pytest.fixture(scope="session")
def tiny():
    return pipeline(synth.dataset(years=(2021, 2022, 2023, 2024), n_students=60, seed=1, events_scale=0.5))
