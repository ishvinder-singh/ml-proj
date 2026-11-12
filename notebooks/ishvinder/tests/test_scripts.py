"""scripts/: the first-draft event mapping and the list of configurations run_all scores."""

import sys
from pathlib import Path

import pandas as pd
import pytest

from pipeline import HOME, checkpoints, models, report

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import build_event_actions  # noqa: E402
import run_all  # noqa: E402


@pytest.mark.parametrize("name, student_share, action", [
    ("Quiz attempt updated", 0.9, "system"),             # autosave: students cause it, Moodle writes it
    ("Submission updated.", 0.5, "duplicate"),
    ("Quiz attempt submitted", 1.0, "submit"),
    ("Quiz attempt viewed", 1.0, "work"),
    ("Feedback viewed", 1.0, "feedback_view"),
    ("Grade user report viewed", 1.0, "grade_view"),
    ("Post created", 0.5, "post"),
    ("BigBlueButtonBN meeting joined", 0.9, "join_live"),
    ("Recording viewed", 1.0, "watch_recording"),
    ("The submission has been graded.", 0.0, "teacher_grade"),
    ("Grader report viewed", 0.0, "teacher_monitor"),
    ("Statistics report viewed", 0.0, "teacher_monitor"),   # teacher-only and named a report
    ("Course exported", 0.0, "teacher_monitor"),
    ("Statistics report viewed", 0.2, "view"),              # students open it too
    ("Course module created", 0.0, "teacher_edit"),
    ("Course module viewed", 0.8, "view"),
])
def test_first_draft_action_rules(name, student_share, action):
    assert build_event_actions.action(name, student_share) == action


def test_quick_run_scores_each_smoke_model_at_each_checkpoint():
    cfgs = run_all.configs(quick=True)
    assert {(c["checkpoint"], c["model"]) for c in cfgs} == {(cp, m) for cp in checkpoints.PREDICTION
                                                             for m in run_all.QUICK}
    assert len(cfgs) == len(checkpoints.PREDICTION) * len(run_all.QUICK)
    assert len(report.select(pd.DataFrame(cfgs))) == len(cfgs)          # all at the headline settings


def test_full_run_covers_every_model_once_per_setting():
    cfgs = pd.DataFrame(run_all.configs(quick=False))
    assert not cfgs.duplicated().any()
    assert set(cfgs["model"]) <= set(models.REGRESSORS) | set(models.CLASSIFIERS)
    headline = report.select(cfgs)
    every = {(cp, m) for cp in checkpoints.PREDICTION for m in [*models.REGRESSORS, *models.CLASSIFIERS]}
    assert set(zip(headline["checkpoint"], headline["model"])) == every
    # Variants and second targets appear only where they are meant to.
    assert set(cfgs.loc[cfgs["variant"] != "strict", "model"]) == {"ridge"}
    final = cfgs[cfgs["target"] == "final_best"]
    assert set(final["checkpoint"]) == {"post_midterm", "pre_final"}
    assert set(final["model"]) == {"mean", *run_all.ABLATION}
    # Every ablation model is tried with each feature set, scaling and scheme at every checkpoint.
    for m in [*run_all.ABLATION, report.BEST]:
        mine = cfgs[(cfgs["model"] == m) & (cfgs["target"] == "score")]
        assert set(mine["feature_set"]) == {"activity", "homework", "combined"}
        assert set(mine["scheme"]) == {"all_prior", "previous_only", "in_cohort"}
        assert {"rank", "rank_all"} <= set(mine["scaling"])


@pytest.mark.slow
def test_quick_run_end_to_end(tmp_path, monkeypatch):
    from tcs import paths
    try:
        paths.data_dir()
    except FileNotFoundError:
        pytest.skip("tcs_dataset not found (set TCS_DATA_DIR)")
    monkeypatch.setenv("TCS_WORK_DIR", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["run_all.py", "--quick"])
    run_all.main()
    m = pd.read_csv(HOME / "reports" / "quick" / "tables" / "metrics_mean.csv")
    assert set(zip(m["checkpoint"], m["model"])) == {(c["checkpoint"], c["model"]) for c in run_all.configs(True)}
    ridge, mean = (m[m["model"] == k].set_index("checkpoint")["mae"] for k in ("ridge", "mean"))
    assert (ridge < mean).all()
    preds = pd.read_parquet(tmp_path / "results" / "predictions_quick.parquet")
    assert preds.groupby(["checkpoint", "model"]).ngroups == len(m) and preds["pred"].notna().all()
