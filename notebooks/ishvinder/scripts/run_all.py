"""Rebuild everything from the raw dataset: tables, predictions, metrics, figures, results page.

    uv run python notebooks/ishvinder/scripts/run_all.py            # everything: 10 minutes on 8 cores
    uv run python notebooks/ishvinder/scripts/run_all.py --quick    # smoke test: mean, ridge and hurdle, 12 configurations

Writes (data/ is at the project root, or MyDrive/tcs_work with Google Drive mounted; reports/ is notebooks/ishvinder/reports)
    data/processed/   features_<checkpoint>.parquet, targets.parquet, homework.parquet   (student rows, not in git)
    data/results/     predictions.parquet                                                (student rows, not in git)
    reports/tables/   *.csv, aggregates only: safe to share and to commit
    reports/figures/  *.png, from those tables
    reports/results.html
--quick writes its tables and figures to reports/quick/ and its predictions to predictions_quick.parquet,
so it never replaces a full run's results.
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import matplotlib
import pandas as pd
from joblib import Parallel, delayed

matplotlib.use("Agg")                                            # figures go to PNG files, never to a window
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # notebooks/ishvinder: the pipeline package

from pipeline import HOME, checkpoints, drift, evaluate, features, figures, homework, models, report, targets, trends  # noqa: E402
from tcs import paths  # noqa: E402

QUICK = ["mean", "ridge", "hurdle"]   # smoke test: does the code run end to end on this machine
ABLATION = ["ridge", "lgbm"]


def _others(options, setting: str) -> list[str]:
    """The options for a setting other than the headline one, in registry order."""
    return [o for o in options if o != report.HEADLINE[setting]]


FEATURE_SETS, SCALINGS, SCHEMES = (_others(features.FEATURE_SETS, "feature_set"), _others(models.SCALINGS, "scaling"),
                                   _others(evaluate.SCHEMES, "scheme"))


def _ablation():
    yield from ({"feature_set": fs} for fs in FEATURE_SETS)        # what each feature set contributes
    yield from ({"scaling": sc} for sc in SCALINGS)                # how to make cohorts comparable
    for scheme in SCHEMES:                                         # question 3
        yield from ({"scheme": scheme} | fs for fs in ({}, {"feature_set": "homework"}, {"feature_set": "activity"}))


def _at_each_checkpoint():
    yield from ({"model": m} for m in [*models.REGRESSORS, *models.CLASSIFIERS])   # headline
    yield from ({"model": m} | kw for m in ABLATION for kw in _ablation())
    yield from ({"model": report.BEST, "feature_set": fs} for fs in FEATURE_SETS)
    yield from ({"model": report.BEST, "scheme": scheme} for scheme in SCHEMES)
    yield from ({"model": report.BEST, "scaling": sc} for sc in ("rank", "rank_all"))
    yield {"model": "logistic", "scheme": "in_cohort"}
    yield {"model": "logistic", "scheme": "previous_only"}
    yield {"model": "mean", "scheme": "previous_only"}
    yield {"model": "ridge", "variant": "scores_at_deadline"}       # cost of the strict known-at rule


def _final_exam():                                                  # second target: the final exam itself
    for cp in ("post_midterm", "pre_final"):
        for m in ("mean", *ABLATION):
            yield from ({"checkpoint": cp, "model": m, "target": "final_best"} | fs
                        for fs in ({}, {"feature_set": "homework"}))


def configs(quick: bool) -> list[dict]:
    """Every (checkpoint, model, feature set, scaling, scheme, target, variant) to score, headline first."""
    if quick:
        wanted = [{"checkpoint": cp, "model": m} for cp in checkpoints.PREDICTION for m in QUICK]
    else:
        wanted = [*({"checkpoint": cp} | kw for cp in checkpoints.PREDICTION for kw in _at_each_checkpoint()),
                  *_final_exam()]
    out: list[dict] = []
    for kw in wanted:
        if (cfg := report.HEADLINE | kw) not in out:
            out.append(cfg)
    return out


def _run(cfg: dict, X: pd.DataFrame, T: pd.DataFrame) -> pd.DataFrame:
    warnings.filterwarnings("ignore")
    kw = {k: cfg[k] for k in ("target", "scheme", "feature_set", "scaling")}
    return evaluate.run(cfg["model"], X, T, **kw).assign(checkpoint=cfg["checkpoint"], variant=cfg["variant"])


def build_inputs(work: Path, tables: Path, quick: bool) -> tuple[dict, pd.DataFrame]:
    """Targets and a feature table per (checkpoint, variant). Student rows go to data/processed."""
    T = targets.table()
    T.to_parquet(work / "processed" / "targets.parquet")
    homework.table().to_parquet(work / "processed" / "homework.parquet")
    X = {}
    for cp in checkpoints.ALL:
        X[cp, "strict"] = features.build(cp)
        X[cp, "strict"].to_parquet(work / "processed" / f"features_{cp}.parquet")
    for cp in () if quick else checkpoints.PREDICTION:
        X[cp, "scores_at_deadline"] = features.build(cp, scores_known_at_deadline=True)
    checkpoints.table().astype(str).to_csv(tables / "checkpoint_cutoffs.csv")
    return X, T


def score(cfgs: list[dict], X: dict, T: pd.DataFrame, jobs: int) -> pd.DataFrame:
    preds = Parallel(n_jobs=jobs, verbose=1)(delayed(_run)(c, X[c["checkpoint"], c["variant"]], T) for c in cfgs)
    return pd.concat(preds, ignore_index=True)


def write_metrics(preds: pd.DataFrame, tables: Path, quick: bool) -> None:
    summary = evaluate.summarise(preds)
    summary.to_csv(tables / "metrics_by_cohort.csv", index=False)
    evaluate.average(summary).to_csv(tables / "metrics_mean.csv", index=False)
    if not quick:                              # confidence intervals: a third of the smoke run's time
        evaluate.bootstrap(report.select(preds, target=None)).to_csv(tables / "metrics_ci.csv", index=False)


def write_question_tables(preds: pd.DataFrame, X: dict, T: pd.DataFrame, tables: Path, best: str) -> None:
    trends.yearly().to_csv(tables / "q1_yearly.csv", index=False)
    trends.period_tests().to_csv(tables / "q1_period_tests.csv", index=False)
    trends.weekly("student").to_csv(tables / "q1_weekly_student.csv", index=False)
    trends.weekly("teacher").to_csv(tables / "q1_weekly_teacher.csv", index=False)
    trends.teacher_yearly().to_csv(tables / "q1_teacher_yearly.csv", index=False)
    trends.homework_exam_link().to_csv(tables / "q3_homework_exam_link.csv", index=False)
    offsets = [drift.decompose(report.select(preds, model=m), report.select(preds, model=m, scheme="in_cohort"))
               for m in ("ridge", "lgbm", best) if _has_in_cohort(preds, m)]
    if offsets:
        pd.concat(offsets).to_csv(tables / "q3_offset.csv", index=False)
    for name, fn in (("q3_shap_by_period", drift.shap_by_period), ("q3_feature_correlations", drift.correlations)):
        pd.concat([fn(X[cp, "strict"], T).assign(checkpoint=cp) for cp in ("pre_midterm", "post_midterm")]) \
          .to_csv(tables / f"{name}.csv", index=False)


def _has_in_cohort(preds: pd.DataFrame, model: str) -> bool:
    return len(report.select(preds, model=model)) > 0 and len(report.select(preds, model=model, scheme="in_cohort")) > 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--jobs", type=int, default=-1)
    args = ap.parse_args()
    t0 = time.time()
    work = paths.work_dir()
    reports = HOME / "reports" / "quick" if args.quick else HOME / "reports"
    best = "hurdle" if args.quick else report.BEST     # the quick run has no ensemble
    tables = reports / "tables"
    (work / "results").mkdir(exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)

    X, T = build_inputs(work, tables, args.quick)
    print(f"tables built  {time.time() - t0:.0f}s")
    cfgs = configs(args.quick)
    preds = score(cfgs, X, T, args.jobs)
    preds.to_parquet(work / "results" / ("predictions_quick.parquet" if args.quick else "predictions.parquet"))
    print(f"{len(cfgs)} configurations scored  {time.time() - t0:.0f}s")
    write_metrics(preds, tables, args.quick)
    print(f"metrics written  {time.time() - t0:.0f}s")
    write_question_tables(preds, X, T, tables, best)
    print(f"tables written  {time.time() - t0:.0f}s  -> {tables}")

    for path in figures.all_figures(tables, reports / "figures", best=best):
        print("  figure", path.name)
    if not args.quick:
        print("  page", report.write(reports, best).name,
              "(add this run to its log: scripts/results_page.py --log \"what changed\")")
    print(f"done  {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
