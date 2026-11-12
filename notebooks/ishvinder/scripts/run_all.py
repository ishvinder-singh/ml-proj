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
import time
import warnings

import pandas as pd
from joblib import Parallel, delayed

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # notebooks/ishvinder: the pipeline package

from pipeline import HOME, checkpoints, drift, evaluate, features, figures, homework, models, report, targets, trends  # noqa: E402
from tcs import paths  # noqa: E402

REGRESSORS = [m for m in models.REGRESSORS]
CLASSIFIERS = list(models.CLASSIFIERS)
QUICK = ["mean", "ridge", "hurdle"]   # smoke test: does the code run end to end on this machine
ABLATION = ["ridge", "lgbm"]
BEST = "ensemble_hurdle"          # the model the report leads with


def configs(quick: bool) -> list[dict]:
    """Every (checkpoint, model, feature set, scaling, scheme, target) to score."""
    base = {"feature_set": "combined", "scaling": "rank", "scheme": "all_prior", "target": "score", "variant": "strict"}
    if quick:
        return [base | {"checkpoint": cp, "model": m} for cp in checkpoints.PREDICTION for m in QUICK]
    all_models = REGRESSORS + CLASSIFIERS
    ablation = ABLATION
    out: list[dict] = []

    def add(**kw):
        cfg = base | kw
        if cfg not in out:
            out.append(cfg)

    for cp in checkpoints.PREDICTION:
        for m in all_models:                                   # headline
            add(checkpoint=cp, model=m)
        for m in ablation:
            for fs in ("activity", "homework"):                # what each feature set contributes
                add(checkpoint=cp, model=m, feature_set=fs)
            for sc in ("none", "z", "rank_all"):               # how to make cohorts comparable
                add(checkpoint=cp, model=m, scaling=sc)
            for scheme in ("previous_only", "in_cohort"):      # question 3
                add(checkpoint=cp, model=m, scheme=scheme)
                add(checkpoint=cp, model=m, scheme=scheme, feature_set="homework")
                add(checkpoint=cp, model=m, scheme=scheme, feature_set="activity")
        for fs in ("activity", "homework"):
            add(checkpoint=cp, model=BEST, feature_set=fs)
        for scheme in ("previous_only", "in_cohort"):
            add(checkpoint=cp, model=BEST, scheme=scheme)
        add(checkpoint=cp, model=BEST, scaling="rank_all")
        add(checkpoint=cp, model="logistic", scheme="in_cohort")
        add(checkpoint=cp, model="logistic", scheme="previous_only")
        add(checkpoint=cp, model="mean", scheme="previous_only")
        add(checkpoint=cp, model="ridge", variant="scores_at_deadline")   # cost of the strict known-at rule
    for cp in ("post_midterm", "pre_final"):                   # second target: the final exam itself
        for m in ("mean", *ablation):
            add(checkpoint=cp, model=m, target="final_best")
            add(checkpoint=cp, model=m, target="final_best", feature_set="homework")
    return out


def _run(cfg: dict, X: pd.DataFrame, T: pd.DataFrame) -> pd.DataFrame:
    warnings.filterwarnings("ignore")
    kw = {k: cfg[k] for k in ("target", "scheme", "feature_set", "scaling")}
    return evaluate.run(cfg["model"], X, T, **kw).assign(checkpoint=cfg["checkpoint"], variant=cfg["variant"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--jobs", type=int, default=-1)
    args = ap.parse_args()
    t0 = time.time()
    work = paths.work_dir()
    results = work / "results"
    reports = HOME / "reports"
    if args.quick:
        reports = reports / "quick"
    best = "hurdle" if args.quick else BEST     # the quick run has no ensemble
    tables = reports / "tables"
    results.mkdir(exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)

    T = targets.table()
    T.to_parquet(work / "processed" / "targets.parquet")
    homework.table().to_parquet(work / "processed" / "homework.parquet")
    X = {}
    for cp in checkpoints.ALL:
        X[cp, "strict"] = features.build(cp)
        X[cp, "strict"].to_parquet(work / "processed" / f"features_{cp}.parquet")
    for cp in () if args.quick else checkpoints.PREDICTION:
        X[cp, "scores_at_deadline"] = features.build(cp, scores_known_at_deadline=True)
    checkpoints.table().astype(str).to_csv(tables / "checkpoint_cutoffs.csv")
    print(f"tables built  {time.time() - t0:.0f}s")

    cfgs = configs(args.quick)
    preds = Parallel(n_jobs=args.jobs, verbose=1)(
        delayed(_run)(c, X[c["checkpoint"], c["variant"]], T) for c in cfgs)
    preds = pd.concat(preds, ignore_index=True)
    preds.to_parquet(results / ("predictions_quick.parquet" if args.quick else "predictions.parquet"))
    print(f"{len(cfgs)} configurations scored  {time.time() - t0:.0f}s")

    summary = evaluate.summarise(preds)
    summary.to_csv(tables / "metrics_by_cohort.csv", index=False)
    evaluate.average(summary).to_csv(tables / "metrics_mean.csv", index=False)
    head = preds[(preds["scheme"] == "all_prior") & (preds["variant"] == "strict")
                 & (preds["feature_set"] == "combined") & (preds["scaling"] == "rank")]
    if not args.quick:                         # confidence intervals: a third of the smoke run's time
        evaluate.bootstrap(head).to_csv(tables / "metrics_ci.csv", index=False)
    print(f"metrics written  {time.time() - t0:.0f}s")

    trends.yearly().to_csv(tables / "q1_yearly.csv", index=False)
    trends.period_tests().to_csv(tables / "q1_period_tests.csv", index=False)
    trends.weekly("student").to_csv(tables / "q1_weekly_student.csv", index=False)
    trends.weekly("teacher").to_csv(tables / "q1_weekly_teacher.csv", index=False)
    trends.teacher_yearly().to_csv(tables / "q1_teacher_yearly.csv", index=False)
    trends.homework_exam_link().to_csv(tables / "q3_homework_exam_link.csv", index=False)

    base = preds[(preds["variant"] == "strict") & (preds["feature_set"] == "combined") & (preds["scaling"] == "rank")
                 & (preds["target"] == "score")]
    parts = []
    for m in ("ridge", "lgbm", best):
        deployed = base[(base["model"] == m) & (base["scheme"] == "all_prior")]
        ceiling = base[(base["model"] == m) & (base["scheme"] == "in_cohort")]
        if len(deployed) and len(ceiling):
            parts.append(drift.decompose(deployed, ceiling))
    if parts:
        pd.concat(parts).to_csv(tables / "q3_offset.csv", index=False)
    pd.concat([drift.shap_by_period(X[cp, "strict"], T).assign(checkpoint=cp)
               for cp in ("pre_midterm", "post_midterm")]).to_csv(tables / "q3_shap_by_period.csv", index=False)
    pd.concat([drift.correlations(X[cp, "strict"], T).assign(checkpoint=cp)
               for cp in ("pre_midterm", "post_midterm")]).to_csv(tables / "q3_feature_correlations.csv", index=False)
    print(f"tables written  {time.time() - t0:.0f}s  -> {tables}")

    for path in figures.all_figures(tables, reports / "figures", best=best):
        print("  figure", path.name)
    if not args.quick:
        print("  page", report.write(reports, best).name,
              "(add this run to its log: scripts/results_page.py --log \"what changed\")")
    print(f"done  {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
