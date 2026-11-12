"""Report figures, drawn from the aggregate tables in reports/tables/ (never from student rows).

    from pipeline import figures
    figures.all_figures(tables_dir, out_dir)

Colors: categorical slots 1-4 of the reference palette, checked with the palette validator
(adjacent-pair colorblind separation passes; slots 3 and 4 are below 3:1 contrast on the
surface, so every line carries a direct label as well as the legend).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .report import MODELS  # noqa: E402  (report does not import this module)

SERIES =("#2a78d6", "#eb6834", "#1baf7a", "#eda100")
SURFACE, INK, INK_2, MUTED, BASELINE, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#c3c2b7", "#ecebe7"
CHECKPOINT_LABELS = {"early": "2nd homework\ndeadline", "pre_midterm": "Before\nmidterm",
                     "post_midterm": "Midterm\ngraded", "pre_final": "Before\nfinal"}
CHECKPOINTS = tuple(CHECKPOINT_LABELS)
PERIOD_LABELS = {"pre_covid": "In person 2019", "remote": "Remote 2020–21", "hybrid": "Hybrid 2022–24",
                 "in_person_streamed": "In person, streamed 2025–26"}
PERIOD_OF = {2019: "pre_covid", 2020: "remote", 2021: "remote", 2022: "hybrid", 2023: "hybrid", 2024: "hybrid",
             2025: "in_person_streamed", 2026: "in_person_streamed"}
DELIVERY = {"in_person": "in person", "remote": "remote", "hybrid": "hybrid"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelcolor": INK_2, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": BASELINE, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 9,
    "lines.linewidth": 2, "lines.markersize": 6, "savefig.dpi": 200,
})


def _finish(fig, ax, title: str, subtitle: str, path: Path) -> Path:
    ax.set_title(title, pad=22)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, color=INK_2, fontsize=9, va="bottom")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _end_labels(ax, x, series: dict[str, np.ndarray], fmt="{:.0f}", min_gap=None):
    """Label each line at its right end, nudged apart so labels never overlap."""
    ends = sorted(((float(v[-1]), name) for name, v in series.items()), key=lambda t: t[0])
    lo, hi = ax.get_ylim()
    gap = min_gap or (hi - lo) * 0.06
    placed = []
    for y, name in ends:
        if placed and y - placed[-1] < gap:
            y = placed[-1] + gap
        placed.append(y)
        ax.annotate(f"{name}  {fmt.format(series[name][-1])}", (x[-1], y), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=9, color=INK_2)


def _lines(ax, x, series: dict[str, np.ndarray], labels=None, fmt="{:.0f}"):
    for (name, v), color in zip(series.items(), SERIES):
        ax.plot(x, v, color=color, marker="o", label=name, markeredgecolor=SURFACE, markeredgewidth=1.5)
    if labels is not None:
        ax.set_xticks(x, labels)
    _end_labels(ax, x, series, fmt)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.18), ncol=len(series))


def events_per_student(tables: Path, out: Path) -> Path:
    d = pd.read_csv(tables / "q1_yearly.csv")
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(d))
    ax.bar(x, d["events_per_student"], width=0.62, color=SERIES[0], edgecolor=SURFACE, linewidth=1.5,
           label="Counted: student clicks")
    ax.scatter(x, d["events_per_student_raw"], marker="_", s=420, color=INK_2, linewidths=2,
               label="Raw log: + exam events, autosave, duplicate rows", zorder=3)
    for xi, v in zip(x, d["events_per_student"]):
        ax.text(xi, v / 2, f"{v:.0f}", ha="center", va="center", color="white", fontsize=9, fontweight="bold")
    ax.set_xticks(x, [f"{y}\n{DELIVERY.get(m, m)}" for y, m in zip(d["year"], d["delivery"])])
    ax.set_ylabel("Events per enrolled student")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.2), ncol=2)
    return _finish(fig, ax, "Moodle activity doubled in remote years and fell back from 2025",
                   "Student events per enrolled student over the whole course", out / "q1_events_per_student.png")


def weekly_by_period(tables: Path, out: Path) -> Path:
    w = pd.read_csv(tables / "q1_weekly_student.csv")
    per_year = w.groupby(["year", "course_week"])["per_student"].sum().unstack(fill_value=0)
    per_year = per_year.loc[:, per_year.columns <= 19]
    by_period = per_year.groupby(per_year.index.map(PERIOD_OF)).mean()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = by_period.columns.to_numpy()
    series = {PERIOD_LABELS[p]: by_period.loc[p].to_numpy() for p in PERIOD_LABELS if p in by_period.index}
    for (name, v), color in zip(series.items(), SERIES):
        ax.plot(x, v, color=color, label=name)
    ax.set_xlabel("Course week")
    ax.set_ylabel("Events per student per week")
    ax.set_xticks(x[::2])
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.18), ncol=2)
    return _finish(fig, ax, "From week 3, remote and hybrid years were busier, with sharper exam-week peaks",
                   "Student events per enrolled student by course week, mean of the years in each period. Exam events excluded",
                   out / "q1_weekly_by_period.png")


def _headline(m: pd.DataFrame) -> pd.DataFrame:
    return m[(m["variant"] == "strict") & (m["target"] == "score") & (m["scaling"] == "rank")]


def _label(model: str) -> str:
    return "Ensemble" if model.startswith("ensemble") else MODELS.get(model, model)


def error_title(mae) -> str:
    """Title from the plotted errors, so it matches whichever run drew the figure."""
    first, last = mae[0], mae[-1]
    return f"Error {'falls' if last < first else 'rises'} from {first:.1f} to {last:.1f} points as the course goes on"


def offset_title(d: pd.DataFrame) -> str:
    """Names the (at most two) test years predicted furthest too high before the midterm."""
    top = d[(d["checkpoint"] == "pre_midterm") & (d["offset"] > 0)].nlargest(2, "offset").sort_values("year")
    if top.empty:
        return "No test year was predicted too high before the midterm"
    lo, hi = round(top["offset"].min()), round(top["offset"].max())
    years = " and ".join(str(y) for y in top["year"])
    return (f"{years} {'were' if len(top) > 1 else 'was'} predicted {lo if lo == hi else f'{lo}–{hi}'} "
            f"points too high before the midterm")


def mae_by_checkpoint(tables: Path, out: Path, best: str) -> Path:
    m = _headline(pd.read_csv(tables / "metrics_mean.csv"))
    pick = lambda model, scheme="all_prior": (m[(m["model"] == model) & (m["scheme"] == scheme)  # noqa: E731
                                             & (m["feature_set"] == "combined")].set_index("checkpoint")["mae"]
                                             .reindex(CHECKPOINTS).to_numpy())
    series = {"Training-mean baseline": pick("mean"), "Ridge": pick("ridge"), _label(best): pick(best)}
    ceiling = pick(best, "in_cohort")
    if not np.isnan(ceiling).all():
        series["Trained on the test cohort only (5-fold)"] = ceiling
    fig, ax = plt.subplots(figsize=(8, 4.4))
    x = np.arange(len(CHECKPOINTS))
    ax.set_ylim(0, 23)
    _lines(ax, x, series, [CHECKPOINT_LABELS[c] for c in CHECKPOINTS], fmt="{:.1f}")
    ax.set_ylabel("Mean absolute error (score points)")
    ax.set_xlim(-0.3, len(x) - 0.3)
    return _finish(fig, ax, error_title(pick(best)),
                   "MAE on test cohorts 2022–2026, trained on all earlier cohorts. One letter grade = 10 points",
                   out / "q2_mae_by_checkpoint.png")


def at_risk_auc(tables: Path, out: Path, best: str) -> Path:
    m = _headline(pd.read_csv(tables / "metrics_mean.csv"))
    r = m[(m["model"] == best) & (m["scheme"] == "all_prior") & (m["feature_set"] == "combined")] \
        .set_index("checkpoint").reindex(CHECKPOINTS)
    series = {"Dropout vs rest": r["auc_dropout"].to_numpy(), "All at risk (F or no grade)": r["auc_at_risk"].to_numpy(),
              "F vs pass, among finishers": r["auc_fail"].to_numpy()}
    fig, ax = plt.subplots(figsize=(8, 4.4))
    x = np.arange(len(CHECKPOINTS))
    ax.set_ylim(0.5, 1.0)
    _lines(ax, x, series, [CHECKPOINT_LABELS[c] for c in CHECKPOINTS], fmt="{:.2f}")
    ax.set_ylabel("ROC AUC")
    ax.set_xlim(-0.3, len(x) - 0.3)
    return _finish(fig, ax, "Dropouts are easy to spot early; students who stay and fail are not",
                   f"{_label(best)} ROC AUC on test cohorts 2022–2026 (0.5 = chance)", out / "q2_at_risk_auc.png")


def feature_sets(tables: Path, out: Path, best: str) -> Path:
    m = _headline(pd.read_csv(tables / "metrics_mean.csv"))
    r = m[(m["model"] == best) & (m["scheme"] == "all_prior")]
    series = {label: (r[r["feature_set"] == fs].set_index("checkpoint")["mae_gain"].reindex(CHECKPOINTS) * 100).to_numpy()
              for fs, label in (("activity", "Clicks only"), ("homework", "Homework (+ midterm) only"),
                                ("combined", "Both"))}
    fig, ax = plt.subplots(figsize=(8, 4.4))
    x = np.arange(len(CHECKPOINTS))
    ax.set_ylim(0, 60)
    _lines(ax, x, series, [CHECKPOINT_LABELS[c] for c in CHECKPOINTS], fmt="{:.0f}%")
    ax.set_ylabel("MAE reduction vs training mean (%)")
    ax.set_xlim(-0.3, len(x) - 0.3)
    return _finish(fig, ax, "Clicks add little once homework scores are known",
                   f"{_label(best)}, test cohorts 2022–2026", out / "q2_feature_sets.png")


def cohort_offset(tables: Path, out: Path, best: str) -> Path:
    d = pd.read_csv(tables / "q3_offset.csv")
    d = d[d["model"] == best] if "model" in d else d
    cps = ("pre_midterm", "post_midterm")
    years = sorted(d["year"].unique())
    fig, ax = plt.subplots(figsize=(8, 4.2))
    width = 0.38
    x = np.arange(len(years))
    for i, (cp, color) in enumerate(zip(cps, SERIES)):
        v = d[d["checkpoint"] == cp].set_index("year")["offset"].reindex(years).to_numpy()
        ax.bar(x + (i - 0.5) * width, v, width, color=color, edgecolor=SURFACE, linewidth=1.5,
               label=CHECKPOINT_LABELS[cp].replace("\n", " "))
        for xi, vi in zip(x + (i - 0.5) * width, v):
            ax.text(xi, vi + (0.6 if vi >= 0 else -0.6), f"{vi:+.0f}", ha="center",
                    va="bottom" if vi >= 0 else "top", fontsize=8, color=INK_2)
    ax.axhline(0, color=BASELINE, linewidth=1)
    lo, hi = np.nanmin(d["offset"]), np.nanmax(d["offset"])
    ax.set_ylim(min(lo, 0) - 2.5, hi + 3)
    ax.set_xticks(x, years)
    ax.tick_params(axis="x", pad=8)
    ax.set_ylabel("Mean (predicted − true) score")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.12), ncol=2)
    return _finish(fig, ax, offset_title(d),
                   f"{_label(best)}: whole-cohort offset, the mean predicted minus true score per test year",
                   out / "q3_cohort_offset.png")


def homework_vs_exam(tables: Path, out: Path) -> Path:
    d = pd.read_csv(tables / "q3_homework_exam_link.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2))
    x = d["year"].to_numpy()
    series = {"Homework (submitted)": d["hw_mean_submitted"].to_numpy(), "Final exam": d["final_mean"].to_numpy()}
    for (name, v), color in zip(series.items(), SERIES):
        a.plot(x, v, color=color, marker="o", label=name, markeredgecolor=SURFACE, markeredgewidth=1.5)
    a.set_ylim(40, 100)
    _end_labels(a, x, series)
    a.set_xticks(x, [str(y)[2:] for y in x])
    a.set_ylabel("Mean score (points)")
    a.set_title("Homework marks rose, exam marks did not", pad=10)
    a.legend(loc="upper left", bbox_to_anchor=(0, -0.1), ncol=2)

    b.errorbar(x, d["spearman"], yerr=[d["spearman"] - d["spearman_lo"], d["spearman_hi"] - d["spearman"]],
               fmt="o", color=SERIES[0], ecolor=BASELINE, elinewidth=2, capsize=0, markeredgecolor=SURFACE)
    b.set_ylim(0, 1)
    b.set_xticks(x, [str(y)[2:] for y in x])
    b.set_ylabel("Spearman ρ, homework vs final exam")
    b.set_title("Homework–exam correlation: no clear trend", pad=10)
    b.text(0, -0.2, "Dots: estimate. Bars: 95% bootstrap interval. Students who sat the final.",
           transform=b.transAxes, fontsize=8, color=INK_2)
    fig.tight_layout()
    path = out / "q3_homework_vs_exam.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


NICE = {
    "hw_score_mean": "Homework score, mean of due", "act_days_since_last": "Days since last activity",
    "hw_known_frac": "Share of homework scores known", "act_recent_share": "Share of activity in last 14 days",
    "act_n_homework": "Homework page events", "hw_score_mean_submitted": "Homework score, mean of submitted",
    "hw_lead_median_h": "Hours submitted before deadline", "hw_score_trend": "Homework score trend",
    "hw_score_last": "Last homework score", "act_n_grade_view": "Grade report views",
    "act_n_forum_post": "Forum posts", "hw_score_min": "Lowest homework score", "mt_score": "Midterm score",
    "mt_taken": "Sat the midterm", "hw_sub_frac": "Share of homework submitted", "act_sessions": "Sessions",
    "act_weekend_share": "Weekend share", "act_weekly_cv": "Week-to-week variability",
    "act_events_per_active_day": "Events per active day", "hw_missed_streak": "Homeworks missed in a row", "act_n_forum": "Forum page events",
}


def shap_periods(tables: Path, out: Path, checkpoint: str = "pre_midterm", top: int = 10) -> Path:
    d = pd.read_csv(tables / "q3_shap_by_period.csv")
    d = d[d["checkpoint"] == checkpoint].pivot(index="feature", columns="period", values="share")
    d = d.loc[d.max(axis=1).sort_values(ascending=False).index[:top]].iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    y = np.arange(len(d))
    h = 0.38
    for i, (p, label, color) in enumerate((("late", "Trained on 2024–2026", SERIES[1]),
                                          ("early", "Trained on 2019–2022", SERIES[0]))):
        ax.barh(y + (i - 0.5) * h, d[p] * 100, h, color=color, edgecolor=SURFACE, linewidth=1.5, label=label)
    ax.set_yticks(y, [NICE.get(f, f) for f in d.index])
    ax.grid(axis="x"); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Share of model importance (mean |SHAP|, %)")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="upper left", bbox_to_anchor=(0, -0.12), ncol=2)
    return _finish(fig, ax, "Homework score matters less to the model in recent cohorts",
                   "LightGBM fitted on each period's cohorts, features before the midterm",
                   out / "q3_shap_by_period.png")


def all_figures(tables: Path, out: Path, best: str = "ensemble_hurdle") -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    made = [events_per_student(tables, out), weekly_by_period(tables, out), mae_by_checkpoint(tables, out, best),
            at_risk_auc(tables, out, best), feature_sets(tables, out, best), homework_vs_exam(tables, out),
            shap_periods(tables, out)]
    offset = tables / "q3_offset.csv"
    if offset.is_file() and (pd.read_csv(offset)["model"] == best).any():   # needs best's in-cohort run
        made.append(cohort_offset(tables, out, best))
    return made
