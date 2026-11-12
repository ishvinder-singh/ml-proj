"""Report figures, drawn from aggregate tables (never from student rows). Each figure function takes the table
its module returns and gives back the figure, closed: a notebook shows it once, as the cell's value.

    figures.events_per_student(trends.yearly())        # in a notebook
    figures.all_figures(tables_dir, out_dir)           # every report figure from reports/tables/, as PNG files

Colors: categorical slots 1-4 of the reference palette, checked with the palette validator
(adjacent-pair colorblind separation passes; slots 3 and 4 are below 3:1 contrast on the
surface, so every line carries a direct label as well as the legend).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .checkpoints import PREDICTION as CHECKPOINTS
from .report import BEST, MODELS, headline  # report does not import this module
from .trends import PERIODS

SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")
SURFACE, INK, INK_2, MUTED, BASELINE, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#c3c2b7", "#ecebe7"
CHECKPOINT_LABELS = {"early": "2nd homework\ndeadline", "pre_midterm": "Before\nmidterm",
                     "post_midterm": "Midterm\ngraded", "pre_final": "Before\nfinal"}
PERIOD_LABELS = {"pre_covid": "In person 2019", "remote": "Remote 2020–21", "hybrid": "Hybrid 2022–24",
                 "in_person_streamed": "In person, streamed 2025–26"}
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


def _done(fig):
    fig.tight_layout()
    plt.close(fig)
    return fig


def _finish(fig, ax, title: str, subtitle: str):
    ax.set_title(title, pad=22)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, color=INK_2, fontsize=9, va="bottom")
    return _done(fig)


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


def _by_checkpoint(series: dict[str, np.ndarray], ylim: tuple[float, float], ylabel: str, fmt: str):
    """One labelled line per series across the prediction checkpoints."""
    fig, ax = plt.subplots(figsize=(8, 4.4))
    x = np.arange(len(CHECKPOINTS))
    ax.set_ylim(*ylim)
    _lines(ax, x, series, [CHECKPOINT_LABELS[c] for c in CHECKPOINTS], fmt=fmt)
    ax.set_ylabel(ylabel)
    ax.set_xlim(-0.3, len(x) - 0.3)
    return fig, ax


def events_per_student(d: pd.DataFrame):
    """`d`: trends.yearly()."""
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
                   "Student events per enrolled student over the whole course")


def weekly_by_period(w: pd.DataFrame):
    """`w`: trends.weekly("student")."""
    per_year = w.groupby(["year", "course_week"])["per_student"].sum().unstack(fill_value=0)
    per_year = per_year.loc[:, per_year.columns <= 19]
    by_period = per_year.groupby(per_year.index.map(PERIODS)).mean()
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
                   "Student events per enrolled student by course week, mean of the years in each period. Exam events excluded")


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


def mae_by_checkpoint(m: pd.DataFrame, best: str = BEST):
    """`m`: evaluate.average() of runs at every checkpoint, including models mean, ridge and `best`."""

    def pick(model, **settings):
        return headline(m, model, **settings)["mae"].to_numpy()

    series = {"Training-mean baseline": pick("mean"), "Ridge": pick("ridge"), _label(best): pick(best)}
    ceiling = pick(best, scheme="in_cohort")
    if not np.isnan(ceiling).all():
        series["Trained on the test cohort only (5-fold)"] = ceiling
    fig, ax = _by_checkpoint(series, (0, 23), "Mean absolute error (score points)", "{:.1f}")
    return _finish(fig, ax, error_title(pick(best)),
                   "MAE on test cohorts 2022–2026, trained on all earlier cohorts. One letter grade = 10 points")


def at_risk_auc(m: pd.DataFrame, best: str = BEST):
    """`m`: evaluate.average() of runs of `best` at every checkpoint."""
    r = headline(m, best)
    series = {"Dropout vs rest": r["auc_dropout"].to_numpy(), "All at risk (F or no grade)": r["auc_at_risk"].to_numpy(),
              "F vs pass, among finishers": r["auc_fail"].to_numpy()}
    fig, ax = _by_checkpoint(series, (0.5, 1.0), "ROC AUC", "{:.2f}")
    return _finish(fig, ax, "Dropouts are easy to spot early; students who stay and fail are not",
                   f"{_label(best)} ROC AUC on test cohorts 2022–2026 (0.5 = chance)")


def feature_sets(m: pd.DataFrame, best: str = BEST):
    """`m`: evaluate.average() of runs of `best` on each feature set at every checkpoint."""
    series = {label: headline(m, best, feature_set=fs)["mae_gain"].to_numpy() * 100
              for fs, label in (("activity", "Clicks only"), ("homework", "Homework (+ midterm) only"),
                                ("combined", "Both"))}
    fig, ax = _by_checkpoint(series, (0, 60), "MAE reduction vs training mean (%)", "{:.0f}%")
    return _finish(fig, ax, "Clicks add little once homework scores are known",
                   f"{_label(best)}, test cohorts 2022–2026")


def cohort_offset(d: pd.DataFrame, best: str = BEST):
    """`d`: drift.decompose() of predictions at checkpoints pre_midterm and post_midterm."""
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
                   f"{_label(best)}: whole-cohort offset, the mean predicted minus true score per test year")


def homework_vs_exam(d: pd.DataFrame):
    """`d`: trends.homework_exam_link()."""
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
    return _done(fig)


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


def shap_periods(d: pd.DataFrame, top: int = 10):
    """`d`: drift.shap_by_period() on features before the midterm."""
    d = d.pivot(index="feature", columns="period", values="share")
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
                   "LightGBM fitted on each period's cohorts, features before the midterm")


def all_figures(tables: Path, out: Path, best: str = BEST) -> list[Path]:
    """Every report figure from the tables run_all.py writes, saved as out/<name>.png."""
    def read(name):
        return pd.read_csv(tables / f"{name}.csv")

    metrics, shap = read("metrics_mean"), read("q3_shap_by_period")
    made = {"q1_events_per_student": events_per_student(read("q1_yearly")),
            "q1_weekly_by_period": weekly_by_period(read("q1_weekly_student")),
            "q2_mae_by_checkpoint": mae_by_checkpoint(metrics, best),
            "q2_at_risk_auc": at_risk_auc(metrics, best),
            "q2_feature_sets": feature_sets(metrics, best),
            "q3_homework_vs_exam": homework_vs_exam(read("q3_homework_exam_link")),
            "q3_shap_by_period": shap_periods(shap[shap["checkpoint"] == "pre_midterm"])}
    offset = tables / "q3_offset.csv"
    if offset.is_file() and (pd.read_csv(offset)["model"] == best).any():   # needs best's in-cohort run
        made["q3_cohort_offset"] = cohort_offset(read("q3_offset"), best)
    out.mkdir(parents=True, exist_ok=True)
    for name, fig in made.items():
        fig.savefig(out / f"{name}.png", bbox_inches="tight")
    return [out / f"{name}.png" for name in made]
