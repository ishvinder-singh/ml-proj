"""The results page: one self-contained HTML file built from reports/tables, reports/figures,
reports/findings.md and reports/results_log.csv.

    from pipeline import report
    report.log_iteration(tables, log_path, "what changed")   # add this run's headline to the log
    report.write(reports_dir)                                 # rebuild reports/results.html

Tables, figures and log are regenerated or appended by code; findings.md is written by hand each
iteration. Everything shown is an aggregate over cohorts: no student rows reach the page.
"""

from __future__ import annotations

import base64
import html
import re
from datetime import date
from pathlib import Path

import pandas as pd

from . import evaluate

BEST = "final"
HEADLINE = {"variant": "strict", "target": "score", "scheme": "all_prior", "feature_set": "combined",
            "scaling": "rank_hw"}
CHECKPOINTS = {"early": "2nd homework deadline", "pre_midterm": "Before midterm",
               "post_midterm": "Midterm graded", "pre_final": "Before final"}
MODELS = {"mean": "Training mean", "hw_count": "Homework count", "ridge_counts": "Ridge, click counts",
          "ridge": "Ridge", "lasso": "Lasso", "rf": "Random forest", "lgbm": "LightGBM",
          "lgbm_huber": "LightGBM, Huber loss", "hurdle": "Hurdle", "ensemble": "Ensemble: ridge + RF + LightGBM",
          "ensemble_hurdle": "Ensemble: hurdle + RF + LightGBM",
          "final": "Final: hurdle + RF + LightGBM on points still to come"}
# Proposal targets, judged before the midterm: (metric, threshold, label)
TARGETS = [("mae_gain", 0.25, "Error cut vs mean ≥ 25%"), ("letter_within1", 0.75, "Letter within one ≥ 75%"),
           ("auc_at_risk", 0.85, "At-risk AUC ≥ 0.85"), ("recall_share", 0.70, "At-risk recall ≥ 0.70")]
LOG_COLUMNS = ["date", "change", "model", *[f"mae_{c}" for c in CHECKPOINTS], "auc_pre_midterm",
               "recall_pre_midterm", "within1_pre_midterm"]
FIGURES = [
    ("q2_mae_by_checkpoint.png", "Q2. Prediction error at each checkpoint"),
    ("q2_at_risk_auc.png", "Q2. Finding at-risk students"),
    ("q2_feature_sets.png", "Q2. Clicks, homework, or both"),
    ("q3_cohort_offset.png", "Q3. Whole-cohort offset per test year"),
    ("q3_shap_by_period.png", "Q3. What the model relies on, early vs late cohorts"),
    ("q3_homework_vs_exam.png", "Q3. Homework and exam marks"),
    ("q1_events_per_student.png", "Q1. Activity per student by year"),
    ("q1_weekly_by_period.png", "Q1. Weekly activity by teaching period"),
]


def select(table: pd.DataFrame, **settings) -> pd.DataFrame:
    """Rows of a predictions or metrics table in the headline configuration. `settings` replace
    headline settings or add filters such as model="ridge"; a setting given as None is not filtered."""
    for k, v in (HEADLINE | settings).items():
        if v is not None:
            table = table[table[k] == v]
    return table


def headline(metrics: pd.DataFrame, model: str = BEST, **settings) -> pd.DataFrame:
    """Rows of `metrics` (metrics_mean.csv) for `model` in the headline configuration, indexed by checkpoint."""
    return select(metrics, model=model, **settings).set_index("checkpoint").reindex(list(CHECKPOINTS))


def log_iteration(tables: Path, log_path: Path, change: str, model: str = BEST) -> pd.DataFrame:
    """Append this run's headline numbers to the log. A run whose numbers and change text equal the
    last row's is not added twice."""
    h = headline(pd.read_csv(tables / "metrics_mean.csv"), model)
    row = {"date": date.today().isoformat(), "change": change, "model": model,
           **{f"mae_{c}": round(h.at[c, "mae"], 2) for c in CHECKPOINTS},
           "auc_pre_midterm": round(h.at["pre_midterm", "auc_at_risk"], 3),
           "recall_pre_midterm": round(h.at["pre_midterm", "recall_share"], 3),
           "within1_pre_midterm": round(h.at["pre_midterm", "letter_within1"], 3)}
    log = pd.read_csv(log_path) if log_path.is_file() else pd.DataFrame(columns=LOG_COLUMNS)
    if len(log):
        last = log.iloc[-1]
        if last["change"] == change and all(abs(float(last[k]) - row[k]) < 1e-9 for k in LOG_COLUMNS[3:]):
            return log
    new = pd.DataFrame([row])[LOG_COLUMNS]
    log = pd.concat([log, new], ignore_index=True) if len(log) else new
    log.to_csv(log_path, index=False)
    return log


# ---------------------------------------------------------------- formatting

def _e(s) -> str:
    return html.escape(str(s))


def _pct(x) -> str:
    return "–" if pd.isna(x) else f"{100 * x:.0f}%"


def _num(x, d=1) -> str:
    return "–" if pd.isna(x) else f"{x:.{d}f}"


def _signed(x, d=1) -> str:
    return "–" if pd.isna(x) else f"{x:+.{d}f}".replace("-", "−")


def _inline(s: str) -> str:
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", _e(s))
    return re.sub(r"`(.+?)`", r"<code>\1</code>", s)


class _Html:
    """HTML built line by line: an open paragraph and a stack of open lists."""

    def __init__(self):
        self.out: list[str] = []
        self.para: list[str] = []
        self.depth = 0

    def flush(self):
        if self.para:
            self.out.append(f"<p>{_inline(' '.join(self.para))}</p>")
            self.para.clear()

    def close_lists(self, to: int = 0):
        while self.depth > to:
            self.out.append("</li></ul>")
            self.depth -= 1

    def item(self, indent: str, content: str):
        self.flush()
        level = len(indent) // 2 + 1
        if level > self.depth:
            self.out.extend(["<ul><li>"] * (level - self.depth))
            self.depth = level
        else:
            self.close_lists(level)
            self.out.append("</li><li>")
        self.out.append(_inline(content))

    def heading(self, line: str):
        self.flush()
        self.close_lists()
        level = min(len(line) - len(line.lstrip("#")) + 1, 4)
        self.out.append(f"<h{level}>{_inline(line.lstrip('#').strip())}</h{level}>")

    def line(self, line: str):
        if bullet := re.match(r"^( *)- (.*)$", line):
            self.item(*bullet.groups())
        elif self.depth and line.startswith("  ") and line.strip():
            self.out.append(" " + _inline(line.strip()))            # continuation of a bullet
        elif line.startswith("#"):
            self.heading(line)
        elif not line.strip():
            self.flush()
            self.close_lists()
        else:
            self.close_lists()
            self.para.append(line.strip())

    def html(self) -> str:
        self.flush()
        self.close_lists()
        return "\n".join(self.out)


def markdown(text: str) -> str:
    """The small Markdown subset findings.md uses: ## and ### headings, paragraphs, '-' bullets
    nested by two spaces, **bold**, `code`."""
    doc = _Html()
    for raw in text.splitlines():
        doc.line(raw.rstrip())
    return doc.html()


def _table(head: list[str], rows: list[list[str]], cls: str = "") -> str:
    th = "".join(f"<th>{h}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="scroll"><table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


# ---------------------------------------------------------------- sections

def _headline_section(h: pd.DataFrame) -> str:
    rows = [[CHECKPOINTS[c], _num(r["mae"]), _pct(r["mae_gain"]), _pct(r["letter_exact"]), _pct(r["letter_within1"]),
             _num(r["auc_at_risk"], 2), _num(r["auc_dropout"], 2), _num(r["auc_fail"], 2),
             f"{_num(r['recall_share'], 2)} / {_num(r['precision_share'], 2)}"] for c, r in h.iterrows()]
    table = _table(["Prediction made", "Avg error (points)", "Error cut vs mean", "Letter exact",
                    "Letter within one", "At-risk AUC", "Dropout AUC", "Fail-vs-pass AUC", "Recall / precision"],
                   rows, "num")
    pm = h.loc["pre_midterm"]
    chips = []
    for metric, limit, label in TARGETS:
        ok = pm[metric] >= limit
        value = _num(pm[metric], 2) if metric.startswith(("auc", "recall")) else _pct(pm[metric])
        chips.append(f'<li class="chip {"ok" if ok else "miss"}"><span class="mark">{"Met" if ok else "Missed"}'
                     f'</span>{_e(label)} <b>{value}</b></li>')
    return (f"{table}<h3>Proposal targets, before the midterm</h3><ul class=\"chips\">{''.join(chips)}</ul>")


def _with_change(row: pd.Series, prev: pd.Series | None, col: str, digits: int = 2) -> str:
    """The value, and its change from the previous logged run (lower is better)."""
    v = float(row[col])
    if prev is None:
        return _num(v, digits)
    delta = v - float(prev[col])
    tone = "better" if delta < -1e-9 else "worse" if delta > 1e-9 else "same"
    return f'{_num(v, digits)} <span class="delta {tone}">{_signed(delta, digits)}</span>'


def _log_section(log: pd.DataFrame) -> str:
    if log.empty:
        return "<p class=\"muted\">No iterations logged yet.</p>"
    rows = []
    for i in range(len(log) - 1, -1, -1):
        r = log.iloc[i]
        prev = log.iloc[i - 1] if i else None
        rows.append([_e(r["date"]), _e(r["change"]), _e(MODELS.get(r["model"], r["model"])),
                     *[_with_change(r, prev, f"mae_{c}") for c in CHECKPOINTS], _num(float(r["auc_pre_midterm"]), 3),
                     _num(float(r["recall_pre_midterm"]), 2), _pct(float(r["within1_pre_midterm"]))])
    return _table(["Date", "Change", "Model", *[f"Error, {v.lower()}" for v in CHECKPOINTS.values()],
                   "AUC before midterm", "Recall before midterm", "Within one before midterm"], rows, "num log")


def _wins_over_ridge(by_cohort: pd.DataFrame, models) -> dict[tuple[str, str], tuple[int, int]]:
    """(model, checkpoint) -> (test cohorts where the model beats ridge, test cohorts)."""
    present = set(by_cohort["model"])
    out = {}
    for model in [m for m in models if m != "ridge" and m in present and "ridge" in present]:
        for r in evaluate.wins(by_cohort, model).itertuples():
            out[model, r.checkpoint] = (int(r.wins), int(r.cohorts))
    return out


def _mae_cell(mae: float, lowest: bool, wins: tuple[int, int] | None) -> str:
    v = _num(mae, 2)
    if lowest:
        v = f"<strong>{v}</strong>"
    if wins:
        v += f' <span class="wins {"pass" if wins[0] >= evaluate.KEEP_WINS else ""}">{wins[0]}/{wins[1]}</span>'
    return v


def _models_section(metrics: pd.DataFrame, by_cohort: pd.DataFrame) -> str:
    mae = select(metrics).pivot_table(index="model", columns="checkpoint", values="mae")
    mae = mae.reindex(index=[k for k in MODELS if k in mae.index], columns=list(CHECKPOINTS))
    wins = _wins_over_ridge(select(by_cohort), mae.index)
    lowest = mae.idxmin()
    rows = [[_e(MODELS[model]), *(_mae_cell(r[c], model == lowest[c], wins.get((model, c))) for c in CHECKPOINTS)]
            for model, r in mae.iterrows()]
    return _table(["Model", *CHECKPOINTS.values()], rows, "num models")


def _offset_section(offset: pd.DataFrame, model: str = BEST) -> str:
    o = offset[(offset["model"] == model) & offset["checkpoint"].isin(["pre_midterm", "post_midterm"])]
    rows = []
    for (cp, year), r in o.set_index(["checkpoint", "year"]).sort_index(level=[0, 1], ascending=[False, True]).iterrows():
        rows.append([CHECKPOINTS[cp], str(year), _num(r["true_mean"]), _num(r["pred_mean"]), _signed(r["offset"]),
                     _num(r["mae"]), _num(r["mae_without_offset"]), _num(r.get("mae_in_cohort"))])
    return _table(["Prediction made", "Test cohort", "True mean", "Predicted mean", "Offset", "Avg error",
                   "Error without offset", "Trained on own cohort"], rows, "num")


def _figures_section(fig_dir: Path) -> str:
    items = []
    for name, caption in FIGURES:
        p = fig_dir / name
        if p.is_file():
            data = base64.b64encode(p.read_bytes()).decode()
            items.append(f'<figure><img src="data:image/png;base64,{data}" alt="{_e(caption)}" loading="lazy">'
                         f"<figcaption>{_e(caption)}</figcaption></figure>")
    return f'<div class="figs">{"".join(items)}</div>'


# ---------------------------------------------------------------- page

def page(reports: Path, model: str = BEST) -> str:
    tables = reports / "tables"
    metrics = pd.read_csv(tables / "metrics_mean.csv")
    by_cohort = pd.read_csv(tables / "metrics_by_cohort.csv")
    h = headline(metrics, model)
    log_path = reports / "results_log.csv"
    log = pd.read_csv(log_path) if log_path.is_file() else pd.DataFrame(columns=LOG_COLUMNS)
    findings = reports / "findings.md"
    offset = tables / "q3_offset.csv"
    run_day = date.fromtimestamp((tables / "metrics_mean.csv").stat().st_mtime).isoformat()
    baseline = headline(metrics, "mean").at["pre_midterm", "mae"]
    sections = [
        ("headline", "Headline", f"<p class=\"lede\">{_e(MODELS.get(model, model))}. Mean over test cohorts "
                                 f"2022–2026; each cohort is predicted by a model trained only on earlier cohorts. "
                                 f"The training-mean baseline is off by {_num(baseline)} points.</p>"
                                 + _headline_section(h)),
        ("iterations", "Iterations", "<p class=\"lede\">Newest first. The small number is the change from the "
                                     "previous iteration; lower error is better.</p>" + _log_section(log)),
    ]
    if findings.is_file():
        sections.append(("findings", "Findings", markdown(findings.read_text())))
    sections.append(("models", "Models compared", "<p class=\"lede\">Average error in points. Bold is the "
                     "lowest per checkpoint. The tag counts test cohorts where the model beats ridge; a model is "
                     f"kept only at {evaluate.KEEP_WINS} of {len(evaluate.TEST_YEARS)} or more.</p>"
                     + _models_section(metrics, by_cohort)))
    if offset.is_file():
        sections.append(("offset", "Cohort offset", "<p class=\"lede\">Offset is the cohort's mean predicted minus "
                         "true score. Removing it leaves the error from ranking students wrongly.</p>"
                         + _offset_section(pd.read_csv(offset), model)))
    sections.append(("figures", "Figures", _figures_section(reports / "figures")))
    nav = "".join(f'<a href="#{k}">{_e(t)}</a>' for k, t, _ in sections)
    body = "".join(f'<section id="{k}"><h2>{_e(t)}</h2>{c}</section>' for k, t, c in sections)
    logged = f"{len(log)} iteration{'' if len(log) == 1 else 's'} logged"
    return TEMPLATE.format(nav=nav, body=body, run_day=run_day, logged=logged)


def write(reports: Path, model: str = BEST) -> Path:
    out = reports / "results.html"
    out.write_text(page(reports, model))
    return out


TEMPLATE = """<!DOCTYPE html>
<title>TCS Moodle Results</title>
<meta name="claude:search" content="Results report for a machine learning project on eight years of Moodle logs and grades from a university course. Tables and charts show prediction error at four checkpoints, letter-grade accuracy, at-risk detection, transfer between yearly cohorts and activity trends, with an iteration log.">
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&family=Space+Grotesk:wght@500;600&display=swap">
<style>
/* One reading column; wide tables scroll inside their own box. Figures sit on their own light surface. */
:root {{
  --bg: #fcfcfb; --surface: #f3f2ee; --fg: #0b0b0b; --muted: #52514e; --faint: #898781; --line: #dddcd4;
  --accent: #2a78d6; --good: #1a7f55; --good-bg: #e3f3eb; --bad: #b4521f; --bad-bg: #fbeadf;
  --display: "Space Grotesk", "Helvetica Neue", Arial, sans-serif;
  --body: "IBM Plex Sans", "Helvetica Neue", Arial, sans-serif;
  --mono: "IBM Plex Mono", ui-monospace, Menlo, monospace;
}}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{
  --bg: #121211; --surface: #1c1c1a; --fg: #ecebe6; --muted: #b3b2ab; --faint: #85847d; --line: #34332f;
  --accent: #6aa5ee; --good: #5fc796; --good-bg: #16302a; --bad: #f09a6b; --bad-bg: #3a2418; color-scheme: dark; }} }}
:root[data-theme="dark"] {{
  --bg: #121211; --surface: #1c1c1a; --fg: #ecebe6; --muted: #b3b2ab; --faint: #85847d; --line: #34332f;
  --accent: #6aa5ee; --good: #5fc796; --good-bg: #16302a; --bad: #f09a6b; --bad-bg: #3a2418; color-scheme: dark; }}
body {{ background: var(--bg); color: var(--fg); font: 15px/1.55 var(--body); }}
.wrap {{ max-width: 1080px; margin: 0 auto; padding-block: 40px 64px;
  padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)); }}
header {{ display: grid; gap: 6px; padding-bottom: 20px; border-bottom: 1px solid var(--line); }}
.eyebrow {{ font: 500 12px/1 var(--mono); letter-spacing: .08em; text-transform: uppercase; color: var(--faint); }}
h1 {{ font: 600 clamp(26px, 4vw, 36px)/1.15 var(--display); margin: 0; text-wrap: balance; }}
.meta {{ color: var(--muted); max-width: 70ch; margin: 0; }}
nav {{ display: flex; flex-wrap: wrap; gap: 4px 18px; padding: 14px 0 0; }}
nav a {{ color: var(--accent); text-decoration: none; font-weight: 500; }}
nav a:hover, nav a:focus-visible {{ text-decoration: underline; }}
section {{ padding-top: 40px; display: grid; gap: 12px; min-width: 0; }}
h2 {{ font: 600 22px/1.2 var(--display); margin: 0; }}
h3 {{ font: 600 16px/1.3 var(--display); margin: 18px 0 0; }}
h4 {{ font: 600 15px/1.3 var(--body); margin: 12px 0 0; }}
p, li {{ max-width: 75ch; }}
p {{ margin: 0; }}
.lede, .muted {{ color: var(--muted); }}
ul {{ margin: 0; padding-left: 20px; display: grid; gap: 4px; }}
ul ul {{ margin-top: 4px; }}
code {{ font: 13px var(--mono); background: var(--surface); padding: 1px 4px; border-radius: 3px; }}
.scroll {{ overflow-x: auto; border: 1px solid var(--line); border-radius: 6px; }}
table {{ border-collapse: collapse; width: 100%; font-size: 14px; }}
th, td {{ padding: 8px 12px; text-align: left; border-bottom: 1px solid var(--line); vertical-align: top; }}
th {{ font: 500 12px/1.3 var(--body); color: var(--muted); background: var(--surface); }}
tbody tr:last-child td {{ border-bottom: 0; }}
table.num td:not(:first-child) {{ font-family: var(--mono); font-variant-numeric: tabular-nums; white-space: nowrap; }}
table.log td:nth-child(2) {{ font-family: var(--body); white-space: normal; min-width: 220px; }}
table.log td:nth-child(3) {{ font-family: var(--body); white-space: normal; }}
.delta {{ font-size: 12px; }}
.delta.better {{ color: var(--good); }} .delta.worse {{ color: var(--bad); }} .delta.same {{ color: var(--faint); }}
.wins {{ font-size: 11px; color: var(--faint); border: 1px solid var(--line); border-radius: 3px; padding: 0 4px; }}
.wins.pass {{ color: var(--good); border-color: currentColor; }}
.chips {{ list-style: none; padding: 0; display: flex; flex-wrap: wrap; gap: 8px; }}
.chip {{ display: flex; align-items: center; gap: 8px; padding: 6px 10px; border-radius: 6px; font-size: 14px; }}
.chip b {{ font-family: var(--mono); font-weight: 500; }}
.chip .mark {{ font: 600 11px/1 var(--mono); letter-spacing: .06em; text-transform: uppercase; }}
.chip.ok {{ background: var(--good-bg); }} .chip.ok .mark {{ color: var(--good); }}
.chip.miss {{ background: var(--bad-bg); }} .chip.miss .mark {{ color: var(--bad); }}
.figs {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 460px), 1fr)); gap: 16px; }}
figure {{ margin: 0; background: #fcfcfb; border: 1px solid var(--line); border-radius: 6px; padding: 10px; min-width: 0; }}
figure img {{ display: block; width: 100%; height: auto; }}
figcaption {{ color: #52514e; font-size: 13px; padding-top: 6px; }}
footer {{ margin-top: 48px; padding-top: 16px; border-top: 1px solid var(--line); color: var(--faint); font-size: 13px; }}
</style>
<div class="wrap">
<header>
  <span class="eyebrow">University of Tartu · Moodle logs 2019–2026</span>
  <h1>Theoretical Computer Science: predicting final results</h1>
  <p class="meta">Built from the pipeline run of {run_day}. {logged}. Scores are out of 100;
  a missing grade counts as 0. Aggregates only: no student rows.</p>
  <nav>{nav}</nav>
</header>
{body}
<footer>Generated by <code>scripts/results_page.py</code> from <code>reports/tables</code>, <code>reports/figures</code>,
<code>reports/findings.md</code> and <code>reports/results_log.csv</code>.</footer>
</div>
"""
