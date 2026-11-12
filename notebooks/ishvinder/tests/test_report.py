"""Results page: built from aggregate tables, log appends once per change."""

import itertools

import pandas as pd

from pipeline import report


def _tables(root, mae_best=14.0, mae_mean=20.0):
    tables = root / "tables"
    tables.mkdir(parents=True)
    rows, cohort_rows = [], []
    for cp, model in itertools.product(report.CHECKPOINTS, ["mean", "ridge", report.BEST]):
        mae = {"mean": mae_mean, "ridge": 15.0, report.BEST: mae_best}[model]
        rows.append({**report.HEADLINE, "checkpoint": cp, "model": model, "mae": mae, "mae_gain": 0.3,
                     "letter_exact": 0.3, "letter_within1": 0.76, "auc_at_risk": 0.88, "auc_dropout": 0.95,
                     "auc_fail": 0.77, "recall_share": 0.65, "precision_share": 0.6})
        for year in range(2022, 2027):
            cohort_rows.append({**report.HEADLINE, "checkpoint": cp, "model": model, "year": year, "mae": mae})
    pd.DataFrame(rows).to_csv(tables / "metrics_mean.csv", index=False)
    pd.DataFrame(cohort_rows).to_csv(tables / "metrics_by_cohort.csv", index=False)
    return tables


def test_page_shows_headline_and_targets(tmp_path):
    _tables(tmp_path)
    (tmp_path / "findings.md").write_text("## Q1\n\n- a **bold** point\n  - nested\n")
    html = report.page(tmp_path)
    assert "<td>14.0</td>" in html
    assert 'class="chip ok"' in html and 'class="chip miss"' in html      # within-one met, recall missed
    assert "<strong>bold</strong>" in html and html.count("<ul>") >= 2
    assert '<span class="wins pass">5/5</span>' in html


def test_page_states_the_baseline_error_from_the_tables(tmp_path):
    _tables(tmp_path, mae_mean=18.34)
    assert "The training-mean baseline is off by 18.3 points." in report.page(tmp_path)


def test_log_appends_once_per_change(tmp_path):
    tables = _tables(tmp_path)
    log_path = tmp_path / "results_log.csv"
    report.log_iteration(tables, log_path, "first")
    report.log_iteration(tables, log_path, "first")
    assert len(pd.read_csv(log_path)) == 1
    report.log_iteration(tables, log_path, "second")
    log = pd.read_csv(log_path)
    assert list(log["change"]) == ["first", "second"]
    assert list(log.columns) == report.LOG_COLUMNS


def test_markdown_escapes_html():
    assert "&lt;script&gt;" in report.markdown("p < 0.001 <script>")


def test_log_shows_each_iteration_against_the_one_before(tmp_path):
    log_path = tmp_path / "results_log.csv"
    report.log_iteration(_tables(tmp_path), log_path, "first run")
    report.log_iteration(_tables(tmp_path / "next", mae_best=13.5), log_path, "second run")
    html = report.page(tmp_path)
    assert html.index("second run") < html.index("first run")           # newest first
    assert html.count('<span class="delta better">−0.50</span>') == len(report.CHECKPOINTS)
    assert "2 iterations logged" in html
