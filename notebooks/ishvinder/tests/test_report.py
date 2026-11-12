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
    assert '<span class="wins pass">5/5</span>' in html and '<span class="wins ">0/5</span>' in html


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


def test_markdown_structure():
    text = "## Q1\n\nPara one\nstill para.\n\n- a\n- b\n    - deep\n  more of deep\n- c\n\n### Sub"
    assert report.markdown(text).split("\n") == [
        "<h3>Q1</h3>", "<p>Para one still para.</p>", "<ul><li>", "a", "</li><li>", "b", "<ul><li>", "<ul><li>",
        "deep", " more of deep", "</li></ul>", "</li></ul>", "</li><li>", "c", "</li></ul>", "<h4>Sub</h4>"]


def test_log_compares_a_run_with_the_last_row_only(tmp_path):
    log_path = tmp_path / "results_log.csv"
    first, second = _tables(tmp_path), _tables(tmp_path / "next", mae_best=13.5)
    report.log_iteration(first, log_path, "same text")
    report.log_iteration(second, log_path, "same text")                 # new numbers: logged
    report.log_iteration(second, log_path, "same text")                 # same as the last row: not logged
    assert len(pd.read_csv(log_path)) == 2


def test_unchanged_numbers_show_as_same(tmp_path):
    log_path = tmp_path / "results_log.csv"
    report.log_iteration(_tables(tmp_path), log_path, "one")
    html = report.page(tmp_path)
    assert "1 iteration logged" in html
    report.log_iteration(tmp_path / "tables", log_path, "two")
    assert report.page(tmp_path).count('<span class="delta same">+0.00</span>') == len(report.CHECKPOINTS)


def test_targets_met_at_exactly_the_limit_and_four_wins_keep_a_model(tmp_path):
    tables = _tables(tmp_path)
    m = pd.read_csv(tables / "metrics_mean.csv")
    m.loc[m["model"] == report.BEST, "letter_within1"] = 0.75
    m.to_csv(tables / "metrics_mean.csv", index=False)
    s = pd.read_csv(tables / "metrics_by_cohort.csv")
    s.loc[(s["model"] == report.BEST) & (s["year"] == 2026), "mae"] = 16.0          # loses one cohort to ridge
    s.to_csv(tables / "metrics_by_cohort.csv", index=False)
    html = report.page(tmp_path)
    assert 'class="chip ok"><span class="mark">Met</span>Letter within one ≥ 75% <b>75%</b>' in html
    assert '<span class="wins pass">4/5</span>' in html and "<td>30%</td>" in html
    assert "<strong>14.00</strong>" in html and "<strong>15.00" not in html     # bold: the lowest error only


def test_no_win_tags_without_ridge(tmp_path):
    tables = _tables(tmp_path)
    s = pd.read_csv(tables / "metrics_by_cohort.csv")
    s[s["model"] != "ridge"].to_csv(tables / "metrics_by_cohort.csv", index=False)
    assert 'class="wins' not in report.page(tmp_path)


def test_offset_section_signs_the_offset(tmp_path):
    tables = _tables(tmp_path)
    pd.DataFrame({"model": report.BEST, "checkpoint": ["post_midterm", "pre_midterm", "pre_midterm"],
                  "year": [2023, 2024, 2023], "true_mean": 60.0, "pred_mean": [58.5, 61.0, 63.24],
                  "offset": [-1.5, 1.0, 3.24], "mae": 12.0, "mae_without_offset": 10.0,
                  "mae_in_cohort": 9.0}).to_csv(tables / "q3_offset.csv", index=False)
    html = report.page(tmp_path)
    # Before the midterm first, then after it; years in order.
    assert html.index("<td>+3.2</td>") < html.index("<td>+1.0</td>") < html.index("<td>−1.5</td>")
