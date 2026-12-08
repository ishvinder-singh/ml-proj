# Ishvinder's implementation

Predicting the final course result from Moodle activity (question 2), how activity changed (question 1) and whether
models trained on earlier cohorts hold for later ones (question 3). Built on the shared loader, `tcs.load`.

**Final version: [`final_code/p2_final.ipynb`](final_code/p2_final.ipynb).** All three questions in one notebook that
needs nothing but `tcs.load`: predicted score and letter (A–F) for every test student at four checkpoints, the
transfer comparison, and the activity tests. Under a minute on a laptop. The modules below are the long-form version
it was distilled from; `run_all.py` scores the same final model (`final`) against every alternative.

```bash
uv run python notebooks/ishvinder/scripts/run_all.py           # raw data -> features, predictions, tables, figures, page (10 min)
uv run python notebooks/ishvinder/scripts/run_all.py --quick   # smoke test: 3 models, 20 s, output in reports/quick/
uv run python notebooks/ishvinder/scripts/results_page.py --log "what changed"   # add the run to the results page log
uv run pytest notebooks/ishvinder/tests                        # the real-data tests skip when the dataset is absent
uv run pytest -m slow                                          # also run_all.py --quick and every notebook here (1.5 min)
uv run jupyter lab notebooks/ishvinder                         # the notebooks; in VS Code, pick the .venv kernel
```

Work in the question notebooks: they call the modules in `pipeline/` and draw tables and figures inline. Code that
the full run or another notebook needs goes into a module; the setup cell's autoreload picks up an edit without a
kernel restart.

```python
sys.path.insert(0, str(paths.REPO_ROOT / "notebooks" / "ishvinder"))   # in a notebook, after the setup cell
from pipeline import clean, homework, targets, features, evaluate, trends
ev = clean.events()                          # events + action, category, course_week, is_exam, countable
hw = homework.table()                        # one row per student-year and homework, Quiz or Assignment
T  = targets.table()                         # score, outcome, at_risk, dropout (843 graded student-years)
X  = features.build("pre_midterm")           # one row per student-year; nothing after the cutoff gets in
preds = evaluate.run("ridge", X, T)          # train on earlier cohorts, test on 2022..2026
evaluate.average(evaluate.summarise(preds))  # MAE, letter accuracy, AUC split into dropout and fail
trends.period_tests()                        # question 1: tests across the four periods
```

| Module | Does |
|---|---|
| `clean` | Makes events comparable across years: action, category, course week, exam and Moodle-written rows flagged |
| `homework` | One homework table for both Moodle tools, with submission time and the time each score became visible |
| `targets` | Course score, outcome, at-risk and dropout labels |
| `checkpoints` | `early`, `pre_midterm`, `post_midterm`, `pre_final` -> one cutoff timestamp per cohort |
| `features` | Activity, homework, midterm and context features as of a cutoff |
| `models` | Named estimators, cohort-wise scaling, cohort-wise hyperparameter search, hurdle model |
| `evaluate` | Walk-forward schemes, metrics, bootstrap intervals |
| `trends` | Question 1 tables and tests; homework-to-exam link per year |
| `drift` | Question 3: cohort offset vs ordering error, feature correlations per year, SHAP by period |
| `figures` | Report figures: each function takes a table and returns the figure; `all_figures` writes them as PNG |
| `synth` | Synthetic dataset in the real format, for tests |



```text
notebooks/ishvinder/
├── pipeline/             the modules above (a package; `HOME` is this folder)
├── scripts/              run_all.py, results_page.py, build_event_actions.py
├── mappings/             event_actions.csv: (component, event name) -> action, hand-edited
├── reports/              tables/, figures/, results.html, findings.md (hand-written), results_log.csv
├── tests/                pipeline tests on a synthetic dataset, plus real-data checks
├── final_code/p2_final.ipynb   the whole project in one notebook
├── q1_activity_trends.ipynb, q2_prediction.ipynb, q3_drift.ipynb   one per research question, computed live
├── run_pipeline.ipynb    shows the last full run's results; optional tests and smoke run
└── 01_data_walkthrough.ipynb
```

Full runs belong on a laptop: about 10 minutes there, about 2 hours on Colab's free runtime. In `run_pipeline.ipynb`,
`RUN = True` runs the tests (2 minutes on Colab) and the smoke run.
