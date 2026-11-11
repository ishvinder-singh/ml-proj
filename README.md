# P2 · Longitudinal changes in Moodle activity (TCS, 2019–2026)

Shared code is the `tcs` Python package in `src/tcs/`. Notebooks import it; they don't define shared helpers.

```python
from tcs import load
events = load.events()                       # all 8 years, 972,372 rows, ~0.1 s
events = load.events([2024, 2025], role="student", columns=["event_time", "actor_id", "event_name"])
grades, cal, runs = load.grades(), load.calendar(), load.course_runs()
load.check_dataset()                         # row counts vs manifest.csv
```

Every table has an integer `year` column. All timestamps are timezone-aware `Europe/Tallinn`.

## Pipeline

```bash
uv run python scripts/run_all.py     # raw dataset -> features, predictions, tables, figures (about 10 min)
uv run pytest                        # 103 tests; the real-data ones skip when the dataset is absent
```

```python
from tcs import clean, homework, targets, features, evaluate, trends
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
| `figures` | Report figures from `reports/tables/` |
| `synth` | Synthetic dataset in the real format, for tests |

Plan: `docs/SPEC.md`. Why each technique was chosen: `docs/DECISIONS.md`. Result tables: `reports/tables/`. Figures: `reports/figures/`.

## Layout

```text
ml-proj/
├── tcs_dataset/          raw dataset as received. Read-only, never edited, NOT in git
├── data/                 generated tables, NOT in git (rebuild from code)
│   ├── interim/            cleaned events: + category, course_week, hours_to_deadline
│   └── processed/          model-ready: features_<checkpoint>.parquet, targets.parquet
├── mappings/             hand-edited CSVs (event name → action). In git, reviewed in PRs
├── src/tcs/              shared code (see Pipeline)
├── docs/                 SPEC.md, DECISIONS.md
├── notebooks/
│   ├── 00_tutorial.ipynb             start here: project structure and data operations
│   ├── 00_template_load_data.ipynb   copy this to start a new notebook
│   ├── run_pipeline.ipynb            runs scripts/run_all.py on Colab or locally and shows the results
│   ├── ishvinder/ cris/ shuji/ karthik/   personal notebooks: only the owner edits these
│   └── q1_trends.ipynb, q2_models.ipynb, ...   final notebooks behind the report (added later)
├── reports/tables/       metric and trend tables written by run_all.py (aggregates only)
├── reports/figures/      plots that go into the report and slides
├── reports/results.html  shareable results page: scripts/results_page.py --log "what changed" after each iteration
├── reports/findings.md   the page's findings text, edited by hand each iteration
├── reports/results_log.csv  one row of headline numbers per logged iteration
├── scripts/snapshot.py   copies changed files into uploads/<date_time>/ for uploading to Drive
├── uploads/              those snapshots, NOT in git
└── tests/                pytest; later also synthetic-data fixtures
```

Notebook rules:
- **Your own work goes in your folder**, e.g. `notebooks/shuji/01_event_names.ipynb`. Nobody edits
  another person's folder, so nothing gets overwritten, on Drive or in git.
- **Final notebooks sit at the top of `notebooks/`**, one per question. They reproduce the report's numbers
  and figures from start to end. Each has one owner, and changes go through review.
- **Code used by more than one notebook moves into `src/tcs/`**. Notebooks never import from each other.

Format rules:
- **Raw files stay as they are.** The dataset is already one folder per year with the same columns,
  and is small (12 MB), so there is nothing to gain from converting or merging it on disk.
- **Anything we generate is Parquet.** It keeps dtypes and the timezone; CSV loses both.
- **CSV only for small tables that people edit by hand** (mappings), because they diff well in git.

## Local setup (once)

1. Install [uv](https://docs.astral.sh/uv/) and clone the repo.
2. Put the unzipped dataset at `ml-proj/tcs_dataset/` (or set `TCS_DATA_DIR=/path/to/tcs_dataset`).
3. `uv sync`. This creates `.venv` with Python 3.12 and every package, versions locked in `uv.lock`.
4. `uv run nbstripout --install`. This strips notebook outputs on commit, so no student rows get into git.
5. `uv run pytest`. All tests pass means your copy of the data is complete.
6. Open notebooks in VS Code or `uv run jupyter lab`, using the `.venv` kernel.

## Colab without git (fallback: set `CODE_SOURCE = "drive"`)

1. In Google Drive, create `MyDrive/ml-proj/` and upload `src/` (the whole folder) and `tcs_dataset/` into it.
   Leave out `.venv/`, which is large and Colab doesn't need it.
2. Upload a notebook (e.g. `notebooks/00_template_load_data.ipynb`) and open it with Colab.
   Set `CODE_SOURCE = "drive"` in the first cell, so it mounts Drive and imports `tcs` from `MyDrive/ml-proj/src`.
3. After changing code locally, run `python3 scripts/snapshot.py`. It copies every file that changed since the
   last snapshot into `uploads/<date_time>/`, keeping folder paths, and `CHANGES.txt` there says which Drive
   folder each file goes to. Upload the files into those folders (Drive asks to replace them; say yes).
   Upload files, not folders: Drive does not merge folders, it makes a second one with the same name.
   Then re-run your cell. `%autoreload` picks up the change. If it doesn't, use *Runtime → Restart session*.

   `--dry-run` lists the changes without copying, `--all` copies every file, and `python3 scripts/snapshot.py src`
   looks only inside `src/`. Notebooks are copied without outputs. The first run copies everything.

To run the whole pipeline on Colab, `MyDrive/ml-proj/` needs `src/`, `scripts/`, `mappings/`, `tests/`,
`reports/findings.md` and `tcs_dataset/`. Open `notebooks/run_pipeline.ipynb` and run all cells: tests first,
then a quick run (43 minutes on Colab's free runtime, 4 on a laptop; output in `reports/quick/`). `QUICK = False`
runs everything and rewrites `reports/`: about 2 hours on Colab, so run the full pipeline on a laptop. Student-level outputs go to `MyDrive/tcs_work/`, outside the shared folder.

Sharing with teammates: share the `ml-proj` Drive folder; each person adds a shortcut to it in My Drive.
Drive keeps no merge history, so two people editing the same `src/tcs` file overwrite each other. Agree who edits what.

## Colab with git (default; once per person)

1. Put `tcs_dataset/` in Drive: `MyDrive/tcs_dataset` or `MyDrive/<folder>/tcs_dataset`. Colab sees only My Drive,
   so for the team's shared folder: *Shared with me → Machine Learning Project →* right-click `ml-project` *→ Organize
   → Add shortcut → My Drive*. A shortcut to `Machine Learning Project` puts the dataset two levels down, where the
   code does not look.
2. Create a GitHub fine-grained token: *Settings → Developer settings → Fine-grained tokens*, repository access
   to this repo only, permission *Contents: Read-only*. In Colab, open the key icon (Secrets), add it as
   `GITHUB_TOKEN`, and turn on notebook access.
3. Open a notebook with *File → Upload notebook* (it is saved to `MyDrive/Colab Notebooks/`). *File → Open notebook
   → GitHub* also works but asks to authorize Colab with read and write access to all your private repos.
   The first cell (`CODE_SOURCE = "github"`) mounts Drive,
   clones the repo into `/content/ml-proj` on the first run, and on every run fetches and moves to the latest
   commit of `BRANCH`. `BRANCH = "main"` is the reviewed code; set a working branch such as `"dev-ish"` to test it.
   Edits made to the clone inside Colab are discarded on the next run: change code locally and push.
4. Colab commits skip the nbstripout filter. Before *File → Save a copy in GitHub*, turn on
   *Edit → Notebook settings → Omit code cell output when saving*.

Colab is for the GRU/GPU work and for anyone without a local setup. Laptops handle everything else.

## Working together

- `main` is the version the team runs. Work happens on personal branches (Ishvinder: `dev-ish`) and is merged
  into `main` when a version is ready. Changes to shared code in `src/tcs/` go through a PR another teammate reviews.
- Notebooks: one owner each, which avoids `.ipynb` merge conflicts. Start from `00_template_load_data.ipynb`.
- Once a second notebook needs a function, move it into `src/tcs/` and add a test.
- The template cell runs `%autoreload 2`, so edits to `src/tcs/` take effect without restarting the kernel.
