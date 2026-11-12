# P2 · Longitudinal changes in Moodle activity (TCS, 2019–2026)

The shared code is the loader: the `tcs` package in `src/tcs/` (`load.py`, `paths.py`). Each person's own
implementation, code included, lives in their folder under `notebooks/`.

```python
from tcs import load
events = load.events()                       # all 8 years, 972,372 rows, ~0.1 s
events = load.events([2024, 2025], role="student", columns=["event_time", "actor_id", "event_name"])
grades, cal, runs = load.grades(), load.calendar(), load.course_runs()
load.check_dataset()                         # row counts vs manifest.csv
```

Every table has an integer `year` column. All timestamps are timezone-aware `Europe/Tallinn`.

## Layout

```text
ml-proj/
├── tcs_dataset/          raw dataset as received. Read-only, never edited, NOT in git
├── data/                 tables our code generates (paths.work_dir()), NOT in git
├── src/tcs/              shared loader: load.py, paths.py
├── tests/                tests of the loader and of scripts/sync_drive.py
├── scripts/sync_drive.py pulls main into the team Drive folder (needs rclone)
└── notebooks/
    ├── 00_tutorial.ipynb             start here: project structure and data operations
    ├── 00_template_load_data.ipynb   copy this to start a new notebook
    ├── ishvinder/                    Ishvinder's implementation (see notebooks/ishvinder/README.md)
    └── cris/  shuji/  karthik/       each person's own work
```

Rules:
- **Your own work, code included, goes in your folder** `notebooks/<name>/`. Nobody edits another person's folder.
- **Code in your folder** sits next to your notebooks, e.g. a package `notebooks/<name>/<package>/`. A notebook imports
  it after the setup cell with `sys.path.insert(0, str(paths.REPO_ROOT / "notebooks" / "<name>"))`.
- **`src/tcs/` holds only what everyone uses.** Code moves there once a second person needs it, through a PR another
  teammate reviews. Notebooks never import from each other.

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

## Colab

Open any notebook in the team folder (*Shared with me → Machine Learning Project → ml-project → notebooks*) with Colab
and run the first cell. Google asks for access once per session; the cell then copies the folder (shared loader,
everyone's code, dataset; not the notebooks) into the runtime, about 30 seconds, and `from tcs import load` works as on
a laptop. Nothing else to set up. Files the code writes stay in the runtime and disappear with it.

The team folder is a copy of `main`: after each merge, Ishvinder runs `python3 scripts/sync_drive.py` (rclone; setup
in the script's docstring). Change code through git, not on Drive: a file git tracks, edited on Drive, stops the next
sync; outputs Colab saves into a notebook do not count. Files git does not track are left alone. Colab's
*File → Upload notebook* saves to `MyDrive/Colab Notebooks/`, which the team cannot see, so keep notebooks in
`ml-project/notebooks/<name>/`.

Colab is for the GRU/GPU work and for anyone without a local setup. Laptops handle everything else.

## Working together

- `main` is the version the team runs. Work happens on personal branches (Ishvinder: `dev-ish`) and is merged
  into `main` when a version is ready.
- Notebooks and personal code: one owner each, which avoids merge conflicts. Start from `00_template_load_data.ipynb`.
- The template cell runs `%autoreload 2`, so edits to imported code take effect without restarting the kernel.
