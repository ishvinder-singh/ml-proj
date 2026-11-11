"""Where the dataset and our generated files live, locally and on Colab.

Lookup order for the raw dataset (the unzipped `tcs_dataset/` folder):
  1. the `TCS_DATA_DIR` environment variable
  2. `<repo>/tcs_dataset`
  3. on Colab: `MyDrive/tcs_dataset`, or `MyDrive/<any folder>/tcs_dataset`
"""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
COLAB_DRIVE = Path("/content/drive/MyDrive")
IN_COLAB = "google.colab" in sys.modules

YEARS = list(range(2019, 2027))
TZ = "Europe/Tallinn"


def _looks_like_dataset(p: Path) -> bool:
    return (p / "manifest.csv").is_file() and (p / "data" / "course_runs.csv").is_file()


def data_dir() -> Path:
    """Root of the raw dataset (the folder that holds manifest.csv)."""
    candidates: list[Path] = []
    env = os.environ.get("TCS_DATA_DIR", "").strip()
    if env:
        p = Path(env).expanduser()
        # Also accept the parent folder or the inner data/ folder by mistake.
        candidates += [p, p / "tcs_dataset", p.parent]
    candidates.append(REPO_ROOT / "tcs_dataset")
    if COLAB_DRIVE.is_dir():
        candidates.append(COLAB_DRIVE / "tcs_dataset")
        candidates.extend(sorted(COLAB_DRIVE.glob("*/tcs_dataset")))

    for i, p in enumerate(candidates):
        if _looks_like_dataset(p):
            if env and i >= 3:
                warnings.warn(f"TCS_DATA_DIR={env!r} has no dataset; using {p} instead", stacklevel=2)
            return p
    tried = "\n  ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        "Could not find the tcs_dataset folder. Tried:\n  " + tried +
        "\nSet TCS_DATA_DIR to the folder that contains manifest.csv."
    )


def work_dir() -> Path:
    """Where we write generated tables (interim/processed). Never inside the raw dataset.

    Locally and on Colab: `<repo>/data`. With Google Drive mounted: `MyDrive/tcs_work`, so files survive a runtime reset.
    Override with `TCS_WORK_DIR`.
    """
    if env := os.environ.get("TCS_WORK_DIR", "").strip():
        root = Path(env).expanduser()
    elif COLAB_DRIVE.is_dir():
        root = COLAB_DRIVE / "tcs_work"
    else:
        root = REPO_ROOT / "data"
    for sub in ("interim", "processed"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root


def year_dir(year: int) -> Path:
    return data_dir() / "data" / str(year)
