"""Ishvinder's implementation for P2: cleaning, homework and targets, features, models, evaluation,
trends, drift, figures and the results page. It builds on the team's shared loader, `tcs.load` and `tcs.paths`.

From a notebook in notebooks/ishvinder/, after the setup cell:

    sys.path.insert(0, str(paths.REPO_ROOT / "notebooks" / "ishvinder"))
    from pipeline import features, evaluate
"""

from pathlib import Path

HOME = Path(__file__).resolve().parents[1]     # notebooks/ishvinder: mappings/, reports/, scripts/
