"""Every notebook in notebooks/ishvinder runs top to bottom on the real data (about a minute in all)."""

import pytest

from pipeline import HOME

NOTEBOOKS = sorted(HOME.glob("*.ipynb"))


@pytest.mark.slow
@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem)
def test_notebook_runs_top_to_bottom(path):
    import nbclient
    import nbformat
    from tcs import paths
    try:
        paths.data_dir()
    except FileNotFoundError:
        pytest.skip("tcs_dataset not found (set TCS_DATA_DIR)")
    nb = nbformat.read(path, as_version=4)
    nbclient.NotebookClient(nb, timeout=600, kernel_name="python3",
                            resources={"metadata": {"path": str(path.parent)}}).execute()   # raises on a failing cell
