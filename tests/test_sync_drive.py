"""scripts/sync_drive.py with a local folder as the 'Drive' (rclone's local backend) and a local repo as GitHub."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "sync_drive.py"
pytestmark = pytest.mark.skipif(shutil.which("rclone") is None, reason="rclone not installed")


def sh(*args, cwd):
    subprocess.run(args, cwd=cwd, check=True, capture_output=True)


def notebook(code, outputs=()):
    return json.dumps({"cells": [{"cell_type": "code", "source": [code], "outputs": list(outputs),
                                  "metadata": {}, "execution_count": None}],
                       "metadata": {}, "nbformat": 4, "nbformat_minor": 5})


def commit(origin, files, message):
    for name, text in files.items():
        if text is None:
            (origin / name).unlink()
            continue
        (origin / name).parent.mkdir(parents=True, exist_ok=True)
        (origin / name).write_text(text)
    sh("git", "add", "-A", cwd=origin)
    sh("git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", message, cwd=origin)


def sync(drive, origin, state):
    return subprocess.run([sys.executable, str(SCRIPT), "--dest", str(drive), "--remote", str(origin),
                           "--state", str(state)], capture_output=True, text=True)


def test_pull_replaces_old_copies_keeps_drive_only_files_and_stops_on_edits(tmp_path):
    origin, drive, state = tmp_path / "origin", tmp_path / "drive", tmp_path / "state"
    origin.mkdir()
    sh("git", "init", "-q", "-b", "main", cwd=origin)
    commit(origin, {".gitignore": "tcs_dataset/\n", "src/a.py": "new\n", "src/b.py": "b\n",
                    "notebooks/n.ipynb": notebook("x = 1")}, "one")
    (drive / "tcs_dataset").mkdir(parents=True)
    (drive / "tcs_dataset" / "manifest.csv").write_text("data\n")
    (drive / "src").mkdir()
    (drive / "src" / "a.py").write_text("old\n")
    (drive / "mine.ipynb").write_text("personal")

    r = sync(drive, origin, state)
    assert r.returncode == 0, r.stderr
    assert "1 replace older copies" in r.stdout
    assert (drive / "src" / "a.py").read_text() == "new\n"
    assert (drive / "mine.ipynb").read_text() == "personal" and "mine.ipynb" in r.stdout
    assert (drive / "tcs_dataset" / "manifest.csv").is_file() and "tcs_dataset" not in r.stdout

    # Colab saved outputs into the notebook: not an edit. A file removed from the repo leaves Drive.
    (drive / "notebooks" / "n.ipynb").write_text(notebook("x = 1", [{"output_type": "stream", "text": "1"}]))
    commit(origin, {"src/a.py": "newer\n", "src/b.py": None, "notebooks/n.ipynb": None,
                    "notebooks/me/n.ipynb": notebook("x = 1")}, "two")
    (drive / "notebooks" / "empty_by_choice").mkdir()
    r = sync(drive, origin, state)
    assert r.returncode == 0, r.stderr
    assert (drive / "src" / "a.py").read_text() == "newer\n"
    assert not (drive / "src" / "b.py").exists()
    assert (drive / "notebooks" / "me" / "n.ipynb").is_file() and not (drive / "notebooks" / "n.ipynb").exists()
    assert (drive / "notebooks" / "empty_by_choice").is_dir()     # folders the pull did not empty stay

    # A code edit made on Drive stops the pull and is kept.
    (drive / "src" / "a.py").write_text("edited on drive\n")
    commit(origin, {"src/a.py": "newest\n"}, "three")
    r = sync(drive, origin, state)
    assert r.returncode != 0 and "src/a.py" in r.stderr
    assert (drive / "src" / "a.py").read_text() == "edited on drive\n"
