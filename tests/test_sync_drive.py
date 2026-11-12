"""scripts/sync_drive.py with a local folder as the 'Drive' (rclone's local backend) and a local repo as GitHub."""
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "sync_drive.py"
_spec = importlib.util.spec_from_file_location("sync_drive", SCRIPT)
sync_drive = sys.modules["sync_drive"] = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sync_drive)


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


@pytest.mark.skipif(shutil.which("rclone") is None, reason="rclone not installed")
def test_pull_replaces_old_copies_keeps_drive_only_files_and_stops_on_edits(tmp_path):
    origin, drive, state = tmp_path / "origin", tmp_path / "drive", tmp_path / "state"
    origin.mkdir()
    sh("git", "init", "-q", "-b", "main", cwd=origin)
    commit(origin, {".gitignore": "tcs_dataset/\n", "src/a.py": "new\n", "src/b.py": "b\n",
                    "notebooks/n.ipynb": notebook("x = 1"), "old/deep/x.py": "x\n"}, "one")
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
                    "notebooks/me/n.ipynb": notebook("x = 1"), "old/deep/x.py": None}, "two")
    (drive / "notebooks" / "empty_by_choice").mkdir()
    r = sync(drive, origin, state)
    assert r.returncode == 0 and r.stderr == "", r.stderr
    assert not (drive / "old").exists()                          # folders the pull emptied go, nested ones too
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


def md5(b):
    return hashlib.md5(b).hexdigest()


NB = notebook("x = 1").encode()


def test_plan_uploads_changes_bins_removals_and_leaves_drive_only_files():
    changed = notebook("x = 2").encode()
    old = {"a.py": b"a", "gone.py": b"g", "n.ipynb": NB, "same.py": b"s", "c.ipynb": NB, "typed.ipynb": NB}
    new = {"a.py": b"a2", "n.ipynb": NB, "same.py": b"s", "new.py": b"n", "c.ipynb": changed, "typed.ipynb": NB}
    on_drive = {"a.py": md5(b"a"), "gone.py": md5(b"g"), "n.ipynb": md5(NB), "same.py": md5(b"s"), "mine.txt": "x",
                "c.ipynb": md5(NB), "typed.ipynb": md5(NB)}
    mime = {p: "text/plain" for p in on_drive} | {"n.ipynb": "application/json", "c.ipynb": "application/json",
                                                  "typed.ipynb": sync_drive.COLAB}
    todo = sync_drive.plan(old, new, on_drive, mime, is_drive=True)
    assert (todo.upload, todo.retype, todo.gone, todo.extra) == (["a.py", "c.ipynb", "new.py"], ["n.ipynb"],
                                                                 ["gone.py"], ["mine.txt"])
    assert sync_drive.plan(old, new, on_drive, mime, is_drive=False).retype == []


def test_first_pull_bins_nothing():
    todo = sync_drive.plan(None, {"a.py": b"a"}, {"old.py": "x"}, {}, is_drive=True)
    assert todo.gone == [] and todo.upload == ["a.py"] and todo.extra == ["old.py"]


def test_edits_on_drive_ignore_deletions_and_notebook_outputs():
    ran = notebook("x = 1", [{"output_type": "stream", "text": "1"}]).encode()
    changed = notebook("x = 2").encode()
    old = {"a.py": b"a", "deleted.py": b"d", "ran.ipynb": NB, "changed.ipynb": NB, "broken.ipynb": NB}
    on_drive = {"a.py": md5(b"edit"), "ran.ipynb": md5(ran), "changed.ipynb": md5(changed), "broken.ipynb": "x"}
    drive = {"ran.ipynb": ran, "changed.ipynb": changed, "broken.ipynb": b"not json"}
    assert sync_drive.edited_on_drive(old, on_drive, drive.__getitem__) == ["a.py", "changed.ipynb", "broken.ipynb"]


def test_files_new_to_git_that_differ_on_drive_would_be_overwritten():
    new = {"kept.py": b"k", "same.py": b"s", "differs.py": b"d", "absent.py": b"a"}
    on_drive = {"kept.py": "x", "same.py": md5(b"s"), "differs.py": "x"}
    assert sync_drive.overwritten({"kept.py": b"k"}, new, on_drive) == ["differs.py"]


@pytest.mark.parametrize("todo, says_matches", [
    (sync_drive.Plan([], [], [], ["mine.txt"]), True),
    (sync_drive.Plan(["a.py"], [], [], []), False),
    (sync_drive.Plan([], ["n.ipynb"], [], []), False),
    (sync_drive.Plan([], [], ["gone.py"], []), False),
])
def test_show_says_drive_matches_only_when_nothing_changes(capsys, todo, says_matches):
    sync_drive.show(todo, {"a.py": "x"}, "origin/main")
    out = capsys.readouterr().out
    assert ("Drive already matches origin/main" in out) == says_matches
    assert ("mine.txt" in out) == bool(todo.extra)


def test_help_names_the_purpose():
    r = subprocess.run([sys.executable, str(SCRIPT), "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "Pull a GitHub branch into the team's Google Drive folder" in " ".join(r.stdout.split())
