"""Pull a GitHub branch into the team's Google Drive folder ml-project, so Drive holds the same files as the repo.

    python3 scripts/sync_drive.py              # fetch main and update the Drive folder
    python3 scripts/sync_drive.py --dry-run    # show what would change, change nothing

Needs rclone with a remote `tcs:` whose root is the ml-project folder (one-time setup, opens Google sign-in):
    rclone config create tcs drive scope=drive root_folder_id=1q-cJ7a_CLxxgFBOzzFoXgmBMIXZGrPQF

Git's data stays on this laptop in .git/drive-sync/; Drive only holds working files. Files git does not track
(tcs_dataset/, personal notebooks) are left alone and listed. Files removed from the repo go to Drive's bin.
A tracked file edited on Drive stops the pull, so nobody's edit is overwritten; a notebook whose code cells
match the repo counts as unedited (Colab saves outputs and metadata into it).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
URL = "https://github.com/ishvinder-singh/ml-proj.git"
KEEP = "tcs_dataset/**"          # never listed, compared or touched
COLAB = "application/vnd.google.colaboratory"


def run(*cmd: str, data: bytes | None = None) -> bytes:
    r = subprocess.run(cmd, input=data, capture_output=True)
    if r.returncode:
        sys.exit(f"{' '.join(cmd[:2])} failed:\n{r.stderr.decode().strip()}")
    return r.stdout


def md5(content: bytes) -> str:
    return hashlib.md5(content).hexdigest()


def cell_sources(text: str | bytes) -> list[tuple[str, str]]:
    return [(c["cell_type"], "".join(c["source"])) for c in json.loads(text)["cells"]]


def same_cells(a: bytes, b: bytes) -> bool:
    try:
        return cell_sources(a) == cell_sources(b)
    except (ValueError, KeyError):
        return False


class Mirror:
    """A bare clone kept on this laptop, one per destination; `refs/synced` marks what Drive last got."""

    def __init__(self, git_dir: Path):
        self.git_dir = git_dir

    def git(self, *args: str) -> bytes:
        return run("git", f"--git-dir={self.git_dir}", *args)

    def fetch(self, remote: str, branch: str) -> str:
        if not self.git_dir.exists():
            run("git", "init", "-q", "--bare", str(self.git_dir))
            self.git("remote", "add", "origin", remote)
        self.git("fetch", "-q", "origin", f"+refs/heads/{branch}:refs/remotes/origin/{branch}")
        return f"origin/{branch}"

    def tree(self, rev: str) -> dict[str, bytes]:
        """Every file of a commit: path -> content."""
        with tarfile.open(fileobj=io.BytesIO(self.git("archive", "--format=tar", rev))) as t:
            return {m.name: t.extractfile(m).read() for m in t.getmembers() if m.isfile()}

    def synced(self) -> str:
        return subprocess.run(["git", f"--git-dir={self.git_dir}", "rev-parse", "-q", "--verify", "refs/synced"],
                              capture_output=True, text=True).stdout.strip()

    def mark_synced(self, rev: str) -> str:
        self.git("update-ref", "refs/synced", rev)
        return self.git("log", "-1", "--format=%h %s", rev).decode().strip()


def drive_listing(dest: str) -> tuple[dict[str, str], dict[str, str]]:
    """path -> md5 (blank for Google Docs), path -> MIME type."""
    on_drive, mime = {}, {}
    for f in json.loads(run("rclone", "lsjson", "-R", "--files-only", "--hash", "--hash-type", "md5",
                            dest, "--exclude", KEEP)):
        on_drive[f["Path"]] = f.get("Hashes", {}).get("md5", "")
        mime[f["Path"]] = f.get("MimeType", "")
    return on_drive, mime


def edited_on_drive(old: dict[str, bytes], on_drive: dict[str, str], read: Callable[[str], bytes]) -> list[str]:
    """Files of the last pull whose Drive copy changed since. A file deleted on Drive is not edited: the pull
    restores it. A notebook whose cells still match is not edited either."""
    return [p for p, content in old.items()
            if p in on_drive and on_drive[p] != md5(content)
            and not (p.endswith(".ipynb") and same_cells(read(p), content))]


def overwritten(old: dict[str, bytes], new: dict[str, bytes], on_drive: dict[str, str]) -> list[str]:
    """Files new to git that already sit on Drive with other content."""
    return [p for p in new if p not in old and p in on_drive and on_drive[p] != md5(new[p])]


@dataclass
class Plan:
    upload: list[str]     # new or changed in git
    retype: list[str]     # notebooks on Drive without Colab's MIME type
    gone: list[str]       # removed from git since the last pull
    extra: list[str]      # on Drive only, left alone


def plan(old: dict[str, bytes] | None, new: dict[str, bytes], on_drive: dict[str, str], mime: dict[str, str],
         is_drive: bool) -> Plan:
    """`old` is the last pull's tree, None on the first pull."""
    gone = sorted(p for p in old if p not in new and p in on_drive) if old is not None else []
    upload = sorted(p for p in new if on_drive.get(p) != md5(new[p]))
    retype = _untyped_notebooks(new, mime, upload) if is_drive else []
    extra = sorted(p for p in on_drive if p not in new and p not in gone)
    return Plan(upload, retype, gone, extra)


def _untyped_notebooks(new: dict[str, bytes], mime: dict[str, str], upload: list[str]) -> list[str]:
    """Notebooks already on Drive, unchanged, whose type is not Colab's: on Drive, a notebook opens in Colab
    with a double-click only if its type says so."""
    return sorted(p for p in new if p.endswith(".ipynb") and p in mime and p not in upload and mime[p] != COLAB)


def show(todo: Plan, on_drive: dict[str, str], target: str) -> None:
    for p in todo.upload:
        print("  update" if p in on_drive else "  add   ", p)
    for p in todo.retype:
        print("  type  ", p)
    for p in todo.gone:
        print("  bin   ", p)
    if not todo.upload and not todo.gone and not todo.retype:
        print("Drive already matches", target)
    if todo.extra:
        print("On Drive only, not in git (left alone):\n  " + "\n  ".join(todo.extra))


def _copy(src: str, dest: str, files: list[str], *flags: str) -> None:
    if files:
        run("rclone", "copy", src, dest, *flags, "--files-from-raw", "-", data="\n".join(files).encode())


def push(todo: Plan, new: dict[str, bytes], dest: str, is_drive: bool) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        for p in todo.upload + todo.retype:
            (Path(tmp) / p).parent.mkdir(parents=True, exist_ok=True)
            (Path(tmp) / p).write_bytes(new[p])
        _copy(tmp, dest, [p for p in todo.upload if not p.endswith(".ipynb")])
        colab = ["--ignore-times", "--metadata", "--metadata-set", f"content-type={COLAB}"] if is_drive else []
        _copy(tmp, dest, [p for p in todo.upload + todo.retype if p.endswith(".ipynb")], *colab)
    if todo.gone:
        run("rclone", "delete", dest, "--files-from-raw", "-", data="\n".join(todo.gone).encode())
        # Folders this pull emptied go too, deepest first; rmdir leaves any folder that still holds something.
        emptied = {str(parent) for p in todo.gone for parent in Path(p).parents if str(parent) != "."}
        for folder in sorted(emptied, key=lambda f: -f.count("/")):
            subprocess.run(["rclone", "rmdir", dest + folder], capture_output=True)


def _stop_if(paths: list[str], message: str) -> None:
    if paths:
        sys.exit(message + "\n  " + "\n  ".join(paths))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--branch", default="main")
    ap.add_argument("--dest", default="tcs:", help="rclone destination: the ml-project folder")
    ap.add_argument("--remote", default=URL, help="git repository to pull from")
    ap.add_argument("--state", type=Path, default=REPO / ".git" / "drive-sync", help="where git's data is kept")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    dest = a.dest if a.dest.endswith((":", "/")) else a.dest + "/"
    is_drive = ":" in dest                         # an rclone remote, not a local folder (tests)
    mirror = Mirror(a.state / hashlib.sha1(dest.encode()).hexdigest()[:10])

    target = mirror.fetch(a.remote, a.branch)
    new = mirror.tree(target)
    on_drive, mime = drive_listing(dest)
    last = mirror.synced()
    old = mirror.tree(last) if last else None
    if old is None:
        older = [p for p in new if p in on_drive and on_drive[p] != md5(new[p])]
        print(f"First pull: {len(new)} files, of which {len(older)} replace older copies on Drive")
    else:
        _stop_if(edited_on_drive(old, on_drive, lambda p: run("rclone", "cat", dest + p)),
                 "Edited on Drive but not in git. Commit these through the repo, or restore them, then pull:")
        _stop_if(overwritten(old, new, on_drive), "These files on Drive are not in git and the pull would overwrite them:")

    todo = plan(old, new, on_drive, mime, is_drive)
    show(todo, on_drive, target)
    if a.dry_run:
        return
    push(todo, new, dest, is_drive)
    print("Drive folder now at", mirror.mark_synced(target))


if __name__ == "__main__":
    main()
