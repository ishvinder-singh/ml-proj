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


def code_cells(text: str | bytes) -> list[tuple[str, str]]:
    return [(c["cell_type"], "".join(c["source"])) for c in json.loads(text)["cells"]]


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
    git_dir = a.state / hashlib.sha1(dest.encode()).hexdigest()[:10]

    def git(*args: str) -> bytes:
        return run("git", f"--git-dir={git_dir}", *args)

    def tree(rev: str) -> dict[str, bytes]:
        """Every file of a commit: path -> content."""
        with tarfile.open(fileobj=io.BytesIO(git("archive", "--format=tar", rev))) as t:
            return {m.name: t.extractfile(m).read() for m in t.getmembers() if m.isfile()}

    if not git_dir.exists():
        run("git", "init", "-q", "--bare", str(git_dir))
        git("remote", "add", "origin", a.remote)
    git("fetch", "-q", "origin", f"+refs/heads/{a.branch}:refs/remotes/origin/{a.branch}")
    target = f"origin/{a.branch}"
    new = tree(target)
    last_sha = subprocess.run(["git", f"--git-dir={git_dir}", "rev-parse", "-q", "--verify", "refs/synced"],
                              capture_output=True, text=True).stdout.strip()

    on_drive, mime = {}, {}                        # path -> md5 (blank for Google Docs), path -> MIME type
    for f in json.loads(run("rclone", "lsjson", "-R", "--files-only", "--hash", "--hash-type", "md5",
                            dest, "--exclude", KEEP)):
        on_drive[f["Path"]] = f.get("Hashes", {}).get("md5", "")
        mime[f["Path"]] = f.get("MimeType", "")

    if last_sha:
        old = tree(last_sha)
        edited = []
        for p, content in old.items():
            if p not in on_drive or on_drive[p] == hashlib.md5(content).hexdigest():
                continue                           # unchanged, or deleted on Drive (the pull restores it)
            if p.endswith(".ipynb"):
                try:
                    if code_cells(run("rclone", "cat", dest + p)) == code_cells(content):
                        continue
                except (ValueError, KeyError):
                    pass
            edited.append(p)
        if edited:
            sys.exit("Edited on Drive but not in git. Commit these through the repo, or restore them, then pull:\n  "
                     + "\n  ".join(edited))
        clash = [p for p in new if p not in old and p in on_drive and on_drive[p] != hashlib.md5(new[p]).hexdigest()]
        if clash:
            sys.exit("These files on Drive are not in git and the pull would overwrite them:\n  " + "\n  ".join(clash))
        gone = sorted(p for p in old if p not in new and p in on_drive)
    else:
        older = [p for p in new if p in on_drive and on_drive[p] != hashlib.md5(new[p]).hexdigest()]
        print(f"First pull: {len(new)} files, of which {len(older)} replace older copies on Drive")
        gone = []

    upload = sorted(p for p in new if on_drive.get(p) != hashlib.md5(new[p]).hexdigest())
    # On Drive, a notebook opens in Colab with a double-click only if its type says so.
    retype = sorted(p for p in new if is_drive and p.endswith(".ipynb") and p in on_drive and p not in upload
                    and mime[p] != COLAB)
    for p in upload:
        print("  update" if p in on_drive else "  add   ", p)
    for p in retype:
        print("  type  ", p)
    for p in gone:
        print("  bin   ", p)
    if not upload and not gone and not retype:
        print("Drive already matches", target)
    extra = sorted(p for p in on_drive if p not in new and p not in gone)
    if extra:
        print("On Drive only, not in git (left alone):\n  " + "\n  ".join(extra))
    if a.dry_run:
        return

    with tempfile.TemporaryDirectory() as tmp:
        for p in upload + retype:
            (Path(tmp) / p).parent.mkdir(parents=True, exist_ok=True)
            (Path(tmp) / p).write_bytes(new[p])
        notebooks = [p for p in upload + retype if p.endswith(".ipynb")]
        others = [p for p in upload if not p.endswith(".ipynb")]
        if others:
            run("rclone", "copy", tmp, dest, "--files-from-raw", "-", data="\n".join(others).encode())
        if notebooks:
            colab = ["--ignore-times", "--metadata", "--metadata-set", f"content-type={COLAB}"] if is_drive else []
            run("rclone", "copy", tmp, dest, *colab, "--files-from-raw", "-", data="\n".join(notebooks).encode())
    if gone:
        run("rclone", "delete", dest, "--files-from-raw", "-", data="\n".join(gone).encode())
        # Folders this pull emptied go too, deepest first; rmdir leaves any folder that still holds something.
        emptied = {str(parent) for p in gone for parent in Path(p).parents if str(parent) != "."}
        for folder in sorted(emptied, key=lambda f: -f.count("/")):
            subprocess.run(["rclone", "rmdir", dest + folder], capture_output=True)
    git("update-ref", "refs/synced", target)
    print("Drive folder now at", git("log", "-1", "--format=%h %s", target).decode().strip())


if __name__ == "__main__":
    main()
