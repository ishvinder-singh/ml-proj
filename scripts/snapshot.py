"""Copy the files that changed since the last snapshot into uploads/<timestamp>/, for uploading to Drive.

    python scripts/snapshot.py              # changed files since the last snapshot
    python scripts/snapshot.py src          # only look inside src/
    python scripts/snapshot.py --dry-run    # list what would be copied, copy nothing
    python scripts/snapshot.py --all        # copy every file, e.g. for a fresh Drive folder

Files keep their folder path (uploads/<timestamp>/src/tcs/load.py), and CHANGES.txt says where
each one goes on Drive. The first run copies everything.

Which files: everything git would track (so .gitignore applies: no dataset, .venv or data/),
minus git-only files like .gitkeep. Notebooks are copied without outputs, and a notebook that
was only re-run (same code, new outputs) does not count as changed.

The record of what was copied is uploads/last_snapshot.json. Delete it to start over.
Only the Python standard library is used, so plain `python3` works too.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "uploads"
STATE = OUT / "last_snapshot.json"
DRIVE_ROOT = "MyDrive/ml-proj"
SKIP_NAMES = {".gitkeep", ".gitignore", ".gitattributes"}   # git-only, not needed on Drive


def project_files(scopes: list[str]) -> list[str]:
    """Paths (relative, with /) of every file git tracks or would track, inside the given scopes."""
    try:
        out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z", "--", *scopes],
                             cwd=REPO, capture_output=True, text=True, check=True).stdout
    except FileNotFoundError:
        sys.exit("git is not installed; it is needed to read .gitignore")
    except subprocess.CalledProcessError as exc:
        sys.exit(f"git ls-files failed: {exc.stderr.strip()}")
    paths = {p for p in out.split("\0") if p}
    return sorted(p for p in paths
                  if Path(p).name not in SKIP_NAMES and (REPO / p).is_file())  # is_file: skips deleted tracked files


def content(path: str) -> bytes:
    """File bytes as they will be uploaded. Notebooks lose their outputs."""
    raw = (REPO / path).read_bytes()
    if not path.endswith(".ipynb"):
        return raw
    try:
        nb = json.loads(raw)
        for cell in nb.get("cells", []):
            if cell.get("cell_type") == "code":
                cell["outputs"] = []
                cell["execution_count"] = None
        return (json.dumps(nb, indent=1, ensure_ascii=False) + "\n").encode()
    except (json.JSONDecodeError, AttributeError, TypeError):
        print(f"  note: {path} is not valid notebook JSON; copying it as it is")
        return raw


def load_state() -> dict:
    try:
        return json.loads(STATE.read_text())
    except FileNotFoundError:
        return {"time": None, "files": {}}
    except (json.JSONDecodeError, OSError):
        print(f"  note: {STATE.relative_to(REPO)} is unreadable; treating every file as new")
        return {"time": None, "files": {}}


def in_scope(path: str, scopes: list[str]) -> bool:
    return not scopes or any(path == s or path.startswith(s.rstrip("/") + "/") for s in scopes)


def scope_path(s: str) -> str:
    """A folder or file argument -> path relative to the repo, from any working directory."""
    p = Path(s).resolve() if Path(s).exists() else REPO / s
    try:
        return p.resolve().relative_to(REPO).as_posix()
    except ValueError:
        sys.exit(f"{s} is outside the project folder {REPO}")


def drive_folder(path: str) -> str:
    parent = Path(path).parent.as_posix()
    return DRIVE_ROOT + ("" if parent == "." else "/" + parent) + "/"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("scopes", nargs="*", help="only look inside these folders or files, e.g. src notebooks")
    ap.add_argument("--all", action="store_true", help="copy every file, not only changed ones")
    ap.add_argument("--dry-run", action="store_true", help="list the changes, copy nothing")
    args = ap.parse_args()
    scopes = [scope_path(s) for s in args.scopes]

    state = load_state()
    old = state["files"]
    current = {p: content(p) for p in project_files(scopes)}
    hashes = {p: hashlib.sha256(b).hexdigest() for p, b in current.items()}

    changes = []   # (status, path)
    for p, h in hashes.items():
        status = "new" if p not in old else "changed" if old[p] != h else "same"
        if status != "same" or args.all:
            changes.append((status, p))
    deleted = sorted(p for p in old if p not in hashes and in_scope(p, scopes))
    changes += [("deleted", p) for p in deleted]

    since = f"since the snapshot of {state['time']}" if state["time"] else "(first snapshot)"
    if not changes:
        print(f"Nothing changed {since}.")
        return
    width = max(len(p) for _, p in changes)
    lines = [f"{status:8}  {p:{width}}  " + ("(delete it on Drive by hand)" if status == "deleted"
                                              else f"-> {drive_folder(p)}")
             for status, p in changes]
    print(f"{len(changes)} file(s) {since}:")
    print("\n".join("  " + line for line in lines))
    if args.dry_run:
        print("Dry run: nothing copied.")
        return

    now = datetime.now()
    base = OUT / now.strftime("%Y-%m-%d_%H%M%S")
    folder, n = base, 1
    while folder.exists():                 # two runs in the same second
        folder, n = base.with_name(f"{base.name}_{n}"), n + 1
    for status, p in changes:
        if status != "deleted":
            dest = folder / p
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(current[p])
            shutil.copystat(REPO / p, dest)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "CHANGES.txt").write_text(
        f"Snapshot {now:%Y-%m-%d %H:%M:%S}, {len(changes)} file(s) {since}.\n\n"
        f"In Google Drive, open each folder on the right and upload the file into it.\n"
        f"Drive asks whether to replace the old file: choose Replace.\n"
        f"Upload files, not folders: Drive does not merge folders, it makes a second one with the same name.\n"
        f"(A folder that does not exist on Drive yet can be uploaded whole.)\n\n"
        + "\n".join(lines) + "\n")

    # Remember what was copied. Files outside the scopes keep their old record.
    kept = {p: h for p, h in old.items() if not in_scope(p, scopes)}
    OUT.mkdir(exist_ok=True)
    STATE.write_text(json.dumps({"time": f"{now:%Y-%m-%d %H:%M:%S}", "files": {**kept, **hashes}},
                                indent=1, sort_keys=True) + "\n")
    print(f"\nCopied to {folder.relative_to(REPO)}/  (instructions in CHANGES.txt)")


if __name__ == "__main__":
    main()
