"""Pull a GitHub branch into the team's Google Drive folder, so Drive holds the same files as the repo.

    python3 scripts/sync_drive.py              # fetch main and update the Drive folder
    python3 scripts/sync_drive.py --dry-run    # show what would change, change nothing

Needs Google Drive for desktop, with a shortcut to the shared `ml-project` folder in My Drive; the folder
is then found at ~/Library/CloudStorage/GoogleDrive-*/My Drive/ml-project (or pass --drive PATH).

Git's own data stays on this laptop in .git/drive-sync/, so Drive only holds working files.
Files git does not track (tcs_dataset/, personal notebooks) are left alone and listed.
A tracked file edited on Drive stops the pull, so nobody's edit is overwritten; a notebook whose
code cells match the repo counts as unedited (Colab saves outputs and metadata into it).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
URL = "https://github.com/ishvinder-singh/ml-proj.git"


def find_drive() -> Path:
    hits = sorted(Path.home().glob("Library/CloudStorage/GoogleDrive-*/My Drive/ml-project"))
    if len(hits) != 1:
        sys.exit(f"Found {len(hits)} Drive folders 'My Drive/ml-project'. Is Google Drive for desktop running, "
                 "with a shortcut to ml-project in My Drive? Otherwise pass --drive PATH.")
    return hits[0]


def names(out: str) -> list[str]:
    return [p for p in out.split("\0") if p]


def code_cells(text: str) -> list[tuple[str, str]]:
    return [(c["cell_type"], "".join(c["source"])) for c in json.loads(text)["cells"]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--branch", default="main")
    ap.add_argument("--drive", type=Path, help="the Drive folder (default: found automatically)")
    ap.add_argument("--remote", default=URL)
    ap.add_argument("--state", type=Path, default=REPO / ".git" / "drive-sync", help="where git's data is kept")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    drive = (a.drive or find_drive()).resolve()
    if not (drive / "tcs_dataset").is_dir():
        sys.exit(f"{drive} has no tcs_dataset/, so it is not the team folder")
    git_dir = a.state / hashlib.sha1(str(drive).encode()).hexdigest()[:10]

    def git(*args: str, check: bool = True) -> str:
        r = subprocess.run(["git", f"--git-dir={git_dir}", f"--work-tree={drive}", *args],
                           capture_output=True, text=True)
        if check and r.returncode:
            sys.exit(f"git {args[0]} failed:\n{r.stderr.strip()}")
        return r.stdout

    if not git_dir.exists():
        subprocess.run(["git", "init", "-q", "--bare", str(git_dir)], check=True)
        git("config", "core.bare", "false")
        git("remote", "add", "origin", a.remote)
    git("fetch", "-q", "origin", f"+refs/heads/{a.branch}:refs/remotes/origin/{a.branch}")
    target = f"origin/{a.branch}"

    if not git("rev-parse", "-q", "--verify", "HEAD", check=False).strip():
        incoming = names(git("ls-tree", "-r", "-z", "--name-only", target))
        older = [p for p in incoming if (drive / p).is_file()]
        print(f"First pull: {len(incoming)} files, of which {len(older)} replace older copies on Drive")
    else:
        edited = []
        for p in names(git("diff", "--name-only", "-z", "HEAD")):
            f = drive / p
            if not f.is_file():
                continue                                  # deleted on Drive: the pull restores it
            if p.endswith(".ipynb"):
                try:
                    if code_cells(f.read_text()) == code_cells(git("show", f"HEAD:{p}")):
                        continue
                except (ValueError, KeyError):
                    pass
            edited.append(p)
        if edited:
            sys.exit("Edited on Drive but not in git. Commit these through the repo, or restore them, then pull:\n  "
                     + "\n  ".join(edited))
        clash = [p for p in names(git("diff", "--name-only", "-z", "--diff-filter=A", "HEAD", target))
                 if (drive / p).exists()]
        if clash:
            sys.exit("These files on Drive are not in git and the pull would overwrite them:\n  " + "\n  ".join(clash))
        print(git("diff", "--name-status", "HEAD", target).strip() or f"Drive already matches {target}")

    if a.dry_run:
        return
    git("checkout", "-q", "-f", "-B", a.branch, target)
    print("Drive folder now at", git("log", "-1", "--format=%h %s").strip())
    extra = names(git("ls-files", "-z", "--others", "--exclude-standard"))
    if extra:
        print("On Drive only, not in git (left alone):\n  " + "\n  ".join(extra))


if __name__ == "__main__":
    main()
