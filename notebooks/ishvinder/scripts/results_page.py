"""Rebuild reports/results.html, the shareable results page, from the latest pipeline output.

    uv run python notebooks/ishvinder/scripts/results_page.py                      # rebuild the page only
    uv run python notebooks/ishvinder/scripts/results_page.py --log "what changed"  # also add this run to the iteration log

Inputs: reports/tables/*.csv and reports/figures/*.png (from run_all.py), reports/findings.md (written
by hand each iteration), reports/results_log.csv (one row per logged iteration).
"""

from __future__ import annotations

import argparse

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # notebooks/ishvinder: the pipeline package

from pipeline import HOME, report  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--log", metavar="CHANGE", help="add this run's headline numbers to the log under this text")
    ap.add_argument("--model", default=report.BEST)
    args = ap.parse_args()
    reports = HOME / "reports"
    if args.log:
        report.log_iteration(reports / "tables", reports / "results_log.csv", args.log, args.model)
    print(report.write(reports, args.model))


if __name__ == "__main__":
    main()
