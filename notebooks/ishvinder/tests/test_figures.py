"""Figure titles come from the plotted numbers, so a new run can never show a stale headline."""
import pandas as pd

from pipeline.figures import error_title, offset_title


def test_error_title_follows_the_numbers():
    assert error_title([16.84, 14.8, 12.4, 10.28]) == "Error falls from 16.8 to 10.3 points as the course goes on"
    assert error_title([9.0, 11.0]).startswith("Error rises from 9.0 to 11.0")


def offsets(pairs, checkpoint="pre_midterm"):
    return pd.DataFrame([{"checkpoint": checkpoint, "year": y, "offset": o} for y, o in pairs])


def test_offset_title_names_the_two_largest_positive_years_in_order():
    d = offsets([(2022, 0.1), (2023, 13.0), (2024, -2.8), (2025, 10.8), (2026, -0.5)])
    assert offset_title(d) == "2023 and 2025 were predicted 11–13 points too high before the midterm"


def test_offset_title_one_year_or_none():
    assert offset_title(offsets([(2024, 6.2), (2025, -3.0)])) == "2024 was predicted 6 points too high before the midterm"
    assert offset_title(offsets([(2024, -1.0)])) == "No test year was predicted too high before the midterm"
    assert offset_title(offsets([(2024, 9.0)], checkpoint="post_midterm")).startswith("No test year")


def test_a_figure_draws_the_table_it_is_given_and_comes_back_closed():
    import matplotlib.pyplot as plt
    from pipeline import figures
    yearly = pd.DataFrame({"year": [2019, 2020], "delivery": ["in_person", "remote"],
                           "events_per_student": [300.0, 650.0], "events_per_student_raw": [340.0, 700.0]})
    fig = figures.events_per_student(yearly)
    assert [b.get_height() for b in fig.axes[0].patches] == [300.0, 650.0]
    assert fig.number not in plt.get_fignums()       # closed: a notebook shows it once, as the cell's value


def test_importing_figures_keeps_the_matplotlib_backend():
    """Jupyter's inline backend is what draws figures inside a notebook."""
    import os
    import subprocess
    import sys
    from pathlib import Path
    r = subprocess.run([sys.executable, "-c", "import matplotlib, pipeline.figures; print(matplotlib.get_backend())"],
                       cwd=Path(__file__).parents[1], env={**os.environ, "MPLBACKEND": "svg"},
                       capture_output=True, text=True, check=True)
    assert r.stdout.strip() == "svg"


def test_every_report_figure_renders_from_the_committed_tables(tmp_path):
    from pipeline import HOME, figures, report
    made = figures.all_figures(HOME / "reports" / "tables", tmp_path)
    assert sorted(p.name for p in made) == sorted(name for name, _ in report.FIGURES)
    assert all(p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" for p in made)
