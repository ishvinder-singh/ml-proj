"""Write a first draft of mappings/event_actions.csv from naming rules.

Run once, then edit the CSV by hand: the CSV is what `pipeline.clean` reads. Re-running keeps
hand-edited rows and only appends (component, event name) pairs that are new in the data.

    uv run python notebooks/ishvinder/scripts/build_event_actions.py
"""

from __future__ import annotations

import pandas as pd

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # notebooks/ishvinder: the pipeline package

from pipeline.clean import ACTIONS_CSV  # noqa: E402
from tcs import load  # noqa: E402

SUBMIT = {"A submission has been submitted.", "Quiz attempt submitted", "Quiz submitted automatically",
          "Choice answer added", "Response submitted"}
# One Assignment submission also logs these; Quiz logs a single event. Counting them would make
# Assignment years look busier.
DUPLICATE = {"A file has been uploaded.", "An online text has been uploaded.", "Submission created.",
             "Submission updated.", "The status of the submission has been updated."}
# Written by Moodle, not by a click: autosave (new in 2024) and grade bookkeeping after a quiz.
SYSTEM = {"Quiz attempt updated", "Course activity completion updated", "User graded",
          "Grade item updated", "Enrolment instance deleted"}
WORK = {"Quiz attempt started", "Quiz attempt viewed", "Quiz attempt summary viewed",
        "Submission form viewed.", "Remove submission confirmation viewed.", "Submission removed."}
FEEDBACK = {"Quiz attempt reviewed", "Feedback viewed"}
GRADE_VIEW = {"Grade user report viewed", "Grade overview report viewed", "Course user report viewed"}
POST = {"Post created", "Discussion created", "Some content has been posted.", "Post updated",
        "Comment created"}
LIVE = {"BigBlueButton session joined", "BigBlueButtonBN meeting joined", "BigBlueButton session created",
        "BigBlueButtonBN meeting created", "BigBlueButtonBN meeting left"}
TEACHER_GRADE = {"The submission has been graded.", "Question manually graded", "Quiz attempt regraded",
                 "Quiz grade updated", "The state of the workflow has been updated.", "Slot mark updated",
                 "Grade deleted", "The submissions have been locked for a user."}
TEACHER_MONITOR = {"Grading form viewed", "Grading table viewed", "Quiz report viewed", "Submission viewed.",
                   "Grader report viewed", "Log report viewed", "Live log report viewed",
                   "All the submissions are being downloaded.", "Batch set workflow state viewed.",
                   "Choice report viewed", "Quiz attempt preview started", "Question viewed",
                   "Question category viewed", "Quiz edit page viewed"}


# First match wins.
RULES = [(SYSTEM, "system"), (DUPLICATE, "duplicate"), (SUBMIT, "submit"), (WORK, "work"),
         (FEEDBACK, "feedback_view"), (GRADE_VIEW, "grade_view"), (POST, "post"), (LIVE, "join_live"),
         ({"Recording viewed"}, "watch_recording"), (TEACHER_GRADE, "teacher_grade"),
         (TEACHER_MONITOR, "teacher_monitor")]


def action(name: str, student_share: float) -> str:
    """Draft action for an event name. Names no rule lists: "view" if students log it at all, else a teacher
    action, "teacher_monitor" for reports and exports."""
    for names, act in RULES:
        if name in names:
            return act
    if student_share > 0:
        return "view"
    return "teacher_monitor" if "report" in name.lower() or "exported" in name else "teacher_edit"


def main() -> None:
    ev = load.events(columns=["component", "event_name", "actor_id"])
    pairs = (ev.assign(student=ev["actor_role"].eq("student"))
               .groupby(["component", "event_name"], as_index=False)
               .agg(n=("student", "size"), student_share=("student", "mean")))
    pairs["action"] = [action(n, s) for n, s in zip(pairs["event_name"], pairs["student_share"])]
    new = pairs[["component", "event_name", "action"]]
    if ACTIONS_CSV.is_file():
        old = pd.read_csv(ACTIONS_CSV)
        key = ["component", "event_name"]
        new = pd.concat([old, new.merge(old[key], on=key, how="left", indicator=True)
                               .query("_merge == 'left_only'").drop(columns="_merge")])
    new.sort_values(["component", "event_name"]).to_csv(ACTIONS_CSV, index=False)
    print(new["action"].value_counts().to_string())
    print(f"{len(new)} pairs -> {ACTIONS_CSV}")


if __name__ == "__main__":
    main()
