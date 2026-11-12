"""Write a first draft of mappings/event_actions.csv from naming rules.

Run once, then edit the CSV by hand: the CSV is what `tcs.clean` reads. Re-running keeps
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


def action(component: str, name: str, student_share: float) -> str:
    if name in SYSTEM:
        return "system"
    if name in DUPLICATE:
        return "duplicate"
    if name in SUBMIT:
        return "submit"
    if name in WORK:
        return "work"
    if name in FEEDBACK:
        return "feedback_view"
    if name in GRADE_VIEW:
        return "grade_view"
    if name in POST:
        return "post"
    if name in LIVE:
        return "join_live"
    if name == "Recording viewed":
        return "watch_recording"
    if name in TEACHER_GRADE:
        return "teacher_grade"
    if name in TEACHER_MONITOR or (student_share == 0 and ("report" in name.lower() or "exported" in name)):
        return "teacher_monitor"
    if student_share == 0:
        return "teacher_edit"
    return "view"


def main() -> None:
    ev = load.events(columns=["component", "event_name", "actor_id"])
    pairs = (ev.assign(student=ev["actor_role"].eq("student"))
               .groupby(["component", "event_name"], as_index=False)
               .agg(n=("student", "size"), student_share=("student", "mean")))
    pairs["action"] = [action(c, n, s) for c, n, s in
                       zip(pairs["component"], pairs["event_name"], pairs["student_share"])]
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
