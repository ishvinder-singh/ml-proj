Hand-edited lookup tables, tracked in git (no student data here).

- `event_actions.csv`: (component, event_name) → action. One row per pair seen in any year (165).
  `scripts/build_event_actions.py` writes a first draft from naming rules and appends pairs that are
  new in the data; rows already in the file are kept, so hand edits survive.
  `tcs.clean` raises if an event has no row here.

Actions: `view`, `work` (inside a quiz attempt or submission form), `submit`, `feedback_view`,
`grade_view`, `post`, `join_live`, `watch_recording`, `teacher_grade`, `teacher_monitor`,
`teacher_edit`, and two that are not counted as activity: `system` (written by Moodle: autosave,
grade bookkeeping) and `duplicate` (extra rows one Assignment submission logs).

What an event was done *to* (homework, notes, slides, exam, ...) comes from the event context, by
the rules at the top of `src/tcs/clean.py`.
