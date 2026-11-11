# Implementation spec: P2 pipeline, models and evaluation

Internal plan. Status 2026-11-11: built end to end as one pipeline (`scripts/run_all.py`), 94 tests.
Numbers in the Problem Statement come from the first throwaway script; measured numbers are in
`docs/DECISIONS.md` and `reports/tables/`.

## Problem Statement

The project brief asks three questions about eight cohorts of Moodle logs and grades:

1. How did student and teacher activity change from 2019 to 2026?
2. How well can final results be predicted from activity?
3. Do models trained on earlier cohorts work on later ones?

The repo can load the raw tables and nothing more. There is no cleaned event table, no feature
table, no evaluation harness and no model. Each of the four team members builds a full solution
independently and the team keeps the best one, so this pipeline has to be complete and its numbers
have to be defensible on their own.

Exploration found five properties of the data that the proposal did not account for:

- Homework features carry the signal. Pre-midterm, homework alone gives a 25% MAE gain over the
  mean baseline, activity counts alone 13%, both together 24%.
- The at-risk flag mixes two populations. No-grade students (dropouts) are detected at 0.92–0.99
  ROC AUC; F among finishers at 0.70–0.83.
- Course score = 0.4 × midterm + 0.4 × final exam + homework (about 20 points), plus bonus from 2024.
- The 2025 cohort breaks the pre-midterm model (3% gain against 18–37% elsewhere). Homework scores
  rose in 2025–2026 and exam scores did not.
- Raw activity is not comparable across years: exams ran inside Moodle in 2020–2022, 2024 added an
  autosave event (`Quiz attempt updated`, 16,840 rows), and the homework tool differs by year and
  within a year (2019: 10 Assignment + 2 Quiz; 2021–2024: all Quiz; 2025–2026: 5 Assignment + 6 Quiz).

## Solution

A tested Python pipeline in the `tcs` package that goes from raw tables to the report's numbers in
one command:

raw tables → cleaned events → homework table and targets → checkpoint feature tables →
walk-forward evaluation → results table and figures.

Vocabulary used below:

| Term | Meaning |
|---|---|
| cohort | Students of one course year |
| student-year | One student in one cohort; the unit of prediction |
| checkpoint | A point in the course at which a prediction is made; resolves to one cutoff timestamp per cohort |
| cutoff | The timestamp after which no information may enter a feature |
| known-at | The time a homework or midterm score became visible, as far as the log shows |
| outcome | `pass`, `fail` (letter F) or `no_grade` |
| at risk | Outcome `fail` or `no_grade` |
| scheme | Which cohorts train a model for a given test cohort |
| feature set | `activity`, `homework`, or `combined` |

### Prediction design (answer to the "which variant" question)

Three schemes, each answering a different part of the brief:

| Scheme | Train on | Answers |
|---|---|---|
| `all_prior` (headline) | Every graded cohort before the test cohort | Q2 and Q3: what a teacher could deploy |
| `previous_only` | The single cohort before the test cohort | Q3: is recent data better than more data |
| `in_cohort` | 5-fold CV inside the test cohort | Q3: ceiling; the gap to `all_prior` is the cost of cohort shift |

A model fitted per year on that year's own data cannot be deployed, because the labels arrive after
the course ends. It is used only as the `in_cohort` ceiling.

Four checkpoints, defined by course events and not by calendar week, because first homework
deadlines fall between 4 March and 12 March depending on the year:

| Checkpoint | Cutoff | Purpose |
|---|---|---|
| `early` | Second homework deadline | Earliest point with any homework signal |
| `pre_midterm` | Start of the midterm day | Last point before 40% of the score is fixed |
| `post_midterm` | Midterm 1 score known-at | Midterm score known, about 6 weeks left |
| `pre_final` | Start of the first final exam day | The proposal's "aggregate" variant |

Two targets:

- **Course score** at every checkpoint (primary; letter grade and at-risk flag derive from it).
- **Best final exam score** at `post_midterm` and `pre_final` (secondary). At those checkpoints most
  of the course score is already arithmetic on known components, so the final exam is the part
  still to be predicted.

## User Stories

1. As an analyst, I want every event tagged with a category that means the same thing in every year, so that renamed Moodle events do not appear as behaviour changes.
2. As an analyst, I want the event-to-category mapping in a hand-edited CSV, so that the team can review it in a diff.
3. As an analyst, I want the pipeline to fail when a (component, event name) pair has no mapping, so that a new event cannot fall silently into `other`.
4. As an analyst, I want each event to carry its course week, so that years with different start dates align.
5. As an analyst, I want each event to carry its signed hours to the nearest homework deadline, so that I can measure how early students work.
6. As an analyst, I want events in midterm and final exam contexts flagged, so that in-Moodle exams in 2020–2022 do not inflate activity.
7. As an analyst, I want instrumentation-only events (autosave) flagged, so that the 2024 Moodle upgrade does not inflate activity.
8. As an analyst, I want activity measures to exclude flagged events by default, so that I cannot forget the exclusion.
9. As an analyst, I want one homework table with one row per student-year and homework number, so that Quiz and Assignment homeworks are handled the same way.
10. As an analyst, I want each homework row to have a submission time taken from the log, so that submission features respect the cutoff.
11. As an analyst, I want each homework row to have a known-at time, so that a score enters a feature only once it was visible.
12. As an analyst, I want English and Estonian homework columns merged into one score, with the language kept as a column, so that models see one homework and Q1 can still compare languages.
13. As an analyst, I want homework scores normalised by the maximum for that homework and year, so that homeworks worth 110 and 130 points are comparable.
14. As an analyst, I want a targets table with course score, letter, outcome, at-risk flag, best midterm and best final exam, so that every model reads the same labels.
15. As an analyst, I want missing course scores set to 0 and the fact recorded in a column, so that the choice is visible and reversible.
16. As an analyst, I want 2020 present in activity tables and absent from targets, so that it serves Q1 and is never trained on.
17. As an analyst, I want a checkpoint to resolve to one cutoff timestamp per cohort, so that every feature uses the same boundary.
18. As an analyst, I want one function that returns everything known at a cutoff, so that leakage is prevented in one place.
19. As an analyst, I want a feature table per checkpoint with one row per student-year, so that any estimator can consume it.
20. As an analyst, I want feature columns tagged with their feature set, so that the activity/homework/combined ablation is a parameter.
21. As an analyst, I want features for volume, regularity, recency, timing relative to deadlines, homework submission and homework scores, so that the model can use more than totals.
22. As an analyst, I want a prior-attempt feature for students who took the course before, so that I can test whether repeating predicts outcome.
23. As an analyst, I want activity features rank-scaled within the cohort as an option, so that models transfer between high-activity and low-activity years.
24. As an analyst, I want a walk-forward evaluator that takes an estimator, a feature table, a target and a scheme, so that every model is scored the same way.
25. As an analyst, I want the evaluator to refuse a split that trains on a cohort later than the test cohort, so that the brief's constraint cannot be broken by accident.
26. As an analyst, I want hyperparameters tuned by leave-one-cohort-out inside the training cohorts, so that the test cohort is never touched during tuning.
27. As an analyst, I want results in one long table (model, feature set, checkpoint, scheme, test cohort, metric, value), so that every figure and table in the report comes from one file.
28. As an analyst, I want MAE, RMSE, R², exact and within-one letter accuracy, ROC AUC, PR AUC, recall and precision per test cohort, so that the proposal's targets can be checked.
29. As an analyst, I want every at-risk metric also reported for dropout-versus-rest and fail-versus-pass, so that easy dropout detection does not hide weak fail prediction.
30. As an analyst, I want a bootstrap confidence interval on each per-cohort metric, so that differences on 83–142 students are not over-read.
31. As an analyst, I want the at-risk threshold chosen on training cohorts for a recall target, so that precision is reported at an honest operating point.
32. As an analyst, I want baselines (training mean, homework-submitted count, ridge on raw activity counts) in the same table, so that every model has a reference.
33. As an analyst, I want a hurdle model (dropout classifier, then score regressor on the rest), so that the cluster of scores near zero does not bend the regression.
34. As an analyst, I want a rule for adopting a more complex model (beats ridge on MAE in at least four of five test cohorts), so that complexity is earned.
35. As an analyst, I want per-year homework-to-exam slopes and correlations with intervals, so that the 2025–2026 decoupling is tested.
36. As an analyst, I want the 2025 failure decomposed by feature set and scaling choice, so that I can say which features stopped transferring.
37. As an analyst, I want SHAP importance compared between models trained on early and late cohorts, so that feature drift is shown and not asserted.
38. As an analyst, I want per-student-year activity summaries by category, so that Q1 period comparisons have one input table.
39. As an analyst, I want Kruskal-Wallis and pairwise Mann-Whitney tests with Holm correction and effect sizes across the four periods, so that every reported change has a test behind it.
40. As an analyst, I want weekly activity curves by year for students and teachers, aligned to course week and to deadlines, so that the shape of a semester can be compared.
41. As an analyst, I want teacher activity summarised separately (grading, content updates, forum), so that Q1 covers both roles.
42. As an analyst, I want a synthetic dataset in the real file format with a planted engagement-to-score link, so that tests run without student data.
43. As an analyst, I want a test that plants a post-cutoff event revealing the score and fails if any feature changes, so that leakage is caught mechanically.
44. As an analyst, I want one command that rebuilds every generated table, the results table and the figures, so that report numbers are reproducible.
45. As a team member, I want generated tables written as Parquet under the work directory, so that dtypes and time zones survive.
46. As a team member, I want changed files copied by the existing snapshot script, so that the manual Drive workflow keeps working until we move to git.
47. As Ishvinder, I want a decisions log updated with each code change, so that I can explain every technique choice in the presentation.
48. As a teacher, I want to know at which checkpoint the at-risk flag becomes usable and for which kind of student, so that I know when an intervention list is worth acting on.

## Implementation Decisions

### Modules

Seven modules in the `tcs` package, each with one public entry point.

| Module | Input → output | Hides |
|---|---|---|
| clean | raw events, calendar, course runs, mapping → cleaned events | category mapping, course week, deadline offset, homework number parsing, exam and instrumentation flags |
| homework | cleaned events, grades, calendar → homework table | Quiz versus Assignment submission events, language merge, score normalisation, known-at estimation |
| targets | grades → targets table | best-attempt logic, zero-filling, outcome and at-risk definitions |
| checkpoints | checkpoint name, calendar, homework table → cutoff per cohort | calendar lookups, midterm known-at |
| features | checkpoint → feature table | the as-of filter and every feature definition |
| evaluate | estimator, feature table, target, scheme → long results table | cohort splits, tuning folds, metrics, bootstrap, threshold selection |
| trends | cleaned events, homework table, targets → Q1 summary tables and test results | period definitions, tests, Holm correction, effect sizes |

Supporting pieces: a model registry (named estimator factories, sklearn-compatible), a synthetic data
generator, and one run script.

### Cleaned events

- Columns added: `category`, `course_week`, `hours_to_deadline`, `homework_no`, `is_exam`, `is_instrumentation`.
- Categories: homework, lecture_notes, slides, recordings, live_session, forum, grade_view, course_page, quiz_other, admin, other.
- Mapping key is (component, event name), 165 distinct pairs. Context decides the category where the pair does not: a Quiz event is `homework` only when the context names a homework.
- `course_week` is whole weeks since the course start date, computed on local dates so the DST change in week 7 does not shift it.
- An unmapped pair raises an error.

### Homework table

- Key: (year, student, homework number). Columns: language, submitted_at, score, score_norm, known_at.
- `submitted_at`: last `A submission has been submitted.` or `Quiz attempt submitted` event by the student in that homework's context.
- `score`: maximum of the English and Estonian columns in the grades file. `score_norm`: divided by the observed maximum for that homework and year.
- `known_at`: Assignment homeworks log grading per student. Quiz manual grading logs no affected student (2021–2024), so known-at is the time by which 90% of that homework's grading events had occurred, applied to all students of that homework. Recorded per row which rule was used.
- Sensitivity check: rerun the headline with known-at replaced by the deadline. The gap is the amount of optimism in the quick numbers.

### Targets

- Course score with missing set to 0, plus a `score_missing` flag.
- Outcome: `no_grade` when the letter is missing, `fail` for F, else `pass`. At risk = not `pass`.
- 2019 letters were assigned by hand: 2019 is used for score and at-risk metrics and excluded from letter accuracy.
- Best midterm and best final exam across attempts and languages. Midterm 1 score separately, because retakes happen in June.

### Checkpoints

- `post_midterm` cutoff: midterm 1 known-at, estimated from the first burst of grade events after the midterm, with a fallback of midterm end plus 14 days. Never later than the first final exam.
- Adding a checkpoint means adding one rule; nothing downstream changes.

### Features

- One as-of function filters events, homework submissions and scores to the cutoff. Feature code receives only its output.
- Activity set: event counts by category, active days, active weeks, sessions (30-minute gap), share of activity in the last 14 days, days since last event, weekly-count variability, median hours before deadline for homework work, share of night-time activity, distinct contexts.
- Homework set: share of due homeworks submitted, mean normalised score over due homeworks (missing = 0), mean over submitted only, last-two submitted, trend of score over homework number, median submission lead time, late-submission count; at `post_midterm` and later, midterm 1 score and whether it was taken.
- Context: prior attempts at the course, language.
- Exam and instrumentation events are excluded from the activity set.
- Scaling is a pipeline step, not a stored column: none, within-cohort z-score, within-cohort rank. Within-cohort scaling uses the test cohort's features and never its labels, which a teacher could also do at the checkpoint.
- Variant for the drift experiment: homework scores rank-scaled within cohort, or dropped, keeping submission behaviour.

### Evaluation

- Test cohorts 2022–2026. 2020 is never in a split. `all_prior` is the headline scheme.
- Tuning: leave-one-cohort-out over the training cohorts. With two training cohorts (test 2022) this is a 2-fold split; hyperparameter grids stay small for that reason.
- Classification metrics are computed on predicted score (lower = riskier) for regressors and on predicted probability for classifiers, for three label definitions: at risk, dropout versus rest, fail versus pass among graded.
- Threshold: the value reaching recall 0.70 on training-cohort out-of-fold predictions. Fixed threshold 50 reported alongside.
- Bootstrap: 1,000 resamples of students within each test cohort.
- Proposal targets are reported as hit or miss without tuning toward them.

### Models

Order of work, each kept only if it earns its place by the four-of-five rule:

1. Baselines: training mean, homework-submitted count, ridge on raw activity counts.
2. Ridge and lasso (score), logistic regression (at risk), on each feature set.
3. Random forest and LightGBM, shallow, with MAE and Huber losses.
4. Hurdle model: dropout classifier, then a regressor fitted on non-dropouts; prediction = P(stay) × predicted score.
5. Recency weighting of training cohorts.

The GRU is dropped: 843 labelled rows, activity counts add no signal beyond homework, and LightGBM
already fails to beat ridge. K-means on weekly profiles stays optional and belongs to Q1.

The case for the hurdle model: 65 student-years sit at 0–9 points, separated from the rest of the
distribution, and dropout is predictable at 0.92–0.99 AUC. It is adopted only if it passes the
four-of-five rule on MAE.

### Q3 drift analysis

- Gap between `in_cohort` and `all_prior` per test cohort and checkpoint.
- Per-year regression of final exam on homework score, with bootstrap intervals on slope and Spearman correlation.
- 2025 and 2026 re-scored with homework scores raw, rank-scaled and dropped.
- SHAP on the chosen model trained to 2022 against trained to 2025.
- Wording: changes are linked to periods. The LLM reading is stated as consistent with the data; the homework count also changed in 2025.

### Run and storage

- One run script rebuilds interim and processed tables, the results table and the figures.
- Generated tables are Parquet in the work directory; the mapping is CSV.
- Source control is the snapshot script and Drive for now. Git later.

## Testing Decisions

A good test here checks what a module returns for given tables, never how it computes it. Tests
build small tables in the real format and assert on the output table.

Two primary seams:

1. **Feature build at a checkpoint.** Given events, homework, calendar and a checkpoint, the feature
   table must be identical after appending arbitrary events, submissions and grades dated after
   the cutoff. This is the leakage test. Also: one row per student-year in the grades file,
   including students with no events; no missing values; exam and instrumentation events change
   nothing.
2. **Walk-forward evaluation.** Given a feature table and an estimator that records what it was
   fitted on: no training row comes from the test cohort or a later one, 2020 never appears, the
   results table has the expected keys, and a feature that equals the target yields MAE 0 while a
   noise feature yields no gain over the mean baseline.

Narrower tests where a rule is easy to get wrong:

- clean: course week across the DST change; deadline offset sign; unmapped pair raises; the 2020 `BigBlueButtonBN` name maps to the same category as `BigBlueButton`.
- homework: Quiz and Assignment submissions produce the same row shape; language merge; known-at rule per tool.
- targets: outcome for missing letter, F and pass; zero-filling flagged.
- checkpoints: cutoffs ordered early < pre_midterm < post_midterm < pre_final in every year.

Real-data tests, skipped when the dataset is absent, follow the existing loader tests: row counts
against known totals (945 student-years, 843 with grades, 127 at risk), every event mapped, score
formula reproduced from components within tolerance for 2023.

Synthetic data: planted engagement-to-score link is recovered; planted post-cutoff
score-revealing event is ignored; 1 million and 10 million event runs finish within 30 minutes.

## Out of Scope

- Intermediate and final presentation slides, and the report text.
- GRU or any sequence model.
- Causal claims about COVID or LLMs.
- Using 2020 for prediction.
- Predicting individual homework or midterm scores.
- A deployed tool or dashboard for teachers.
- Git workflow, branches and PRs.

## Further Notes

- No issue tracker is configured, so this spec lives in the repo and is not published as an issue.
- The quick numbers assumed every homework score was known at its deadline. Measured: 0.05 MAE points before the midterm, 0.9 after it.
- The proposal's yearly table (events per student) is superseded by `reports/tables/q1_yearly.csv`, which excludes exam and autosave events.
- The proposal says homework went through Quiz only in 2021–2022. Students used Quiz in 2021–2024; teachers graded through Assignment from 2023.
- Mean-baseline MAE is about 20 points, two letter grades. Post-midterm ridge reaches about 12.
- Design choices and their alternatives are recorded in the decisions log.
