## Final model

- Predicted score = points already earned (visible homework scores, 0.4 × midterm 1) + predicted points still to come. The course score is exact arithmetic on its parts, so the trees only learn the unknown part.
- Mean of a two-part model (dropout classifier + ridge), a random forest and LightGBM, fixed hyperparameters. Clicks and homework marks ranked within cohort; the midterm stays raw.
- Chosen by leave-one-cohort-out error inside the training cohorts, not on the test cohorts. MAE 17.0 / 13.9 / 11.3 / 9.4 at the four checkpoints, against 16.5 / 14.3 / 11.6 / 9.4 for the intermediate model picked on test cohorts. Beats ridge in 5 of 5 test cohorts at three checkpoints, 3 of 5 before the midterm.
- Every student gets a letter on the official scale. Before the midterm 38% are exact and 74% within one letter; before the final 49% and 87%. Before the final, 80% of test students who failed or got no grade are predicted F.
- Exact-letter accuracy stops near 50% before the final. Random 5-fold over all years mixed also gives 50%; the midterm explains 22% of the variance of the final exam. 67% exact would need the final exam predicted within 15 points (sd).
- `predict_year` in the final notebook predicts a new year from its files on a checkpoint date. Given 2026 as it stood at each checkpoint, it reproduces the walk-forward 2026 predictions exactly.
- Leak fixed: a homework with a score but no submit event used to count as handed in at its deadline even when the score appeared after the checkpoint. It now counts once the score is visible. Early MAE rose from 16.7 to 17.0; the other checkpoints moved by at most 0.1.

## Q2: how well can final results be predicted?

- Sampling noise is wide: each test cohort has 83–142 students. Before the midterm the 95% interval in the final notebook (students resampled within cohorts) is 71–78% for within one letter and 0.52–0.72 for at-risk recall, so both missed targets (75%, 0.70) lie inside it.
- Homework and midterm carry most of the signal. Before the midterm, clicks alone cut the error by 23%, homework alone by 28%, both by 31%.
- At-risk AUC is mostly dropout detection. Before the midterm: dropout 0.96, fail among students who finish 0.78.
- Before the final, 40% of the score (the final exam) is still unknown. Each 10 points of error on the exam is 4 points on the score.

## Q1: how did activity change?

- Clicks per student: 391 in 2019, 780–940 in the remote years, 740–860 hybrid, 500–530 in 2025–26. Periods differ (Kruskal-Wallis ε² = 0.15, p < 0.001); remote and hybrid do not differ from each other.
- Live-session activity fell most: median 36 events per student remote, 21 hybrid, 4 in 2025–26.
- Homework goes in earlier in 2025–26: median 5.3 hours before the deadline, against 2.4–2.8 before.
- Teacher events per student peaked in 2022 (300). Grading in Moodle rose from 12 per student in 2019 to 43–73 from 2022; viewing pages, submissions and reports peaked in 2022–24 (168–178).
- Teacher activity peaks around the midterm (weeks 8–10) and the final (weeks 15–17), and from 2022 also in week 0.
- Moodle logs no in-person attendance, so in-person years undercount student activity.

## Q3: do models transfer to later cohorts?

- Yes. Training on all earlier cohorts beats training on the previous cohort alone at every checkpoint (13.9 vs 16.6 before the midterm), and beats 5-fold training inside the test cohort after the second homework deadline (14.4 before the midterm).
- Most error is one shift for the whole cohort. Before the midterm, 2023 is predicted 11 points too high and 2025 8 points too high.
  - 2025: homework marks were high and the midterm average low (60). The midterm removes most of the shift.
  - 2023: the final exam average was low (63) and 17 of 106 students finished without a grade. Nothing before the final shows it.
- Ranking within a cohort holds, so AUC stays high.
- Homework marks rose to 83 (2025) and 94 (2026); exam marks did not. The homework–exam correlation shows no clear trend (Spearman 0.38–0.66 per year); 2025's 95% interval overlaps every earlier year's, 2026's every one except 2021's.

## Caveat

The candidate list was written after the intermediate results were known, so some selection on test cohorts remains in which ideas were tried.
