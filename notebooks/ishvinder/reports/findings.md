## Final model

- Predicted score = points already earned (visible homework scores, 0.4 × midterm 1) + predicted points still to come. The course score is exact arithmetic on its parts, so the trees only learn the unknown part.
- Mean of a two-part model (dropout classifier + ridge), a random forest and LightGBM, fixed hyperparameters. Clicks and homework marks ranked within cohort; the midterm stays raw.
- Chosen by leave-one-cohort-out error inside the training cohorts, not on the test cohorts. MAE 16.7 / 13.8 / 11.3 / 9.5 at the four checkpoints, against 16.5 / 14.3 / 11.6 / 9.4 for the intermediate model picked on test cohorts. Beats ridge in 5 of 5 test cohorts at three checkpoints, 3 of 5 before the midterm.
- Every student gets a letter on the official scale. Before the midterm 38% are exact and 74% within one letter; before the final 50% and 87%. Of the 94 test students who failed or left, 78 are predicted F before the final.

## Q2: how well can final results be predicted?

- Homework and midterm carry most of the signal. Before the midterm, clicks alone cut the error by 23%, homework alone by 28%, both by 31%.
- At-risk AUC is mostly dropout detection. Before the midterm: dropout 0.96, fail among students who finish 0.79.
- Before the final, 40% of the score (the final exam) is still unknown: every 10 points of error on the exam is 4 points on the score.

## Q1: how did activity change?

- Clicks per student: 391 in 2019, 780–940 in the remote years, 740–860 hybrid, 500–530 in 2025–26. Periods differ (Kruskal-Wallis ε² = 0.15, p < 0.001); remote and hybrid do not differ from each other.
- Live-session activity fell most: median 36 events per student remote, 21 hybrid, 4 in 2025–26.
- Homework goes in earlier in 2025–26: median 5.3 hours before the deadline, against 2.4–2.8 before.

## Q3: do models transfer to later cohorts?

- Yes. Training on all earlier cohorts beats training on the previous cohort alone at every checkpoint (13.8 vs 16.8 before the midterm), and beats 5-fold training inside the test cohort after the second homework deadline (14.4 before the midterm).
- Most error is one shift for the whole cohort. Before the midterm, 2023 is predicted 11 points too high and 2025 8 points too high.
  - 2025: homework marks were high and the midterm average low (60). The midterm removes most of the shift.
  - 2023: the final exam average was low (63) and 17 of 106 students left without a grade. Nothing before the final shows it.
- Ranking within a cohort holds, so AUC stays high.
- Homework marks rose to 83 (2025) and 94 (2026); exam marks did not. The homework–exam correlation shows no clear trend (Spearman 0.38–0.66 per year).

## Caveat

The candidate list was written after the intermediate results were known, so some selection on test cohorts remains in which ideas were tried.
