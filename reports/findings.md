## Q2: how well can final results be predicted?

- Homework scores carry most of the signal. Before the midterm, clicks alone cut the error by 24%, homework alone by 26%, both by 29%.
- At-risk AUC is mostly dropout detection. Before the midterm: dropout 0.96, fail among students who finish 0.77.
- The best final exam score is hard to predict: 9–13% error cut after the midterm. The course score becomes predictable late because its parts are known.

## Q1: how did activity change?

- Events per student: 391 in 2019, 780–940 in the remote years, 740–860 hybrid, 500–530 in 2025–26. Periods differ (Kruskal-Wallis ε² = 0.15, p < 0.001); remote and hybrid do not differ from each other.
- Live-session activity fell most: median 36 events per student remote, 21 hybrid, 4 in 2025–26.
- Homework goes in earlier in 2025–26: median 5.3 hours before the deadline, against 2.4–2.8 before.

## Q3: do models transfer to later cohorts?

- Mostly yes. Training on all earlier cohorts beats training on the previous cohort alone at every checkpoint.
- Most error is one shift for the whole cohort. Before the midterm, 2023 is predicted 13 points too high and 2025 11 points too high; other years are within 3.
  - 2025: homework marks were high and the midterm average low (60). The midterm removes most of the shift.
  - 2023: the final exam average was low (63) and 17 of 106 students left without a grade. Nothing before the final shows it.
- Ranking within a cohort holds, so AUC stays high.
- Recent models lean less on homework score: 22% of importance for 2019–22, 14% for 2024–26.
- The homework–exam correlation shows no clear trend (Spearman 0.38–0.66 per year, intervals 0.2–0.4 wide).

## Caveat

The model and its feature scaling were chosen on the same test cohorts the numbers come from, so the numbers are slightly optimistic.

## Next

- Choose model and scaling inside each training set, using earlier cohorts only.
- Allow a different scaling before the midterm: ranking homework within each year gives 13.8 instead of 14.3 there.
