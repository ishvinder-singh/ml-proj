# Decisions and code log

What we built and why we chose each technique. Updated with every code change.

All numbers are from `scripts/run_all.py` on 2026-11-11: mean over test cohorts 2022–2026, trained
on all earlier graded cohorts, unless a row says otherwise. Source tables are in `reports/tables/`,
figures in `reports/figures/`. "Gain" is the reduction in MAE against always predicting the training
cohorts' mean score (that baseline's MAE is 20.1 points).

## Results

Model: ensemble (mean of hurdle, random forest and LightGBM).

| Checkpoint | MAE | Gain | Letter exact | Within one letter | At-risk AUC | Dropout AUC | Fail-vs-pass AUC | Recall / precision |
|---|---|---|---|---|---|---|---|---|
| early (2nd homework deadline) | 16.5 | 18% | 27% | 65% | 0.79 | 0.89 | 0.66 | 0.60 / 0.34 |
| pre-midterm | 14.3 | 29% | 30% | 74% | 0.88 | 0.96 | 0.77 | 0.69 / 0.59 |
| post-midterm | 11.6 | 43% | 44% | 83% | 0.93 | 0.99 | 0.85 | 0.66 / 0.69 |
| pre-final | 9.4 | 53% | 49% | 88% | 0.95 | 0.99 | 0.91 | 0.71 / 0.71 |

MAE of other models (early, pre-midterm, post-midterm, pre-final): ridge 16.9, 15.2, 12.7, 10.8;
random forest 16.7, 14.3, 11.6, 9.9; LightGBM 16.7, 14.7, 11.5, 9.5.

Pre-midterm 95% intervals per cohort (bootstrap over students): MAE 10.7–15.2 (2022), 13.9–19.9 (2023),
10.4–13.9 (2024), 14.9–19.4 (2025), 11.5–14.4 (2026).

Proposal targets, pre-midterm: MAE gain ≥ 25% → 29%, hit. Within one letter ≥ 75% → 74%, miss by one
point. AUC ≥ 0.85 → 0.88, hit. Recall ≥ 0.70 at precision ≥ 0.40 → 0.69 at 0.59, recall missed by 0.01.

### Question 1

- Student events per enrolled student (cleaned): 391 (2019), 778–937 (remote), 738–859 (hybrid), 504–531 (2025–26).
  Kruskal-Wallis across the four periods, ε² = 0.15, Holm p < 0.001.
- Pairwise: remote and hybrid do not differ (r = 0.02, p = 1.0). Both differ from 2025–26 (r = 0.38–0.39).
- Live-session events show the largest period effect (ε² = 0.43): median 36 remote, 21 hybrid, 4 in 2025–26.
- Homework submitted earlier in 2025–26: median 5.3 hours before the deadline against 2.4–2.8 before (r = −0.23 to −0.29).
- Weekly curves: periods match in weeks 0–2, then remote and hybrid years run higher with sharper exam-week peaks.
- Teacher events per student: 111 (2019), 195–300 (2020–24), 189–199 (2025–26).

### Question 2

- Homework carries most of the signal; clicks alone are not useless. Ensemble gain from clicks only:
  13%, 24%, 24%, 28% at the four checkpoints. Homework (+ midterm) only: 16%, 26%, 41%, 48%. Both: 18%, 29%, 43%, 53%.
- At-risk AUC is mostly dropout detection. Pre-midterm: dropout 0.96, fail among finishers 0.77.
- The best final exam score is hard to predict: gain 9–13% after the midterm, 13–21% before the final.
  The course score is predictable late because its parts are known, not because the exam is.

### Question 3

- **Error on a new cohort is mostly a cohort-level offset, not wrong ordering.** Pre-midterm ensemble:
  MAE 14.3, with each cohort's mean offset removed 13.4. A model trained and tested inside the cohort
  (5-fold) gets 14.7, worse than the transferred model, because it learns from about 85 students
  instead of 450–700. AUC depends on order only, so it is unaffected by the offset.
- **2023 and 2025 carry the offset.** Pre-midterm offset +13 (2023) and +11 (2025), −3 to +0 elsewhere.
  - 2025: at the early checkpoint ridge predicts the cohort mean correctly (offset +0.2). Once 2025's
    high homework scores enter before the midterm, the offset rises to +8.6 (ridge) or +11 (ensemble).
    The midterm score removes it (+4 post-midterm). 2025's midterm mean was 60, against 72–81 in other years.
  - 2023: offset stays +12 after the midterm. Its midterm mean was typical (74.6) but its final mean was
    63.0 and 17 of 106 students left without a grade. Nothing before the final shows this.
- **More cohorts beat recent cohorts.** Training on the previous cohort only: MAE 18.2, 16.9, 14.3, 11.9,
  worse than all earlier cohorts at every checkpoint.
- **Homework marks rose, exam marks did not.** Mean of submitted homeworks: 59–68 in 2021–2024, 83 in
  2025, 94 in 2026; share of students averaging 90+ rose from 8–15% to 38% and 73%. Final exam means 57 and 72.
- **The homework–exam correlation shows no clear trend.** Spearman ρ: 0.39 (2019), 0.66, 0.58, 0.41, 0.55, 0.46,
  0.38 (2026), with 95% intervals 0.2–0.4 wide. The marks inflated without a measurable loss of ranking.
- **The model leans less on homework score in recent cohorts.** LightGBM fitted on 2019–2022 gives the
  homework score mean 22% of importance (mean |SHAP|); fitted on 2024–2026, 14%. Homework page events (1% → 5%),
  share of scores known (1% → 6%) and score trend (1% → 4%) gain.

## Design decisions

| # | Decision | Chosen | Rejected | Why |
|---|---|---|---|---|
| 1 | Prediction target | Course score (regression); letter and at-risk flag derived. Best final exam score as a second target from post-midterm | Classify letter or pass/fail directly | One model yields all three outputs; MAE in points is readable (one letter = 10 points). Logistic regression on the at-risk label gives the same AUC as the score models (0.875 vs 0.880 pre-midterm), so nothing is lost |
| 2 | Training scheme | `all_prior` walk-forward as headline; `previous_only` and `in_cohort` as comparisons | Random split across years; per-year models | The brief requires earlier → later. A per-year model needs labels that exist only after the course ends |
| 3 | Reading `in_cohort` | A comparison, not a ceiling | Treat it as the best achievable | It trains on about 85 students and loses to the transferred model at every checkpoint except early |
| 4 | Checkpoints | early (2nd homework deadline), pre-midterm, post-midterm, pre-final | Fixed calendar weeks | First homework deadline varies 4–12 March, so a fixed week holds different information each year |
| 5 | Leakage control | One `as_of` function cuts events, submissions and scores at the cutoff; tests fail if anything after it changes a feature | Filter inside each feature | One place to get right and one place to test |
| 6 | When a homework score counts as known | Assignment: the grading event naming the student. Quiz: time by which 90% of that homework's grading events happened. No grading events: the deadline (auto-graded) | The grades file for every homework past its deadline | The grades file has no timestamps and grading lags the deadline by 1–35 days. Quiz manual grading does not name the student in 2021–2024. Cost of the strict rule (ridge): 0.05 MAE points pre-midterm, 0.9 post-midterm |
| 7 | Post-midterm cutoff | 90th percentile of midterm grading events within 21 days of the exam (4–14 days after it) | Midterm + fixed 14 days | Read from the log per year; fixed lag is the fallback |
| 8 | At-risk reporting | Headline flag (F or no grade) plus dropout-vs-rest and fail-vs-pass | Single AUC | One number hides the hard case (0.96 vs 0.77) |
| 9 | At-risk operating point | Flag the riskiest share of the cohort, the share that reached recall 0.70 on training cohorts | A fixed cut on predicted score, tuned the same way | Predicted scores shift by cohort (see offsets), so a fixed cut flags too few in a high-predicted cohort. Pre-midterm recall 0.60 → 0.69 at precision 0.59 |
| 10 | Feature sets | activity, homework, combined, always side by side | Combined only | The brief asks about activity, so its own contribution has to be visible |
| 11 | Activity cleaning | Exclude exam contexts, autosave, grade bookkeeping and the extra rows an Assignment submission logs | Raw event counts | Exams ran in Moodle in 2020–2022. `Quiz attempt updated` appears in 2024 (17,206 student rows). One Assignment submission logs 4 rows, one Quiz submission 1 |
| 12 | Event mapping | Action from a reviewed CSV keyed on (component, event name); resource from context rules; unmapped pair raises | One 165-row category CSV | A Quiz event is homework, exam or practice depending on its context |
| 13 | Homework table | One row per student and homework for both tools | Per-year handling | The tool differs by year and inside 2019, 2025 and 2026 |
| 14 | Homework features as shares | Share submitted, mean score | Counts and point sums | 4 to 6 homeworks are due before the midterm depending on the year; a count would encode the calendar |
| 15 | Cross-year scaling | Rank activity within cohort; `none`, `z`, `rank_all` kept as ablation | Global standardisation | Events per student range 391–937 by year. `rank_all` (homework scores ranked too) is best before the midterm (ensemble 13.8 vs 14.3) and worse after it (10.5 vs 9.4 pre-final). Ranking uses the test cohort's features, never its labels |
| 16 | Rank formula | (rank − 0.5) / n | rank / n | With rank / n a column constant in the training years gets variance 1e-7, and the standardiser blew ridge up to MAE 1,017 on 2022 |
| 17 | Model order | Baselines → ridge, lasso, logistic → random forest, LightGBM → hurdle → ensemble | Start with boosting | 843 rows. A model is kept only if it beats ridge in 4 of 5 test cohorts |
| 18 | Headline model | Ensemble: mean of hurdle, random forest and LightGBM | Pick a model per checkpoint | Beats ridge in 4/5 cohorts pre-midterm and 5/5 post-midterm and pre-final; lowest or tied-lowest MAE at every checkpoint. Single models each pass at only some checkpoints. Fails the rule at early (2/5), where no model passes |
| 19 | Near-zero scores | Hurdle: P(score < 10) × mean low score + (1 − P) × ridge fitted on the rest | Plain regression only | 65 student-years at 0–9 points form a separate mode. Hurdle beats ridge by 0.3–0.6 MAE points; replacing ridge with hurdle inside the ensemble saves 0.1–0.2 more |
| 20 | Loss | MAE objective for LightGBM; Huber as variant | Squared error | Same reason; Huber and MAE differ by under 0.2 points |
| 21 | GRU | Dropped | Stretch goal in the proposal | 843 rows; click features add 2–5 points of gain over homework |
| 22 | Tuning | Leave-one-cohort-out inside the training cohorts | K-fold over pooled rows | Pooled K-fold validates on the cohorts it trained on and overstates transfer |
| 23 | Uncertainty | Bootstrap over students within each test cohort, 1,000 draws | Point estimates | Cohorts have 83–142 students; per-cohort MAE intervals are 3–6 points wide |
| 24 | Error decomposition | Split each cohort's error into mean offset and the rest | Report MAE only | Shows Q3's loss is a level shift, which no model trained on 5–6 cohorts can learn, not a change in which students rank where |
| 25 | Feature drift | Mean \|SHAP\| of LightGBM fitted on 2019–2022 vs 2024–2026; Spearman per feature per year | Compare coefficients across walk-forward models | Walk-forward training sets overlap (2026's contains 2022's), which hides change |
| 26 | Missing course score | 0, with a flag column | Drop the rows | Team decision. These are the students a teacher wants flagged |
| 27 | 2020 | Activity trends only | Impute grades | No grades exist |
| 28 | 2019 letters | Excluded from letter accuracy | Recompute from scale | Letters were assigned by hand; test cohorts start at 2022 anyway |
| 29 | Bonus points | Left in the target | Remove for comparability | It is the graded score; at most 3 points, 2024–2026 only |
| 30 | Synthetic data | Generator in the real file format with planted ability and engagement | Hand-written fixtures per test | Every test runs without student data and uses both homework tools |
| 31 | Figures | Drawn from aggregate tables only, reference palette validated for colorblind separation, direct labels on lines | Default matplotlib colours | Figures can be shared without student rows; two palette colours are below 3:1 contrast, so labels carry identity too |
| 32 | Source control | Git on a private GitHub repo: `main` is the version the team runs, `dev-ish` is Ishvinder's working branch merged into `main` when ready. Colab clones the repo and moves to the latest `BRANCH` on every run. Snapshot script kept for Drive-only use | Snapshots to Drive (until 2026-11-11) | Colab gets the current code with no manual uploads; history and review come for free |
| 33 | Results page | One self-contained HTML file (figures embedded) rebuilt from the tables on every run, with an appended iteration log | Slides or a doc edited by hand | Numbers cannot drift from the tables; one file opens from Drive without other files; the log shows what each change bought |

## Code log

| Date | Module | What it does |
|---|---|---|
| 2026-10-26 | `paths`, `load` | Locate the dataset; load events, grades, calendar, course runs with `year` and `Europe/Tallinn` timestamps |
| 2026-11-11 | `clean` | Adds action, resource, category, homework number, language, exam and Moodle-written flags, course week, hours to the homework's deadline |
| 2026-11-11 | `mappings/event_actions.csv`, `scripts/build_event_actions.py` | 165 (component, event name) pairs → 13 actions. The script drafts and appends; hand edits are kept |
| 2026-11-11 | `homework` | Student × homework table: tool, language, score, first submission time, known-at time and the rule that produced it |
| 2026-11-11 | `targets` | Score, outcome, at-risk, dropout, midterm 1, best midterm, best final |
| 2026-11-11 | `checkpoints` | Four prediction checkpoints plus `end` (trends only) → cutoff per cohort |
| 2026-11-11 | `features` | `as_of` filter; 26 activity, 12 homework, 2 midterm, 2 context features |
| 2026-11-11 | `models` | `CohortScaler`, `CohortSearch`, `Hurdle`, `Average`; 11 regressors and 2 classifiers by name |
| 2026-11-11 | `evaluate` | Three schemes, metrics per cohort, share-based at-risk flagging, win counts against ridge, bootstrap intervals |
| 2026-11-11 | `trends` | Yearly raw-vs-cleaned table, period tests with Holm correction and effect sizes, weekly curves, teacher activity, homework-to-exam link |
| 2026-11-11 | `drift` | Offset decomposition, per-year feature correlations, SHAP by period |
| 2026-11-11 | `figures` | Eight report figures from `reports/tables/` |
| 2026-11-11 | `synth` | Synthetic dataset for tests |
| 2026-11-11 | `scripts/run_all.py` | 188 configurations in about 10 minutes on 8 cores; feature tables, predictions, `reports/tables/*.csv`, `reports/figures/*.png` |
| 2026-11-11 | `report`, `scripts/results_page.py` | `reports/results.html` from tables, figures, hand-written `reports/findings.md` and `reports/results_log.csv`; `--log "change"` appends the run's headline. `run_all.py` rebuilds the page |
| 2026-11-11 | `notebooks/run_pipeline.ipynb` | Colab runner: template setup cell, package and file checks, tests, `run_all.py`, headline table and figures. `run_all.py --quick` now writes to `reports/quick/` (gitignored) so it cannot replace a full run's results; figures skip the offset chart when its model has no in-cohort run |
| 2026-11-11 | notebooks, `README.md` | Git setup: one shared setup cell in every notebook, default `CODE_SOURCE = "github"`, fetch and switch to `BRANCH` on every run |
| 2026-11-11 | `notebooks/cris/`, `README.md` | `otto/` renamed to `cris/` to match the team. README: Drive shortcut to `ml-project` for Colab; open notebooks by upload, which avoids granting Colab access to all private repos |
| 2026-11-11 | notebooks (setup cell) | Token from the Colab secret is stripped (a pasted secret carried 2 whitespace characters and broke the clone URL); a failed clone shows git's error with the token replaced by `<token>` |
| 2026-11-11 | `load`, `run_pipeline.ipynb` | First Colab run (Python 3.13, pandas 2.2.3): 100 tests pass in 130 s. `str.startswith(na=False)` replaces a `fillna` that raised a pandas FutureWarning |
| 2026-11-12 | `figures` | Titles and model labels come from the plotted numbers and the `best` model, not typed text. The quick run's figures said "Ensemble" and "16.5 to 9.4" while showing the hurdle (16.8 to 10.2) |
| 2026-11-12 | `run_pipeline.ipynb`, `README.md` | Colab quick run measured end to end: 43 min on the free runtime (2 vCPUs on one core) vs 4 min on a laptop; headline numbers match the laptop's except pre-final MAE (10.28 vs 10.21, library versions). Full runs stay on laptops (about 2 hours on Colab) |
| 2026-11-12 | tests | 103: leakage (post-cutoff events, scores and submissions change nothing), split order, planted signal, table rules, ensemble, flagging share, offset split, figure titles, real-data counts |

## Open

- **Selection on test cohorts.** The ensemble and the scaling were chosen by comparing results on the
  same test cohorts that report them. The win rule limits this, but an honest final number needs the
  choice made on training cohorts only (leave-one-cohort-out inside each walk-forward step).
- Scaling per checkpoint: `rank_all` is better before the midterm and worse after it; picking per
  checkpoint inside training would make this legitimate.
- Synthetic runs at 1 and 10 million events are not timed.
- Quiz homeworks with no manual-grading events are assumed auto-graded and visible at the deadline; not confirmed with the teacher.
