# Track prompts

Each block is standalone and paste-ready into a fresh session. Every one assumes
the shared layer is installed (`pip install -e .`) and that the datasets in
`docs/DATA.md` are already on disk. No track may go looking for data.

Changes from the original eight-track sketch, all forced by what the two
datasets actually contain:

- Tracks 4 and 6 moved from Anki to Duolingo. Anki cards are anonymised
  integers, so lexical features and orthographic similarity cannot be computed
  there at all.
- Track 7 moved from Duolingo to Anki. A two-week left-truncated window has no
  time-to-dropout in it.
- Track 8 split. Time of day is Duolingo only, because the published Anki
  builder drops `review_time`. Session position survives on Anki.
- Track 3's baseline changed from SM-2 to FSRS. Beating SM-2 is published and
  would re-derive a known result.
- Track 9 added as the falsification track. The original eight had none, and in
  every prior repo that step is where the real findings came from.

Run order: 2, 4, 5, 3, 6, 8, 7, 9. Tracks 2 and 4 are the two independent model
fits and everything downstream leans on one of them.

**Every track is built.** `scripts/run_all.py` runs them in
dependency order and assembles `FINDINGS.md`. The prompts below are kept for the
record and for anyone re-deriving a track independently, which is exactly what
track 9 does; where the build diverged from the prompt, a note says how.

---

## Track 2: forgetting curve model comparison

**Built.** See `tracks/forgetting_curves/`. The prompt is kept for the record and for anyone re-deriving the track independently, which track 9 will do.

```
Build track 2 (forgetting-curves) as a standalone module in tracks/forgetting_curves/.

QUESTION: which forgetting-curve family best predicts held-out recall in real Anki
review logs, and does the ranking change between per-item, per-learner and pooled fits?

DATA: local Anki logs via revlogid.adapters.anki_revlogs.load(root=...).
Call revlogid.tracks.require_for("forgetting-curves", rs.capabilities)
before anything else; it will fail loudly if the source cannot answer the question.
Do not substitute synthetic data if the path is missing: stop and say so.

METHOD: implement four families as separate fitted models with a shared predict
interface: (a) Ebbinghaus exponential in elapsed time, (b) power law, (c) two-component
stability/retrievability with a fitted decay exponent, (d) a Leitner box heuristic as
the floor. Fit each under three pooling regimes (pooled, per-learner random intercept,
per-item random intercept). Compare on held-out log-loss and calibration, using
revlogid.splits.blocked_group_temporal so the test side is both a
different learner and a later date. Report Brier score and a reliability curve, not
just log-loss, because a model can win on log-loss while being badly calibrated in the
long-interval tail that scheduling actually depends on.

DELIVERABLES:
- models module with one class per family and a common fit/predict API
- comparison harness producing a model x pooling table
- tests pinning every headline number so it fails on drift
- calibration plot per family and a residual-vs-interval plot
- FINDINGS section: headline number, method, what would falsify it, caveats

STANDARDS: grouped and temporal splits only, never row-level. State the interval range
over which each ranking holds, since the families are near-indistinguishable at short
intervals and separate only in the tail. Report the tail sample size. Negative or
null results are fine and get reported as such.
```

---

## Track 4: item difficulty modelling

**Built.** See `tracks/item_difficulty/`. Note the prompt below predates the cold-learner / known-learner split, which the build added; a re-derivation should keep both regimes.

```
Build track 4 (item-difficulty) as a standalone module in tracks/item_difficulty/.

QUESTION: do IRT and BKT models of item difficulty beat lexical heuristics (corpus
frequency, string length, past success rate) at predicting the next response?

DATA: Duolingo learning traces via
revlogid.adapters.duolingo_hlr.load(path=...). Call
revlogid.tracks.require_for("item-difficulty", rs.capabilities) first.
This track is on Duolingo specifically because it needs lexeme_string; it is not
runnable on the Anki logs.

METHOD: fit a 1PL and a 2PL IRT model and a BKT model, against three baselines:
per-item historical success rate, lexeme length, and lexeme frequency derived from the
corpus itself (rank of lexeme occurrence count in the dataset). Compare on held-out
log-loss under revlogid.splits.group_kfold(group="learner_id").

Every likelihood must be weighted by the `trials` column. The outcome is a session
proportion over session_seen exercises, not a Bernoulli draw, and treating it as one
throws away the denominator and understates standard errors. A test should assert that
the weighted and unweighted fits differ, so this cannot silently regress.

DELIVERABLES:
- IRT and BKT implementations, baseline implementations, comparison harness
- tests pinning the headline accuracy numbers and the trials-weighting behaviour
- item difficulty distribution figure, and difficulty vs frequency scatter
- FINDINGS section, including where the heuristic is as good as the model, which is
  the useful half of the result

STANDARDS: report the interval over which the comparison holds. Do not claim a
difficulty parameter is "the item's difficulty" outside this learner population.
```

---

## Track 5: desirable difficulty

**Built.** See `tracks/desirable_difficulty/`. The build added a third specification (within-pair) and a learner-clustered bootstrap that the prompt did not ask for; keep both in any re-derivation.

```
Build track 5 (desirable-difficulty) as a standalone module in tracks/desirable_difficulty/.

QUESTION: is desirable difficulty visible in real review logs once item difficulty and
learner ability are controlled for?

DATA: Anki logs (the only one of the two sources with response latency; the public
Duolingo release has none). require_for("desirable-difficulty", caps) first.

METHOD: difficulty proxy at time T is response latency on a successful review,
residualised against learner mean latency and item mean latency so it measures
"harder than usual for this learner on this item" rather than "slow learner" or "long
card". Outcome is recall at the next review of the same item. Mixed-effects logistic
model with learner and item random effects, controlling for elapsed interval, review
index, and prior success rate.

The confound to address head-on, not in a caveat at the end: items graded hard may
simply be harder items, and slow responses may indicate a lapse in progress rather
than productive effort. Run the model both within-item (does a slower-than-usual
response on THIS item predict better later recall of THIS item) and between-item, and
report both. Only the within-item version speaks to the hypothesis.

DELIVERABLES:
- mixed-effects module, within- and between-item specifications
- tests pinning the coefficients and their confidence intervals
- effect-size figure with the interval on the x-axis
- FINDINGS section stating plainly that this is observational, and specifying the
  randomised difficulty manipulation that would be needed to establish causality

STANDARDS: no causal language anywhere. If the effect is null, that is the finding.
```

---

## Track 3: budget-constrained scheduling

**Built.** See `tracks/budget_scheduler/`. The build found that the greedy objective has to be integrated retention, not retention at a single horizon date, and that the conclusion depends on the assumed curve family. Both belong in a re-derivation.

```
Build track 3 (budget-scheduler) as a standalone module in tracks/budget_scheduler/.

QUESTION: under a fixed daily review budget, does a retention-maximising schedule beat
FSRS's own scheduler?

DATA: Anki logs, plus the fitted model from track 2 as the simulation environment.
require_for("budget-scheduler", caps) first.

METHOD: same mathematical shape as a resource-constrained carbon-aware scheduler, with
a memory-decay objective instead of an emissions one: maximise expected retention
across all items subject to at most N reviews per day. Formulate as an MILP and as a
greedy marginal-gain heuristic, and report the optimality gap between them, since the
greedy version is the only one that would ship.

Baselines, in increasing order of difficulty: review-everything-due, SM-2 fixed
intervals, and FSRS's own scheduler. The first two are already known to be beatable;
only the FSRS comparison is an open question, and the headline number must be the
FSRS one. Report the other two as a sanity check that the harness reproduces known
results, not as the finding.

DELIVERABLES:
- optimiser (MILP + greedy), simulation harness, policy implementations
- headline number: percentage retention change vs FSRS at a stated daily budget
- sensitivity across budgets, and across the track 2 model used as the environment
- tests pinning the headline and the greedy-vs-MILP gap

STANDARDS: this is a simulation against a fitted model, not a live A/B result, and the
finding must say so in the first sentence. Rerun the headline under at least two
different track 2 model families; if the sign of the result depends on which memory
model is assumed, that dependence IS the finding.
```

---

## Track 6: interference and transfer

**Built.** See `tracks/interference/`. The build added the permutation null over session co-occurrence, which the prompt did not ask for and which turned out to be the whole point: without it the coefficient cannot be separated from scheduling.

```
Build track 6 (interference) as a standalone module in tracks/interference/.

QUESTION: does reviewing similar items close together depress retention (interference),
and does related prior knowledge raise it (transfer)?

DATA: Duolingo learning traces. Needs lexeme_string, language pair, and real
timestamps, so it is not runnable on the Anki logs.
require_for("interference", caps) first.

METHOD: similarity between lexemes from (a) orthographic edit distance on the surface
form, (b) shared lexeme tag components in the lexeme_string, (c) same-language-pair
membership. Test whether temporal proximity of similar items within a session predicts
lower recall of both, using a mixed-effects model with learner and item random effects.
Transfer: for learners appearing with more than one learning_language, test whether
prior exposure to a cognate in language A predicts higher first-window recall in
language B.

The transfer half is likely underpowered: multi-language learners are a small slice of
a two-week window. Compute and report the number of qualifying learners BEFORE fitting,
and if it is too small, say so and drop that half rather than reporting a noisy
estimate.

DELIVERABLES:
- similarity module, mixed-effects module, power report
- tests pinning the headline and the qualifying-learner counts
- FINDINGS section, explicitly reporting the abandoned half if it is abandoned

STANDARDS: the two-week window means "long-term retention" is not measurable here.
Any retention claim must be scoped to within-window intervals and state the maximum.
```

---

## Track 8: timing and spacing effects

**Built.** See `tracks/timing/`. The build hard-blocks hour-of-day features unless a UTC offset is stated.

```
Build track 8 (timing) as a standalone module in tracks/timing/.

QUESTION: beyond interval length, does timing add predictive power?

DATA: split by what each source can answer, and say so in the findings.
- Time of day and day of week: Duolingo only. The published Anki builder derives
  day_offset from review_time and then drops review_time, so wall clock is
  unrecoverable there. require_for("timing", caps) enforces this.
- Session position and session length: both sources. Anki via elapsed_seconds,
  Duolingo via timestamp gaps. Define a session as activity with no gap longer than
  one hour, matching the convention used in prior work on this dataset.

METHOD: add timing features as covariates to the best model from track 2 (session
features) and to a comparable model fitted on Duolingo (clock features), and test
whether they improve held-out log-loss under a grouped split. Likelihood-ratio or
nested-model comparison, not just a delta in the metric.

DELIVERABLES: feature module, nested-model comparison, tests pinning the deltas,
FINDINGS section

STANDARDS: a null result is the expected outcome and is fine. Report the effect size
with a confidence interval, so "no effect" is distinguishable from "underpowered".
Time-of-day results are confounded with time zone, which the Duolingo release does not
give: UNIX timestamps are absolute, and a learner's local hour is unknown. Either
restrict to a single-country-dominant language pair and state the assumption, or drop
the claim. Do not silently treat UTC hour as local hour.
```

---

## Track 7: attrition

**Built.** See `tracks/attrition/`. The build added a Schoenfeld proportional-hazards check and a three-threshold stability verdict.

```
Build track 7 (attrition) as a standalone module in tracks/attrition/.

QUESTION: what predicts abandoning study, and do early and late dropout have different
hazard predictors?

DATA: Anki logs only. The original plan assigned this to Duolingo; a two-week
left-truncated window contains no time-to-dropout, and require_for("attrition", caps)
will refuse it for that reason.

METHOD: dropout is not observed in this data, only inferred, and the definition is the
single most important choice in the track. Define it as a gap exceeding some threshold
with no subsequent activity before the end of the observation window, and treat the
final gap as right-censored. Run the entire analysis at three thresholds (for example
30, 60 and 90 days) and report all three; if the hazard ratios change sign or
significance across thresholds, that instability IS the finding.

Kaplan-Meier plus Cox proportional hazards, covariates: review frequency, accuracy
trend, retention-rate trajectory, deck breadth, mean interval. Test the proportional
hazards assumption explicitly (Schoenfeld residuals) rather than assuming it, and split
early vs late windows to test whether predictors differ.

DELIVERABLES: survival module, hazard ratio table across all three thresholds, KM
curves segmented by covariate, PH-assumption diagnostics, tests pinning hazard ratios

STANDARDS: a learner who stops appearing may have switched devices, exported their
collection, or been excluded by the dataset sampling. State this as a limitation on
the headline, not in a footnote. Do not describe inferred dropout as observed dropout.
```

---

## Track 9: falsification

**Built.** See `tracks/audit/`. The four error families it checks are encoded as reusable functions, not bespoke checks.

```
Build track 9 (falsification) as a standalone module in tracks/falsification/.

QUESTION: which findings from tracks 2 through 8 survive an independent re-derivation?

METHOD: pick the three strongest headline numbers from the other tracks and attempt to
re-derive each by a route that shares as little machinery as possible with the original.
Different estimator, different split scheme, different subsample of learners, different
pooling regime. Where a finding rests on a modelling choice, vary that choice.

Specific things to attack first, based on where prior repos broke:
- Any statistic computed on aggregated units that is then quoted as if it were computed
  on individual units. Recompute at both levels and check whether the number moves. A
  previous repo overstated a correlation by up to 3.9x this way.
- Any comparison whose arms turn out to be backed by very few independent learners. Run
  revlogid.splits.independence_check over every reported comparison.
- Any effect whose sign flips with resample count or seed. Rerun each headline at two
  different seeds and two different sample sizes; if the sign is not stable, replace the
  point estimate with a negligible band and a three-way verdict.
- Track 3's dependence on the track 2 model. If a different memory model reverses the
  scheduling conclusion, the scheduling conclusion is about the model, not about
  scheduling.

DELIVERABLES:
- an audit module that re-derives each targeted claim independently
- a table of holds / qualified / fails
- tests pinning both the original and the re-derived numbers, so a later drift in
  either is caught
- corrections propagated everywhere the affected number appears, not just in one
  paragraph. Write a check_claims.py that greps quoted figures out of the markdown and
  verifies them against the code that produces them, and run it in CI.

STANDARDS: a failed replication is a good outcome and gets the same prominence as a
successful one. Do not soften a retraction into a caveat.
```
