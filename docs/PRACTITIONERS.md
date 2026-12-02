# For practitioners

Who in industry would use each finding in this repository, and what they would
do differently because of it. One short section per finding, in the order of
`FINDINGS.md`.

Read every section with two limits in mind. The real-data results come from
**one learner** over 190 days, so they show that a problem can occur in a real
log, not how often it occurs across a user base. And every result is
**observational**: no interval was randomly assigned, so nothing here measures
the causal effect of a schedule on recall. The advice below is therefore about
how to evaluate and instrument, not about which schedule to ship.

The audiences, briefly:

- **SRS engine maintainers**: Anki, FSRS and its ports, SuperMemo-style
  schedulers, anyone who writes the code that picks the next interval.
- **Consumer edtech analytics teams**: Duolingo-style apps with review or
  practice queues, whose dashboards report retention by delay.
- **Flashcard and corporate-training / LMS vendors**: products that schedule
  refreshers for compliance or onboarding content under a daily time budget.
- **Benchmark builders**: people ranking scheduling algorithms or memory models
  on observational review logs, including the open `srs-benchmark` effort.

---

## 1. Nearly half of a raw log is same-session re-drills

**Who.** Benchmark builders; SRS engine maintainers who publish evaluation
numbers; anyone training a memory model on an Anki export.

**What changes.** Filter learning-step and relearning-step reviews out of any
retention evaluation before computing log loss. On the bundled export they are
44% of post-first-exposure rows and they recall at 0.72 where every curve
predicts near 1.0; leaving them in took every fitted family from roughly 0.5
nats to about 1.8. Where the log
has a review-state column, filter on it. Where it does not, filter on elapsed
time, and do it on the clock (finding 2c), not on a day index.

## 2. Observed recall rises before it falls with the interval

**Who.** Benchmark builders; analytics teams that plot "recall by days since
last review".

**What changes.** Plot the observed interval-recall shape, with row counts per
band, before fitting or ranking anything. If it is not monotone, a ranking of
monotone curve families is a ranking of degrees of misfit, and the benchmark
report should say so next to the leaderboard. Report the peak as a range over
reasonable binnings, never one band.

## 2b. Much of the rise is which cards earn long intervals

**Who.** Consumer edtech analytics teams; product managers reading retention
dashboards.

**What changes.** A pooled "retention at 7 days vs 2 days" chart compares
different items, and the scheduler sends the easy ones further out. Add a
within-item view (each item's recall relative to its own mean) beside any
pooled chart. On the bundled export the within-card association between log
interval and recall is about twice as negative as the pooled one, so the pooled
chart can make forgetting look gentler than it is. Treat the size of the
composition share as uncertain: it moves between roughly 45% and 76% across
reasonable analysis choices here.

## 2c. Day-index intervals misfile reviews; keep the clock

**Who.** Data engineers who export or publish review logs; dataset curators;
SRS engine maintainers who choose what the revlog stores.

**What changes.**

- **Keep the timestamp.** A published dataset that keeps only a day offset
  cannot answer sub-day questions at all, and its day boundary becomes part of
  every downstream result. On the bundled export, a UTC-midnight day index
  scored 30 short re-drills that straddled midnight as one-day retention tests
  and discarded 370 genuine next-day reviews as re-drills.
- **If a day index is unavoidable, define it in the learner's local time and
  state the rollover hour.** Moving the boundary alone moved the composition
  share between 52% and 76%. With the boundary in this learner's quiet hours,
  as the export adapter now places it, the day index and the clock agree on
  every retention test, but the share is still 59% on days against 46% on the
  clock.
- **Compute intervals from the clock** and keep a per-row fallback for missing
  timestamps, as `revlogid.clock` does.

## 3. Every monotone family loses to a constant

**Who.** Benchmark builders; vendors who market a "more accurate memory model".

**What changes.** Always report skill against a constant at the *training* base
rate, not only log loss or AUC against other models. A model that beats its
rivals while losing to a constant has not learned anything about memory on that
log. Keep the test-set base rate as an upper bound only; no deployed model
knows it.

## 4. The interval is the scheduler's choice, not an experimental condition

**Who.** SRS engine maintainers; LMS vendors; anyone who would like to estimate
a forgetting curve from their own product data.

**What changes.** The only fix is design, not modelling: add a small random
jitter to scheduled intervals (for example a few percent either way, logged
per review) so some variation in delay is independent of the item's history.
That turns an observational log into one where the effect of delay is
identifiable, at little cost to learners. Record the jitter in the log; an
un-logged jitter identifies nothing.

## Track 3: a greedy budget scheduler versus an FSRS-style target

**Who.** Corporate-training and LMS vendors with a fixed daily review budget;
SRS products with a "max reviews per day" setting.

**What changes.** In this simulation the comparison flips sign with the assumed
memory model and is tunable through the greedy horizon, so a claim that one
policy "maximises retention" under a budget is a claim about the model it was
simulated under. Ask for the sensitivity table, not the best row. This is a
simulation and not a live A/B result.

## Track 8: session length and time of day

**Who.** Growth and notification teams choosing when to prompt study.

**What changes.** Within this learner, long sessions go with lower recall and
some hours with higher recall, but a hard day can produce a long session as
easily as the reverse, and the local hour depends on an assumed UTC offset.
These are not evidence for notification timing. Randomise the prompt time if
the question matters.

## Tracks that could not run here (4, 5, 6, 7)

Built and tested, refused by the capability model on single-learner data. Who
would use them once multi-learner data is available:

- **Track 4, item difficulty** (IRT and knowledge tracing vs lexical
  heuristics): content authors and course designers deciding which items to
  rewrite or split.
- **Track 5, desirable difficulty**: product teams tempted to make reviews
  harder on purpose; the track shows how a near-failure confound inflates that
  effect if latency is not residualised.
- **Track 6, interference**: course designers sequencing similar items; its
  permutation null is what separates similarity from the scheduler's choice of
  which items share a session.
- **Track 7, attrition**: retention and growth teams; dropout is inferred from
  silence, so a device switch looks the same as quitting.

## The capability model and the audit track

**Who.** Any data or ML evaluation team working on clustered behavioural logs.

**What changes.** Declare what a dataset structurally supports (wall clock,
item text, number of independent learners) and make an analysis refuse to run
when the source cannot answer it. Before this check existed here, a one-learner
file produced a zero-width "significant" confidence interval. The audit track's
four error families (aggregation conflation, pseudo-replication, unstable sign,
assumption dependence) are a reusable review checklist for any evaluation
report.
