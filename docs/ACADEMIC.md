# Academic positioning

Where each finding sits in the research literature, what identification gap
the repository addresses, and where the work could be submitted. This
complements `docs/LITERATURE.md`, which records the search that was run after
the results existed and what it changed. That file is the audit trail; this one
is the map.

**Citation standard.** Every work below is one the author is confident exists
with the venue and year given. Any citation not checked against the source must
be marked **unverified** until it is; the one that was so marked (the Bjork 1994
chapter) was checked against a bibliographic record in December 2026, and none
is unverified now.
Nothing here is a claim about what a paper says beyond the one-line summary,
and those summaries are from memory of the papers, not from a fresh reading.

**Scope that applies to every row.** The real-data results come from one
learner over 190 days. Each venue fit below is conditional on that: most of
these venues would expect either more learners or an explicit framing as a
methods demonstration.

---

## The gap, in one paragraph

The forgetting-curve literature from Ebbinghaus onwards estimates retention as
a function of delay under experimenter-controlled delays. Industrial spaced
repetition then fits the same functional forms to logs in which the delay is
chosen by the scheduler from the item's history. In causal-inference terms the
treatment (delay) is assigned by a known, history-dependent policy, so the
marginal delay-recall association mixes the effect of delay with selection on
item strength. Prior work on scheduling (Tabibian et al. 2019) checks for
item-difficulty selection when comparing *policies*; what this repository adds
is a measured demonstration, on a real log, that the *curve itself* is not
identified from such data: the observed association is non-monotone, every
monotone family loses to a constant, and between-card composition accounts for
a substantial but imprecisely determined share of the rise. It also supplies
the tooling (capability gates, adversarial re-runs, claim guards) to check
whether a given log has the problem.

---

## Finding by finding

### 1. Re-drills are half the log

- **Closest work.** Settles & Meeder (2016), "A Trainable Spaced Repetition
  Model for Language Learning", ACL: half-life regression on Duolingo traces,
  where the unit is a session rather than a single retrieval. Reddy et al.
  (2016), "Unbounded Human Learning: Optimal Scheduling for Spaced
  Repetition", KDD: filtering choices on Mnemosyne logs. Ye, Su & Cao (2022),
  "A Stochastic Shortest Path Algorithm for Optimizing Spaced Repetition
  Scheduling", KDD: the FSRS line of work on Anki-style logs, which separates
  learning-state reviews.
- **What is new here.** The size of the problem on a raw export without a state
  column (44% of intervals) and the penalty for keeping them (every fitted
  family goes from roughly 0.5 to about 1.8 nats of held-out log loss).
- **Gap filled.** Measurement validity: which rows are retention tests at all.

### 2. Non-monotone observed recall

- **Closest work.** Ebbinghaus (1885), *Über das Gedächtnis* (English
  translation 1913); Rubin & Wenzel (1996), "One hundred years of forgetting: A
  quantitative description of retention", Psychological Review; Wixted &
  Ebbesen (1991), "On the form of forgetting", Psychological Science. All
  establish monotone decay under controlled delays. Cepeda et al. (2008),
  "Spacing effects in learning: A temporal ridgeline of optimal retention",
  Psychological Science, find a non-monotone relation between the *study gap*
  and later recall in a randomised design, which is a different quantity from
  the one here and must not be conflated with it.
- **What is new here.** A non-monotone marginal association between the
  scheduled interval and recall in a scheduler-driven log, with every monotone
  family losing to a constant.
- **Gap filled.** Identification: the shape is a property of the assignment
  mechanism, not of memory.

### 2b. Composition versus within-card change

- **Closest work.** Robinson (1950), "Ecological correlations and the behavior
  of individuals", American Sociological Review; Mundlak (1978), "On the
  pooling of time series and cross section data", Econometrica. The
  between/within decomposition is standard in econometrics and is applied here
  to items within a learner.
- **What is new here.** The decomposition applied to a forgetting curve, and
  the observation that pooling understates forgetting (the within-card
  association is roughly twice as negative).
- **Gap filled.** Aggregation: a population-level curve read as an item-level
  one.

### 2c. Clock-resolved intervals

- **Closest work.** No direct prior work found on day-index discretisation in
  review logs; the closest general reference is the measurement-error
  literature on coarsened covariates (no specific citation is offered, to avoid
  an unverified one).
- **What is new here.** A documented case where a published-dataset convention
  (day offsets with the timestamp dropped) misfiles retention tests in both
  directions and moves a headline figure across a 52%-76% range; and that
  placing the boundary in the learner's quiet hours removes the misfiling but
  not the resolution effect (59% on days, 46% on the clock).
- **Gap filled.** Data provenance: how a preprocessing convention becomes part
  of a scientific result.

### 3. All monotone families lose to a constant

- **Closest work.** Pavlik & Anderson (2008), "Using a model to compute the
  optimal schedule of practice", Journal of Experimental Psychology: Applied;
  Lindsey et al. (2014), "Improving students' long-term knowledge retention
  through personalized review", Psychological Science; the open-spaced-
  repetition `srs-benchmark` (software, not a paper). These evaluate models by
  predictive fit on observational data.
- **What is new here.** Skill against a training-rate constant as a required
  baseline, and the result that on this log no monotone family clears it.
- **Gap filled.** Evaluation: predictive fit is not evidence about the curve
  when the design does not identify it.

### 4. Scheduler endogeneity

- **Closest work.** Tabibian et al. (2019), "Enhancing human learning via
  spaced repetition optimization", PNAS, which checks for item-difficulty
  selection bias in a policy comparison. Heckman (1979), "Sample selection bias
  as a specification error", Econometrica, for the general mechanism.
- **What is new here.** Nothing about the mechanism; the measured shape and
  magnitude are the contribution, as `docs/LITERATURE.md` records.
- **Gap filled.** Applied identification in learning analytics.

### Track 3: budget-constrained scheduling (simulation)

- **Closest work.** Tabibian et al. (2019); Reddy et al. (2016); Ye, Su & Cao
  (2022); Pimsleur (1967), "A memory schedule", Modern Language Journal;
  Leitner (1972), *So lernt man lernen*.
- **Positioning.** A sensitivity analysis showing the policy ranking is a
  function of the assumed memory model. Not a new scheduler.

### Track 8: timing

- **Closest work.** Cepeda et al. (2006), "Distributed practice in verbal recall
  tasks: A review and quantitative synthesis", Psychological Bulletin, for
  spacing; time-of-day effects on memory have a literature that was not
  searched here, so none is cited.
- **Positioning.** Within-person, observational, conditional on an assumed UTC
  offset. Not a contribution on its own.

### Tracks 4-7 (built, not yet run on real data)

- **Track 4.** Item response theory (Rasch 1960; Lord 1980) and Bayesian
  knowledge tracing (Corbett & Anderson 1994, "Knowledge tracing: Modeling the
  acquisition of procedural knowledge", User Modeling and User-Adapted
  Interaction) versus lexical heuristics on Duolingo traces.
- **Track 5.** Desirable difficulties (Bjork 1994, "Memory and metamemory
  considerations in the training of human beings", in Metcalfe & Shimamura
  (Eds.), *Metacognition: Knowing about Knowing*, MIT Press, pp. 185-205).
- **Track 6.** Interference (Underwood 1957, "Interference and forgetting",
  Psychological Review).
- **Track 7.** Survival analysis of dropout (Cox 1972, "Regression models and
  life-tables", JRSS B).

---

## Candidate venues

| venue | type | fit |
| --- | --- | --- |
| EDM (Educational Data Mining) | conference, short and long papers | The core audience for modelling learner logs; a short paper on findings 2-2c fits its methods track. |
| ACM L@S (Learning at Scale) | conference, short papers and work in progress | Values evaluation of at-scale learning systems; the benchmark-validity angle is the hook. |
| LAK (Learning Analytics and Knowledge) | conference | Practitioner-facing analytics; finding 2b (pooled dashboards understate forgetting) is the natural fit. |
| Journal of Learning Analytics | journal | Open access, accepts methodological papers; a fuller version with multi-learner data. |
| Journal of Educational Data Mining | journal | Longer methodological treatment including the capability model and audit track. |
| CogSci (Cognitive Science Society) | conference, 6-page papers | Bridges memory research and applied logs; the "curve is not identified" argument speaks to cognitive modellers. |
| Behavior Research Methods | journal | Tools and methods for behavioural data; the harness itself (capability gates, claim guards) is the contribution. |

---

## Closest to a submittable short paper

**Findings 2, 2b and 2c together, as an EDM short paper or an L@S
work-in-progress paper**: "Forgetting curves fitted to scheduler-driven review
logs are not identified: a measured demonstration".

What it has: a real, openly licensed log; a pre-fit shape check; a family
comparison with a constant baseline; an adversarial re-run including the
clock-resolved one; a card-clustered bootstrap; reproducible provenance.

What it still needs, in order:

1. **More than one learner.** Even ten raw exports with wall clocks would let
   the composition share and the non-monotonicity be reported across learners
   rather than within one. This is the blocker in `ROADMAP.md`.
2. **A within-card control for time-varying strength.** Demeaning removes fixed
   card properties; a card that is getting stronger over time still confounds
   the within-card rise. A model with a card-specific trend, or the lapse
   history as a time-varying covariate, is the next step.
3. **A comparison with the `srs-benchmark` evaluation protocol**, once its data
   licence question is settled (see `docs/DATA.md`).
4. **A fresh literature check** with the specific question "non-monotone
   delay-recall in scheduler logs", run in the venue's own proceedings.
5. **A pre-stated falsifier** for the multi-learner run, written before the
   data is opened, matching the ones in `FINDINGS.md`.
