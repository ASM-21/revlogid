# revlogid

**Rule tested:** Forgetting curves fit to Anki review logs measure memory. **Verdict: Fails.**

**rev·log·id** — identification of forgetting curves from Anki `revlog` data, and
why it fails.

[![tests](https://github.com/ASM-21/revlogid/actions/workflows/ci.yml/badge.svg)](https://github.com/ASM-21/revlogid/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/1393146501.svg)](https://zenodo.org/badge/latest-doi/1393146501)
[![DOI-ready: CITATION.cff](https://img.shields.io/badge/cite-CITATION.cff-blue)](CITATION.cff)
[![licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-green)](LICENSE)

### Forgetting curves fit to Anki review logs measure the scheduler, not memory.

`revlog` is Anki's review-history table. `id` is the identification problem: the
forgetting curve is not identified from that data, because the scheduler chose
the intervals.

A nine-track investigation of spaced repetition, built to falsify its own
results. Real review logs, grouped cross-validation, permutation nulls, and an
audit track whose job is to withdraw the other tracks' claims.

If you benchmark SRS algorithms on observational review logs — FSRS, SM-2,
Anki's scheduler, anything — the result below is a problem for your evaluation,
and this repo is the harness for checking whether it bites you.

## The result

On a real 12,580-review Anki log, **recall gets better as the interval gets
longer**, before collapsing at the long end:

| interval | reviews | recall |
| --- | --- | --- |
| 1-3 days | 3,180 | 0.774 |
| 3-7 days | 1,610 | 0.843 |
| 7-14 days | 713 | **0.861** |
| 14-30 days | 626 | 0.693 |
| 30+ days | 243 | 0.436 |

Forgetting curves cannot look like that. Every family in the literature —
exponential, power-law, two-component, Leitner — imposes recall that falls
monotonically with delay, so on this data all four are misspecified *together*,
and every one of them loses to predicting a constant (best skill -0.01 against a
training-rate baseline, from the Leitner lookup table; the best fitted curve is
-0.02, averaged over five folds that individually go both ways).

The cause is that **the interval is not an experimental condition, it is the
scheduler's opinion.** Anki gives long intervals to cards you keep getting
right, so long-interval reviews are a selected sample of easy, well-learned
cards. Conditioning on how often a card has been failed shrinks the rise but
does not remove it. Past two weeks genuine forgetting takes over and recall
falls off a cliff.

The practical consequence: fitting a forgetting curve to scheduler-driven review
logs estimates the scheduler as much as the memory. This is an endogeneity
problem, not a modelling one, and no better curve family fixes it. It would take
randomised interval assignment, or a population large enough to compare learners
who happened to receive different intervals for comparable cards.

**Much of that rise is not memory, it is bookkeeping.** Comparing *different*
cards at different intervals confounds the delay with which cards earn long
intervals. Removing each card's own mean and asking whether *that card* recalls
better after a longer gap leaves the shape intact but shrinks the rise by 59%,
and moves the peak earlier. Across every alternative binning and pooling choice
tested, the peak lands somewhere between 3 and 21 days, so it is a range rather
than a point.

That 59% is measured on a day index, and it is less solid than it looks.
With intervals measured on the wall clock, the same demeaning shrinks it by 46%,
with a card-clustered bootstrap interval of 28-63%, and at day resolution the same
figure lands anywhere from 52% to 76% depending only on where midnight is
drawn (63% under the UTC midnight this repo used before, 59% under the
learner's own rollover hour). "Roughly half, imprecisely" is the statement the
data supports.

What does not shrink is the fall. The within-card association between log
interval and recall is **2.29x more negative** than the pooled one, so comparing
across cards does not just inflate the rise, it *understates forgetting*. The
composition effect runs in both directions and the second is the more dangerous
one for anyone fitting a curve to this data.

The adversarial re-run that established this is
`tracks/forgetting_curves/challenge.py`; it sweeps the re-drill threshold, four
binnings, and pooled-versus-within-card. At day resolution three of those sweeps
were vacuous, because every threshold under a day selects the same rows. Track
2c (`tracks/forgetting_curves/clock.py`) re-runs them on the wall clock, which
leaves 0 of the nine sweeps vacuous; the non-monotone shape survives all nine.
It also found that a UTC-midnight day index misfiled rows in both directions: 30
re-drills (median gap ten minutes) that straddled UTC midnight were scored as one-day
retention tests, and 370 genuine next-day reviews were discarded as re-drills.
Starting study days at the learner's rollover hour fixes both: against that
index the clock reclassifies 0 rows, so the two agree on which reviews are
retention tests and differ only in how finely each interval is measured.

> **Scope.** The mechanism is not new. Selection effects in spaced-repetition
> logs are a recognised hazard, and Tabibian et al. (PNAS 2019) devote an
> appendix to ruling out item-difficulty selection bias in their own scheduling
> comparison. What is offered here is a measured, reproducible demonstration of
> the shape and magnitude on a specific real log, and the consequence that all
> four monotone families lose to a constant on it. This is one learner over 190
> days; it is not a population estimate, and the non-monotonicity may not
> generalise. `docs/LITERATURE.md` records the search and what it changed.

```bash
pip install -e ".[dev]"
python -m tracks.forgetting_curves.run --anki-export data/anki_export_josh.csv
python scripts/run_all.py --synthetic --quick   # every track, no download needed
```

## What else is in here

| track | question | source | status |
| --- | --- | --- | --- |
| 1 ingest + capability model | which questions can each dataset actually answer | all | built, 32 tests |
| 2 forgetting curves | which decay family predicts held-out recall | Anki | built, 34 tests |
| 2c clock resolution | does the headline survive sub-day intervals | Anki export | built, 20 tests |
| 3 budget scheduler | does a retention-maximising schedule beat FSRS | simulation | built, 22 tests |
| 4 item difficulty | do IRT and BKT beat lexical heuristics | Duolingo | built, 30 tests |
| 5 desirable difficulty | is it visible once ability and difficulty are absorbed | Anki | built |
| 6 interference | does similarity depress retention beyond scheduling | Duolingo | built, 32 tests |
| 7 attrition | what predicts abandoning study | Anki | built |
| 8 timing | does timing add anything beyond interval | split | built |
| 9 falsification | which headlines survive an independent re-derivation | all | built, 13 tests |

Tracks 5, 7 and 8 share a test file (27 tests). The shared grouping helpers
have 9 more, provenance 9, power 12, and the real-data fixture 17.

## The idea the repo is built around

A track should not be able to run on data that cannot answer its question. Every
dataset declares what it structurally supports, every track declares what it
structurally needs, and the mismatch is an exception rather than a footnote:

```python
from revlogid import tracks
from revlogid.adapters import anki_export

rs = anki_export.load("data/anki_export_josh.csv")
tracks.require_for("desirable-difficulty", rs.capabilities)
# CapabilityError: track 5 (desirable-difficulty) is not identifiable from
# 'anki-export':
#   - has 1 learner(s), and this claim needs at least 20 independent learners.
#     Anything resampled or grouped over learners here would be a resample of
#     the same person.
```

That check is not decorative. Before it existed, running track 5 on that exact
file returned a **zero-width confidence interval of [-0.175, -0.175] with
`excludes_zero: True`** — a confident significant finding manufactured by
resampling one person twenty times.

`revlogid-fit-report` prints the whole table for any source.

## What each track is built to avoid

**Track 2** decomposes rather than ranks: exponential vs power-law isolates the
decay shape, power-law vs two-component isolates the strength model, and a
Leitner lookup table is the floor a fitted family has to clear to earn its
parameters. It excludes first exposures and same-session re-drills — on the real
export the latter were 44% of all intervals, and leaving them in put every
fitted family near 1.8 nats, far behind the lookup table at 0.5. Study days start
at the learner's own rollover hour, inferred from their quiet hours, not at UTC
midnight, which fell inside this learner's sessions. Each held-out card's
earlier reviews are replayed as context before its test rows are scored, so a
stateful family is not judged on a card it has been made to forget; nothing is
fitted on that context. `docs/LITERATURE.md` records what both corrections moved.

**Track 3** reports its conclusion against the memory model it assumed. The
greedy objective is *integrated* retention, not retention at one future date;
scoring a single date makes the policy defer items about to be forgotten.

**Track 4** scores under two splits that answer different questions, because
cold-learner and known-learner regimes can disagree about whether the fitted
model wins at all. Frequency is computed on training rows only, since the corpus
is the dataset.

**Track 5** residualises latency against learner and item means and controls for
the learner's own grade. Latency measures effort *and* how close the retrieval
came to failing; uncontrolled, the test fired on 12.5% of null replicates
against a nominal 5%, and adding learners did not fix it because it is a
confound, not a sample size. With the control, 6.2%.

**Track 6** compares against a permutation null that reshuffles which items sit
together in a session, because co-occurrence is chosen by the scheduler. Its
transfer half carries an identifiability gate: if donor vocabularies are
near-copies of each other, permuting removes nothing and the test reports "not
identified" instead of a comfortable null.

**Track 7** treats dropout as inferred, never observed, runs at three thresholds,
and tests proportional hazards rather than assuming it.

**Track 8** refuses to build hour-of-day features unless you state an assumed UTC
offset, and quotes the per-exercise likelihood gain next to the p-value so a null
is distinguishable from an underpowered test.

**The headline attacks itself.** `tracks/forgetting_curves/challenge.py` re-runs
the result under the choices a reviewer would have made instead and records the
outcome whether or not the claim survives. It is what moved the peak from a
point to a range and put the composition share in the README. Track 2c then
attacks the re-run's own blind spot, the day index, and is what turned "most of
the rise" into "roughly half, imprecisely".

**Track 9** attacks the rest. It encodes four error families that have shipped in
real repos: aggregation conflation, pseudo-replication, unstable sign, and
assumption dependence.

## Why you can trust the numbers

- 257 tests on Python 3.10 through 3.12 in CI, including 17 pinned against real data in the fixture file and more in track 2c
- No track falls back to generated data when a real dataset is missing; it exits
- `scripts/run_all.py` **refuses to assemble a synthetic fragment** into
  `FINDINGS.md`
- Estimators are checked against planted ground truth, not just themselves;
  `revlogid.power` measures what each design could have detected and
  suppresses any power figure from a test that misses its nominal false positive
  rate
- Every optimisation is pinned to the slow implementation it replaced
- Every findings fragment carries a provenance block: git commit, dirty flag,
  package versions, and a digest of the exact data slice
- `scripts/check_claims.py` fails CI if a number in this README drifts from the
  code, and `scripts/check_prose.py` fails it if an overclaiming phrase appears
  outside a scoped blockquote, a required caveat is deleted, or a figure quoted
  in prose stops matching what the pipeline recomputes. Both are verified
  against injected drift rather than assumed to work
- The literature was searched **after** the results existed, and
  `docs/LITERATURE.md` records what that search changed: the central claim was
  rescoped from a discovery to a demonstration
- `splits` exposes no row-level KFold; review logs are heavily clustered

## Building on this

The most useful thing anyone can do is run the headline against **their own**
Anki export and report whether it holds. The claim is scoped to one learner on
purpose, and one contradicting collection would rescope it again:

```bash
python -m tracks.forgetting_curves.run --anki-export your_export.csv
```

If you build or evaluate a spaced-repetition product, `docs/PRACTITIONERS.md`
says what each finding would change in practice. If you want to place it in the
research literature or take it towards a paper, `docs/ACADEMIC.md` maps each
finding to its closest prior work and to candidate venues.

`ROADMAP.md` opens with six scoped first contributions, none of which need the
blocked datasets. `CONTRIBUTING.md` has the standards a change is held to; the
short version is that every number in prose must recompute from the data, every
optimisation must be pinned against the implementation it replaced, and a null
result is a finding.

## Data

`data/anki_export_josh.csv` is a real 12,580-review Anki log, MIT licensed, from
the [py-fsrs](https://github.com/open-spaced-repetition/py-fsrs) test fixtures.
It ships with the repo and needs no download.

Two larger datasets unlock the multi-learner tracks and must be fetched by hand.
**That is the one real blocker**, stated in full in `ROADMAP.md` and
`docs/DATA.md`.

## Install and run

```bash
pip install -e ".[dev]"
pytest -m "not slow"
python scripts/run_all.py --synthetic --quick
```

## Citing this

`CITATION.cff` is machine-readable, so GitHub's "Cite this repository" button
will render it once the repo is public. Release `v1.1.0` is the tagged, citable
commit that produced the numbers above.

## Maintainer

Andrew Morrissey ([ASM-21](https://github.com/ASM-21), ORCID
[0009-0004-8758-2687](https://orcid.org/0009-0004-8758-2687)). An independent
personal research project; it uses only public data and a bundled openly
licensed review log.

## Licence

Apache 2.0. The bundled export is MIT. The two manual datasets carry their own
terms; see `docs/DATA.md` and `NOTICE`.
