# Contributing

The bar here is unusual, so it is worth stating plainly before you spend time.

## Standards every change is held to

1. **No invented data.** If a real dataset cannot be sourced, scope the question
   down and report the gap. Synthetic data exists only so code paths and tests
   can be written; every synthetic ReviewSet is flagged `synthetic=True` and
   named `synthetic-*`, and `scripts/run_all.py` refuses to assemble a synthetic
   fragment into `FINDINGS.md`.

2. **Every headline number has a test that pins it.** A test should fail when
   the number drifts, so documentation and code cannot diverge quietly.
   `scripts/check_claims.py` extends the same rule to numbers written into the
   README by hand, and runs in CI.

3. **A claim to have measured something carries the measurement.** This is
   enforced at construction through `Capabilities`, not documented in prose. A
   track that needs item text cannot run on an anonymised source; a track that
   needs 180 days cannot run on a two-week window.

4. **Splits respect grouping.** `revlogid.splits` deliberately has
   no row-level KFold. If you need one, write it yourself and defend it in the
   docstring, because review logs are heavily clustered within learners and a
   naive split leaks a learner across the boundary.

5. **Negative and null results are reported as findings.** A track that finds
   nothing has done its job. What is not acceptable is reporting a null when the
   test was underpowered, so quote an effect size next to the p-value.

6. **Corrections propagate.** A retracted number gets removed everywhere it
   appears, not annotated with a caveat in one paragraph.

## Adding a track

- Register it in `revlogid/tracks.py` with the capabilities its
  question structurally requires, and call `tracks.require_for(...)` at the top
  of its entry point.
- Put analysis in `tracks/<slug>/`, tests in `tests/`, and a runner at
  `tracks/<slug>/run.py` that writes a `findings.md` fragment and **exits rather
  than falling back to generated data** when its dataset is missing.
- Add it to the `TRACKS` list in `scripts/run_all.py` in dependency order.
- Update the README table; `check_claims.py` will fail the build if the test
  count or the runner is missing.

## Optimising something

Speedups are welcome and are held to one extra rule: **pin the fast path against
the slow one.** Every optimisation in this repo has a test comparing it to the
implementation it replaced -- analytic gradients against numerical
differentiation, block cumulative sums against the pandas expression, padded
sequence recursions against a plain Python loop. A fast wrong answer is worse
than a slow right one, and it will not announce itself.

Before optimising, run `scripts/benchmark.py` and check the thing you are about
to speed up is actually on the list. The three costs that dominated here were
finite-difference gradients over per-learner parameters, per-group Python
callables in `groupby(...).transform(lambda ...)`, and sequential recursions
that could be padded and vectorised over position. Those are the patterns worth
looking for first.

## Adding a planted effect

A track that can return a null should be able to say what it could have
detected. That needs a knob in the generator that plants the effect the track
looks for, and it is worth getting two things right:

- **Plant it where the estimator looks.** Track 5 residualises latency against
  learner and item means, so an effect riding on raw latency would be
  residualised away. It has to ride on the idiosyncratic part.
- **Do not let the effect leak into scheduling.** The first version of the track
  5 knob boosted stability before the next interval was chosen, so the whole
  gain was spent on a longer interval and never showed up as better recall.
  Schedule from the unboosted value.

Then add it to `scripts/power_report.py`. The zero-effect point is not optional:
it is the only check that the test holds its nominal false positive rate, and an
uncalibrated test has no power, it has a bug.

## Running things

```
pip install -e ".[dev]"
pytest -m "not slow"      # the fast suite
pytest                    # everything, including the end-to-end audit
python scripts/check_claims.py
python scripts/run_all.py --synthetic --quick
```

## Reviewing an analysis

The most useful review comment on this repo is not a style note. It is a route
by which a reported number could be wrong: an aggregation level, a comparison
arm resting on too few independent units, a sign that would move with the seed,
or a conclusion that is really about a modelling assumption. Those four are
implemented as reusable checks in `tracks/audit/checks.py`; if you find a fifth,
add it there.
