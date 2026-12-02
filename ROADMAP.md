# Roadmap

## The one real blocker

**Multi-learner data requires a manual download, and no route around it was
found.** `huggingface.co`, `dataverse.harvard.edu` and `sharedtask.duolingo.com`
are all hard-blocked from an automated environment (`host_not_allowed` from the
egress proxy, not a transient failure). The GitHub mirrors that exist carry code
and notebooks, not raw logs. `open-spaced-repetition/srs-benchmark` is reachable
and would shortcut most of it, but its data licence requires prior permission
from the Anki project, so it is documented and deliberately unused.

Consequence, stated plainly: **tracks 2, 3 and 8 produce real findings today
from the bundled single-learner export; tracks 4, 5, 6 and 7 do not, and the
capability model refuses to run them rather than producing a degenerate answer.**
Everything is built and tested; what is missing is data, not code.

To unblock: download either dataset by hand per `docs/DATA.md`, run
`python scripts/verify_data.py`, then `python scripts/run_all.py`.

### Details

**The two manual downloads.** Neither anchor dataset is fetchable from a
sandboxed session: `huggingface.co` and `dataverse.harvard.edu` both return 403
through the egress proxy and neither file is mirrored on GitHub. Until they are on disk the
learner-gated tracks cannot run; the bundled single-learner export covers tracks
2, 3 and 8. See `docs/DATA.md`, then `scripts/verify_data.py`.

**The Anki 10k dataset licence.** The builder repo is AGPL-3.0-or-later; the
dataset card is authoritative for the data itself. Resolve and record this in
`docs/DATA.md` before publishing anything derived from it. This does not affect
the bundled export, which is MIT.

## Start here (good first contributions)

Each of these is self-contained, has a clear finish line, and does not require
the blocked datasets. Roughly ordered by effort.

**1. Add a second published Anki export.** (small, high value)
One openly-licensed export is bundled. A second makes `anki_export.concat`
meaningful and lifts the learner count above 1, which is what currently blocks
four of the nine tracks. Anyone who publishes their own revlog under a
permissive licence unblocks real work. Start at
`src/revlogid/adapters/anki_export.py`, which already handles
stacking; the test to copy is `tests/test_real_data.py`.

**2. Check whether the non-monotonicity holds on your own collection.** (small)
`python -m tracks.forgetting_curves.run --anki-export <your.csv>` prints the
interval shape. If recall does *not* rise before falling on your data, that is
the single most useful thing anyone could report, because the claim is
explicitly scoped to one learner. Open an issue either way.

**3. ~~Restore sub-day interval resolution.~~ Done (track 2c).**
`revlogid.clock` computes elapsed time from `wall_clock_utc` with a per-row
fallback to the day index, and `tracks/forgetting_curves/clock.py` re-runs the
adversarial sweeps on it. None of the nine is vacuous any more and the shape
survives all of them. What it changed: the composition share of the rise moved
from 63% at day resolution (59% once study days started at the learner's
rollover hour) to 46% on the clock, with a card-clustered bootstrap interval of
28%-63%, and the day-resolution figure turned out to move between 52% and 76%
with the day boundary alone, so claim 2b now says "roughly half, imprecisely".
The within-card rise also failed the bootstrap at a 24-hour re-drill cut. The
canonical `elapsed_days` in the adapters stays at day resolution on purpose. Its
boundary now sits at the learner's inferred rollover hour, which already agrees
with the clock on every retention test, so the clock-resolved figures sit beside
the day-resolution ones. Switching the default to clock resolution is a release
decision, not a fix.

**4. Add a planted knob for a track that has none.** (medium)
`learning_science_lab.power` can only measure what a track could have detected
if the generator can plant the effect that track looks for. Today that is
tracks 5 and 6. Tracks 2, 3, 4, 7 and 8 have no knob, so their nulls are harder
to read. `CONTRIBUTING.md` has the two traps to avoid.

**5. Add a fifth error family to the audit.** (medium)
`tracks/audit/checks.py` encodes four failure modes that have shipped in real
work: aggregation conflation, pseudo-replication, unstable sign, assumption
dependence. If you know a fifth, it belongs there as a reusable check rather
than as a one-off.

**6. Resolve the anki-revlogs-10k licence.** (small, blocking)
The builder repo is AGPL-3.0-or-later; the dataset card is authoritative for the
data. Someone needs to read it and record the answer in `docs/DATA.md`. Until
then nothing derived from that dataset can be published from here.

## Next (maintainer)

- **Pin down the composition share.** Track 2c showed it is not well
  determined on one learner (45%-76% across reasonable choices). A second raw
  export with a wall clock is the cheapest way to narrow it, and a within-card
  model with a time-varying card strength is the next analytic step, because
  demeaning removes fixed card properties only.
- **Decide whether the next release switches the canonical `elapsed_days` to
  clock resolution** for sources that have a clock. Track 2c is the evidence;
  every pinned figure in the README would move.

- **Find a second published single-learner export.** Two would make
  `anki_export.concat` meaningful and would let the learner-gated tracks run at
  a small but honest sample size. One was found openly licensed; more likely
  exist.
- **Run everything against real data** and populate `FINDINGS.md` via
  `scripts/run_all.py`.
- **Re-run track 9 against the real headlines.** Its verdicts today describe
  generated data and are worth nothing until the real numbers exist.

## Known gaps worth naming

- Track 6's transfer half is implemented but may still decline on the real data,
  for either of two reasons the code distinguishes: too few multi-course
  learners, or a population where donor vocabularies are near-copies of each
  other so the permutation null has nothing to remove. The second is a
  non-identifiability report, not a null result, and must not be read as one.
- The synthetic generator cannot power the transfer null: vocabularies are small
  and saturate, so every multi-course learner ends up having seen every stem.
  The estimator is pinned to respond to a planted transfer effect, but the
  significance test can only be exercised properly against real data.
- Track 6's similarity is orthographic and morphological. The release has
  surface forms and tags, not meanings, so semantic interference is out of
  reach without an external resource.

- Track 3 is a simulation. Nothing in it substitutes for a live A/B test, and
  its conclusion currently depends on the assumed curve family.
- Track 5 is observational and makes no causal claim. Settling desirable
  difficulty needs a randomised difficulty manipulation.
- Track 7's dropout is inferred from silence, not observed. Device switches,
  collection exports and the dataset's own sampling all look identical to
  leaving.
- Track 8's clock half is conditional on an assumed UTC offset, because a
  learner's local hour is not in the data.

## Power

Only tracks with a planted knob in the generator can have a power curve, which
today is track 5 and track 6. Tracks 2, 3, 4, 7 and 8 have no planted effect, so
their nulls are harder to interpret and their caveats say less than they could.
Adding a knob per track is the cheapest way to make every null in the repo
informative.

## Later

- A cross-track thread, once the real findings exist. Every prior repo ended up
  with one; do not invent it before the tracks are in.
- Performance is no longer the blocker it was. Analytic gradients, block
  cumulative sums in `revlogid.grouping`, and padded sequence
  recursions brought every measured unit inside two minutes at a million rows;
  `scripts/benchmark.py` reports where the remaining ceilings are. At the full
  12.85M-row Duolingo release the 2PL fit and the attrition subject table cross
  the budget, so those need a learner subsample and a line in their caveats.
- The remaining known inefficiency is the interference permutation null, which
  refits the absorbed logit once per permutation. Thirty permutations is enough
  for a p-value near 0.05 and not enough for a precise one; if a tighter p-value
  is wanted, that loop is the thing to parallelise.
