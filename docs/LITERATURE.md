# Literature

Searched **after** the results existed, deliberately. The point was to find out
whether the finding was already known, not to find a frame for it in advance.

What follows is the record, including the part that cost the project its
headline framing.

## What changed as a result

**The central claim was rescoped from a discovery to a demonstration.**

Before the search, `README.md` and `FINDINGS.md` presented the endogeneity of
review intervals in scheduler-driven logs as though the mechanism itself were
the contribution. It is not. Selection effects in spaced-repetition logs are a
recognised concern in the literature, and at least one prominent paper treats
ruling them out as a necessary step rather than a novel observation.

The claim now reads: the *mechanism* is known; the *measured shape and
magnitude on a specific real log*, and the consequence that every monotone
forgetting-curve family loses to a constant predictor on it, is what this
repository contributes. That is a smaller claim and it is the correct one.

The change is in this commit, and the superseded wording is in the history
rather than deleted, so the rescoping is inspectable.

## A second rescoping, from the adversarial re-run rather than the literature

After the literature search, `tracks/forgetting_curves/challenge.py` re-ran the
result under the analyst choices it rested on. The non-monotone shape survived
every informative alternative. The **peak location did not**: it ranges over
3-21 days depending on the binning and on whether cards are pooled, and an
earlier version of this repository reported 7-14 days as though it were a
property of the data. The peak is now reported as a range.

The same re-run found that 59% of the rise is between-card composition, and
that the within-card association is 2.29x more negative than the pooled one, so
comparing across cards understates forgetting. Both are now in the headline.

This is recorded here, alongside the literature rescoping, because the two are
the same kind of event: a claim that was stated too strongly and was corrected
in place rather than defended.

## A third correction, from where a study day starts

Every interval here is counted in study days. Until this correction a study
day was a UTC calendar day, but Anki starts its day at a local hour (4am by
default), and the bundled learner studies from about 15:00 to 05:00 UTC with no
reviews at all from 06:00 to 14:59. UTC midnight therefore fell inside their
sessions. It counted 370 next-day reviews, 12 to 22 hours apart, as same-day
re-drills, and 30 same-session reviews, 27 of them under an hour apart, as
one-day intervals. The raw-export adapter now places the boundary in the middle
of the learner's longest run of quiet hours (10:00 UTC on this export; any hour
from 06:00 to 14:00 gives identical days), and `rollover_hour_utc=0` keeps the
old behaviour.

The non-monotone shape and the 3-21 day peak range did not move. Re-drills fell
from 47% to 44% of intervals, the composition share of the rise from 63% to
59%, and the within-card association went from 1.97x to 2.29x more negative
than the pooled one.

The same audit found that the model comparison restarted every held-out card's
state at the split boundary, so each stateful family predicted a test card as
though it had never been reviewed, while the constant it was compared with
needs no history. Each test card's earlier reviews are now replayed as context,
with nothing fitted on them. The best skill against a training-rate constant
moved from -0.29 (two-component) to -0.01 (the Leitner lookup table, with the
best fitted curve at -0.02). Every family still loses to the constant, but by a
margin that is now within the spread across folds, so this is a weaker result
than the earlier number suggested.

## A fourth rescoping, from the clock-resolved re-run

Track 2c (`tracks/forgetting_curves/clock.py`) removed the day-resolution
limitation that had made three of the challenge sweeps vacuous. The
non-monotone shape survived every sweep. The composition share did not hold
still: 59% at day resolution (63% under the old UTC-midnight boundary) became
46% on the wall clock, with a card-clustered bootstrap interval of 28%-63%, and
the day-resolution figure itself moved between 52% and 76% depending only on
where the day boundary was drawn. "Most of the rise is composition" was
therefore rescoped to "roughly half, imprecisely", in the README, `FINDINGS.md`
and `scripts/run_all.py` at once.

The clock re-run and the rollover-hour correction above found the same 400
misfiled rows (30 re-drills scored as one-day tests, 370 next-day reviews
dropped as re-drills). Against the rollover-hour day index the clock
reclassifies none, so the two now agree on which reviews are retention tests;
what still separates them is resolution inside a day, and that alone moves the
composition share from 59% to 46%.

`docs/ACADEMIC.md` maps each finding to its closest prior work and to candidate
venues; it is the forward-looking companion to this record.

## What was searched

Queries, run 2026-08-30:

1. `spaced repetition review logs interval endogeneity scheduler confound
   forgetting curve estimation bias`
2. `FSRS benchmark "selection bias" OR "confounded" review logs scheduler
   chooses interval recall probability observational`

## What was found

**Tabibian et al. (2019), "Enhancing human learning via spaced repetition
optimization", PNAS.** The directly relevant hit. Evaluating their MEMORIZE
scheduler against uniform and threshold baselines on Duolingo data, they state
plainly that they can rule out the possibility that the advantage is a
consequence of selection bias due to item difficulty, and devote an appendix
section to it. Two things follow. First, selection bias in this data is a known
hazard that competent groups actively check for, so no claim of novelty about
the mechanism survives. Second, their check is on *item difficulty* as a
confounder of a *scheduling policy comparison*, which is adjacent to but not the
same as the interval-recall association being non-monotone in the marginal.
They also note their Duolingo data spans only two weeks, which bounds the
interval range they can study, and the non-monotonicity measured here peaks at
7-14 days and reverses after. A two-week window cannot see the reversal.

**Reddy et al. (2016), "Unbounded Human Learning: Optimal Scheduling for Spaced
Repetition".** Validates an exponential forgetting curve on Mnemosyne log data
and compares it against IRT baselines. Relevant as prior art for the general
practice of fitting forgetting curves to observational flashcard logs, which is
the practice this repository's result bears on. Their filtering step discards
users and items with fewer than five interactions; this repository's equivalent
choices (dropping first exposures and same-session re-drills) are analogous and
are stated in `tracks/forgetting_curves/models.py` at the function that makes
them.

**No hit found** stating that the marginal interval-recall association in a
scheduler-driven log is non-monotone, or that this misspecifies the whole
monotone forgetting-curve family. Absence of a hit across two queries is weak
evidence and is not claimed as more.

## What the search did not settle

- Whether the non-monotone shape generalises beyond the single learner measured
  here. It cannot be settled from one log, and the repository says so.
- Whether the FSRS benchmark specifically accounts for this. Its evaluation
  results are on a reachable host but the underlying dataset requires prior
  permission from the Anki project, so the question is documented in
  `docs/DATA.md` and left open rather than guessed at.

## Standing invitation

If a reader knows of prior work stating the non-monotonicity result directly,
that is the most useful possible contribution to this repository and the claim
should be rescoped again. Open an issue.
