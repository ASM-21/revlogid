# Findings

Each provenance block below records the commit whose tree produced the numbers, which is the parent of the commit that stores this file. A commit cannot contain its own hash, so that is the closest honest reference and it is a real, reachable commit.

Read as an argument, not a list. Each claim states what it rests on, how to reproduce it, and what would falsify it, and carries a provenance block recording the code, the environment, and a digest of the exact data slice. Claims are ordered so each one depends only on those above it.

## The argument

**1. Nearly half the rows in a raw Anki log are not retention tests.** Anki re-reviews a lapsed card within minutes as a learning step. On the bundled export these are 44% of all post-first-exposure rows. They carry no interval, so every forgetting curve predicts near 1.0 for them while they actually recall at 0.72. Everything below excludes them; leaving them in puts every fitted family near 1.8 nats, far behind a lookup table at 0.5.

**2. Given that exclusion, observed recall is non-monotone in the interval.** It rises, then falls sharply. This is measured before any model is fitted. The shape survives every alternative binning and pooling choice tested in `tracks/forgetting_curves/challenge.py`; the peak *location* does not, and ranges over 3-21 days depending on the choice, so it is reported as a range rather than a point.

**2b. A substantial but imprecisely measured share of the rise is between-card composition, not memory.** Removing each card's own mean and asking whether that card recalls better after a longer gap shrinks the rise by 59% at day resolution and by 46% when intervals are measured on the wall clock (track 2c). A card-clustered bootstrap puts the clock-resolved share at 28%-63%, and at day resolution it ranges over 52%-76% depending only on where the day boundary is drawn, so "roughly half, imprecisely" is the defensible statement. The fall does not shrink: the within-card association between log interval and recall is 2.29x (2.22x on the clock) *more* negative than the pooled one. Comparing across cards inflates the rise and understates forgetting at the same time.

**2c. The shape does not depend on the day index.** Measuring intervals on the wall clock makes the three previously vacuous re-drill sweeps informative, and the non-monotone shape survives all nine re-runs and every card resample. Against a UTC-midnight day index the clock reclassifies 400 rows (30 re-drills that straddled UTC midnight had been scored as one-day retention tests; 370 next-day reviews had been discarded as re-drills); against the rollover-hour index used now it reclassifies none, so what separates the two is resolution within a day. The within-card rise survives the bootstrap at the default 12-hour re-drill cut but not at a 24-hour cut.

**3. Therefore every monotone forgetting-curve family is misspecified for this data together**, and all four lose to a constant at the training base rate. The ranking among them is a ranking of degrees of wrongness rather than a result about memory.

**4. The likely cause is that the interval is chosen by the scheduler as a function of the card's history**, so long intervals are assigned to cards already well learned. Two pieces of evidence are consistent with this and neither establishes it: conditioning on lapse count shrinks the rise without removing it, and removing each card's own mean shrinks it by roughly half (46%-59% depending on interval resolution) while making the forgetting signal more than twice as strong.

### Scope conditions

These hold for the whole argument and are not repeated per claim:

- **One learner, 190 days, 1,205 cards.** Nothing here is a population estimate. The non-monotonicity may not generalise.
- **Observational.** No interval was randomly assigned, so nothing here identifies a causal effect of delay on recall.
- **One application's scheduler.** The mechanism is a property of scheduler-driven logs generally, but the shape measured is Anki's.
- **Not a novel mechanism.** Selection effects in spaced-repetition logs are a recognised concern; see `docs/LITERATURE.md` for the search and what it changed about these claims.

### What would falsify the argument

- A source with randomised interval assignment showing monotone decay.
- The rise disappearing under a richer control for card history than lapse count.
- Any monotone family beating a training-rate constant on this data.
- The clock-resolved within-card rise being zero in more than 2.5% of card resamples at the default re-drill cut (it already is at a 24-hour cut).
- Prior work stating the non-monotonicity result directly, which would rescope the contribution again.

## Claims in detail

## Tracks that did not run

Each was refused by the capability model rather than producing a degenerate answer. The reason shown is the one the code raises.

- **track 4 (item-difficulty)**: dataset 'anki-export' does not support: item_text. Provenance: raw Anki export anki_export_josh.csv
- **track 5 (desirable-difficulty)**: dataset 'anki-export' has 1 learner(s), and this claim needs at least 20 independent learners. Anything resampled or grouped over learners here would be a resample of the same person.
- **track 7 (attrition)**: dataset 'anki-export' has 1 learner(s), and this claim needs at least 30 independent learners. Anything resampled or grouped over learners here would be a resample of the same person.
- **track 6 (interference)**: dataset 'anki-export' does not support: item_grouping, item_text. Provenance: raw Anki export anki_export_josh.csv
- **track 9 (audit)**: needs both manual downloads (docs/DATA.md)

## Track 2: forgetting curve model comparison

Dataset: `anki-export [observed] 12,580 reviews / 1 learners / 1,205 items / 192d window / licence MIT (py-fsrs test fixture)`

**Read this before the rankings.** Observed recall is *not* monotonically decreasing in elapsed interval on this data. It rises from 0.774 at the shortest band to 0.861 at 7-14 days, then falls to 0.436 at the longest. Every family below imposes monotone decay, so all four are misspecified for this shape together and the ranking is a ranking of degrees of wrongness, not a discovery about memory.

The reason is that the interval is assigned by the scheduler as a function of the card's history, so a positive marginal interval-recall association confounds the causal effect of delay with the scheduler's choice of which cards earn long intervals. Conditioning on how often a card has been failed reduces the rise but does not remove it.

|   interval_lo |   interval_hi |   n_rows |   observed_recall |
|--------------:|--------------:|---------:|------------------:|
|         1.000 |         3.000 | 3180.000 |             0.774 |
|         3.000 |         7.000 | 1610.000 |             0.843 |
|         7.000 |        14.000 |  713.000 |             0.861 |
|        14.000 |        30.000 |  626.000 |             0.693 |
|        30.000 |       inf     |  243.000 |             0.436 |

**Headline.** Best held-out log loss is **leitner** (pooled pooling) at 0.4842 (sd 0.0215 across 5 folds), ECE 0.0503, skill vs base rate -0.010.

**Decomposition.** The model set is arranged so the comparison splits in two rather than producing one confounded ranking:

- decay shape (exponential minus power law, strength model fixed): +0.0176 nats
- strength model (power law minus two-component, decay shape fixed): +0.0003 nats
- heuristic gap (Leitner minus best fitted model): -0.0072 nats

**Method.** Trials-weighted maximum likelihood; blocked group-and-temporal split holding out by `item_id`, so every test row is both a held-out group and a later date. Two exclusions: first exposures (1,205 rows), which carry no interval, and same-session re-drills (5,003 rows, 44.0% of all intervals), which are Anki learning steps rather than retention tests. 6,372 rows remain.

`skill` is measured against a constant at the **training** base rate. The oracle column uses the test set's own rate, which no deployed model knows, and is reported only as an upper bound on what a no-features model could reach.

**What would falsify it.** A reversal of either contrast under a different split seed, a different learner subsample, or a different interval band. The bands table reports where each family actually wins; a headline that holds only in the short-interval bands, where the families are near-indistinguishable, is not a result.

**Tail power.** The longest interval band holds 35 rows (35 exercises), observed recall 0.886. Any claim about long-interval behaviour is limited by this count.

**What would change this.** A source where the interval is not assigned by a scheduler that reads the card's history: a randomised interval assignment, or a population large enough to compare learners who received different intervals for comparable cards. Neither is available in a single scheduler-driven export.

**Reproduce.** `python -m tracks.forgetting_curves.run --anki-export data/anki_export_josh.csv --group item_id --splits 5 --seed 0`
<details>
<summary>Provenance</summary>

- generated: 2026-12-01T08:16:29+00:00
- code: 2798863c58e3
- python 3.13.18 on Linux-6.18.44-fc-v1045-x86_64-with-glibc2.39
- packages: matplotlib 3.11.2, numpy 2.5.5, pandas 3.1.2, pyarrow 26.0.1, scipy 1.18.1
- command: `python -m tracks.forgetting_curves.run --anki-export data/anki_export_josh.csv --group item_id --splits 5 --seed 0`
- data: anki-export (12,580 rows / 1 learners / 1,205 items / 192d), digest `8089e7b436628e3c1b9deaed128fa8f6`, licence MIT (py-fsrs test fixture)

</details>


---

## Track 2c: the headline on clock-resolved intervals

Dataset: `anki-export [observed] 12,580 reviews / 1 learners / 1,205 items / 192d window / licence MIT (py-fsrs test fixture)`

Every adapter derives `elapsed_days` from an integer day index, so an interval under a day is 0 and one that straddles the day boundary is 1. That made three of the nine adversarial re-runs in `tracks/forgetting_curves/challenge.py` vacuous. This re-run measures intervals on the wall clock instead and leaves the day-resolution headline in place beside it, because the canonical `elapsed_days` that every other track uses stays at day resolution.

**Headline.** With clock-resolved intervals no sweep is vacuous and the non-monotone shape survives every one of them; the composition share moves from 59% to 46%, outside the 52%-76% that day resolution produces under any day boundary, so the day-resolution figure should not be quoted alone; even on the clock the share ranges over 45%-63% across re-drill cuts and its card-bootstrap interval at the default cut is 28%-63%, so it is a substantial share of the rise but not a well-determined one; the within-card rise is above zero across the card-clustered bootstrap (95% interval 0.048 to 0.114); at a re-drill cut of 24 hours the within-card rise is zero in more than 2.5% of card resamples, so the within-card rise is not robust to the cut.

**Rows the day index misfiled.** Against a UTC-midnight day index, which the export adapter used before it inferred the learner's rollover hour: at the 12-hour re-drill cut, 30 re-drills (median gap 10 minutes, recall 0.600) straddled the day boundary and were counted as one-day retention tests, and 370 genuine next-day reviews (median gap 16.3 hours, recall 0.784) fell inside one study day and were discarded as re-drills. Retention rows go from 6,032 to 6,372. Against the day index the export is now loaded with, whose study days start at 10:00 UTC, the clock reclassifies no rows at the 12-hour re-drill cut: both count 6,372 retention rows, the same rows, so they disagree only on how long each interval is, not on which reviews are retention tests.

| resolution | retention_rows | pooled_rise | within_rise | composition_share | masking_ratio | peak_lo | peak_hi | vacuous_sweeps |
|---|---|---|---|---|---|---|---|---|
| day index (study days from 10:00 UTC) | 6,372 | 0.0876 | 0.0359 | 0.5902 | 2.2857 | 3.0000 | 21.0000 | 3 |
| day index (UTC midnight) | 6,032 | 0.0878 | 0.0327 | 0.6276 | 1.9701 | 3.0000 | 21.0000 | 3 |
| wall clock | 6,372 | 0.1430 | 0.0778 | 0.4559 | 2.2228 | 3.0000 | 16.0000 | 0 |

**Read the rise with care.** On the clock a 12-24 hour band exists where at day resolution it could not, and it recalls below the 1-3 day band. The rise is measured from the shortest populated band, so part of the larger clock-resolved rise is that new band, not a change in the longer ones.

**How much of the day-resolution result is the day-boundary convention.** The same day-resolution pipeline with the boundary moved through a full day:

| utc_offset_hours | retention_rows | pooled_rise | within_rise | composition_share | masking_ratio |
|---|---|---|---|---|---|
| -12 | 6,372 | 0.0876 | 0.0359 | 0.5902 | 2.2857 |
| -10 | 6,372 | 0.0876 | 0.0359 | 0.5902 | 2.2857 |
| -8 | 6,372 | 0.0876 | 0.0359 | 0.5902 | 2.2857 |
| -6 | 6,372 | 0.0876 | 0.0359 | 0.5902 | 2.2857 |
| -4 | 6,276 | 0.0835 | 0.0360 | 0.5689 | 2.1700 |
| -2 | 6,150 | 0.0816 | 0.0389 | 0.5233 | 1.9426 |
| 0 | 6,032 | 0.0878 | 0.0327 | 0.6276 | 1.9701 |
| 2 | 6,008 | 0.0871 | 0.0304 | 0.6510 | 2.0396 |
| 4 | 5,935 | 0.0752 | 0.0198 | 0.7367 | 1.9567 |
| 6 | 6,031 | 0.0732 | 0.0173 | 0.7637 | 1.9637 |
| 8 | 6,371 | 0.0899 | 0.0381 | 0.5762 | 2.3140 |
| 10 | 6,372 | 0.0876 | 0.0359 | 0.5902 | 2.2857 |
| 12 | 6,372 | 0.0876 | 0.0359 | 0.5902 | 2.2857 |

The composition share ranges over 52%-76% and the masking ratio over 1.94-2.31 with nothing changed but where midnight is drawn. The export adapter's own boundary (10:00 UTC) is the -10 row. A clock-resolved figure has no boundary to move.

**Is the composition share well determined even on the clock?** Not very. Card-clustered bootstrap (1,000 resamples of 1,174 cards, seed 0) at each re-drill cut:

| threshold_hours | pooled_rise | within_rise | within_rise_ci_lo | within_rise_positive_share | composition_share | share_ci_lo | share_ci_hi |
|---|---|---|---|---|---|---|---|
| 6.0000 | 0.1430 | 0.0781 | 0.0489 | 1.0000 | 0.4541 | 0.2760 | 0.6233 |
| 12.0000 | 0.1430 | 0.0778 | 0.0484 | 1.0000 | 0.4561 | 0.2783 | 0.6264 |
| 24.0000 | 0.0578 | 0.0216 | 0.0000 | 0.9490 | 0.6268 | 0.1663 | 1.0000 |

At the default cut the share is 46% with a 95% interval of 28%-63%; across cuts it ranges over 45%-63%. At day resolution the interval is 36%-81%. The pooled shape is non-monotone in 100.0% of clock resamples and the within-card rise is positive in 100.0%. The rise is non-negative by construction (the peak is re-located in every resample), so the positive share is the test, not the interval's lower end.

**Scope.** One learner. The bootstrap resamples cards within that learner and says nothing about other learners. Observational: no interval was randomly assigned.

**What would falsify it.** The clock-resolved shape turning monotone under any re-drill cut, binning or pooling choice; the within-card rise being zero in more than 2.5% of card resamples at the default cut; or a second export on which the composition share falls outside the range reported here.
<details>
<summary>Provenance</summary>

- generated: 2026-12-02T03:29:59+00:00
- code: b3c1fd82b51e
- python 3.13.18 on Linux-6.18.44-fc-v1098-x86_64-with-glibc2.39
- packages: matplotlib not installed, numpy 2.5.3, pandas 3.0.5, pyarrow not installed, scipy not installed
- command: `python -m tracks.forgetting_curves.clock_run --anki-export data/anki_export_josh.csv --boot 1000 --seed 0`
- data: anki-export (12,580 rows / 1 learners / 1,205 items / 192d), digest `8089e7b436628e3c1b9deaed128fa8f6`, licence MIT (py-fsrs test fixture)

</details>


---

## Track 8: timing and spacing effects

The track is split by what each source can answer. Session position and length run on both. Time of day and weekday need a wall clock, which the published `anki-revlogs-10k` dataset does not have: its builder derives `day_offset` from `review_time` and then drops `review_time`. A *raw* Anki export keeps it, so the same application supports the question the published dataset cannot.

**Single-learner caveat.** Where a source has one learner, every effect below is within-person and scoped to that person. It is not a population estimate, and a session-length effect in particular can run the other way round: a hard day produces a long session as easily as a long session produces a hard day.

A null result is the expected outcome here and is reported as one. The distinction that matters is between a null and an underpowered test, which is why the per-exercise likelihood gain is quoted alongside the p-value rather than the p-value alone.

### session features on `anki-export`

Likelihood ratio 66.747 on 2 df, p = 3.207e-15. Per-exercise log-likelihood gain 0.003537. Significant at the 1% level.

| feature            |   coefficient |   odds_ratio |
|:-------------------|--------------:|-------------:|
| session_position   |        0.0013 |       1.0013 |
| log_session_length |       -0.5633 |       0.5693 |

### clock features on `anki-export`

Likelihood ratio 43.203 on 3 df, p = 2.229e-09. Per-exercise log-likelihood gain 0.002289. Significant at the 1% level.

| feature    |   coefficient |   odds_ratio |
|:-----------|--------------:|-------------:|
| hour_sin   |        0.4308 |       1.5384 |
| hour_cos   |        0.0496 |       1.0509 |
| is_weekend |        0.1697 |       1.1849 |

**Timezone.** local hour is not in the data; results are conditional on the stated UTC offset of -4h applying to this population.

**What would falsify this.** A significant timing effect that disappears once elapsed interval and review history are controlled, which would mean the timing feature was proxying for scheduling. For the clock half, a result that changes materially under a different assumed UTC offset is a result about the assumption.
<details>
<summary>Provenance</summary>

- generated: 2026-12-01T08:16:31+00:00
- code: 2798863c58e3
- python 3.13.18 on Linux-6.18.44-fc-v1045-x86_64-with-glibc2.39
- packages: matplotlib 3.11.2, numpy 2.5.5, pandas 3.1.2, pyarrow 26.0.1, scipy 1.18.1
- command: `python -m tracks.timing.run  --anki-export data/anki_export_josh.csv --utc-offset -4.0`
- data: anki-export (12,580 rows / 1 learners / 1,205 items / 192d), digest `8089e7b436628e3c1b9deaed128fa8f6`, licence MIT (py-fsrs test fixture)

</details>


---

## Track 3: budget-constrained scheduling

**This is a simulation against a fitted memory model, not a live A/B result.** Every number below is conditional on the assumed memory dynamics being roughly right, which is why the sensitivity table is part of the finding rather than an appendix.

Environment: stated defaults (power law, decay 0.5, growth 1.6, lapse retention 0.35), 200 items. No real data was used; pass --anki-root to fit the dynamics instead.

**Headline.** At a budget of 20 reviews per day, the greedy marginal-gain policy does not beat the FSRS-style target-retention policy: 0.5646 vs 0.5674 mean retention, a difference of -0.0028 (-0.49%), paired sd 0.0083 across 5 seeds. Same sign in every seed: False. Inside one paired sd, so not decisive.

**Sanity check against known results.** SM-2 and review-everything-due are expected to lose; they are here to show the harness reproduces published behaviour, and are not findings. Greedy beats SM-2: False. Greedy beats review-all-due: True.

**Does the conclusion survive a different memory model?** **No.** The sign flips between assumed curve families, so this result is a statement about the memory model, not about scheduling. That instability is the finding.

| environment    |   budget |   greedy_retention |   fsrs_retention |   abs_gain |   pct_gain |   sd_of_paired_difference | same_sign_every_seed   |   n_seeds |
|:---------------|---------:|-------------------:|-----------------:|-----------:|-----------:|--------------------------:|:-----------------------|----------:|
| power-law-d0.5 |       20 |             0.5532 |           0.5572 |    -0.0040 |    -0.7248 |                    0.0010 | True                   |         3 |
| power-law-d0.2 |       20 |             0.8220 |           0.8209 |     0.0011 |     0.1336 |                    0.0014 | False                  |         3 |
| exponential    |       20 |             0.1465 |           0.1532 |    -0.0066 |    -4.3172 |                    0.0076 | False                  |         3 |
| low-growth     |       20 |             0.4919 |           0.4918 |     0.0001 |     0.0105 |                    0.0029 | False                  |         3 |

**The greedy policy has a knob.** Its planning horizon changes the comparison, so quoting one number without this sweep hides that the result is tunable. The FSRS baseline's target retention is swept for the same reason: tune both or neither.

|   greedy_horizon |   budget |   greedy_retention |   fsrs_retention |   abs_gain |   pct_gain | same_sign_every_seed   |
|-----------------:|---------:|-------------------:|-----------------:|-----------:|-----------:|:-----------------------|
|           7.0000 |       20 |             0.5695 |           0.5669 |     0.0026 |     0.4589 | True                   |
|          14.0000 |       20 |             0.5684 |           0.5669 |     0.0015 |     0.2666 | False                  |
|          30.0000 |       20 |             0.5674 |           0.5669 |     0.0006 |     0.0987 | False                  |
|          60.0000 |       20 |             0.5549 |           0.5669 |    -0.0119 |    -2.1063 | True                   |
|         120.0000 |       20 |             0.5138 |           0.5669 |    -0.0531 |    -9.3620 | True                   |

**Optimality gap.** On a one-review-per-item relaxation solved exactly with a MILP, the greedy heuristic gives up 0.005% of the optimum (0.2359 vs 0.2359). The relaxation is a lower bound on the true multi-review optimum, which is not exactly solvable at this size; the gap is reported on the relaxation only.

**What would falsify this.** A sign flip under a different fitted memory model, a different budget, or a longer run. A greedy horizon tuned on the same runs it is evaluated on would also invalidate the comparison, which is why the sweep is reported rather than the best row of it.

**Full policy table**

|   budget | policy                |   mean_retention |     sd |   final_retention |   utilisation |   n_seeds |
|---------:|:----------------------|-----------------:|-------:|------------------:|--------------:|----------:|
|        5 | fsrs_target_retention |           0.3648 | 0.0072 |            0.2679 |        0.9889 |         5 |
|        5 | greedy_marginal       |           0.3643 | 0.0033 |            0.2681 |        0.9889 |         5 |
|        5 | sm2                   |           0.3635 | 0.0025 |            0.2640 |        1.0000 |         5 |
|        5 | review_all_due        |           0.3540 | 0.0035 |            0.2570 |        0.9889 |         5 |
|       10 | sm2                   |           0.4480 | 0.0055 |            0.3533 |        1.0000 |         5 |
|       10 | greedy_marginal       |           0.4437 | 0.0104 |            0.3588 |        0.9889 |         5 |
|       10 | fsrs_target_retention |           0.4431 | 0.0081 |            0.3492 |        0.9889 |         5 |
|       10 | review_all_due        |           0.4294 | 0.0057 |            0.3343 |        0.9889 |         5 |
|       20 | sm2                   |           0.5686 | 0.0085 |            0.4854 |        1.0000 |         5 |
|       20 | fsrs_target_retention |           0.5674 | 0.0107 |            0.4871 |        0.9889 |         5 |
|       20 | greedy_marginal       |           0.5646 | 0.0114 |            0.4867 |        0.9889 |         5 |
|       20 | review_all_due        |           0.5510 | 0.0051 |            0.4529 |        0.9889 |         5 |
|       40 | fsrs_target_retention |           0.7519 | 0.0103 |            0.6904 |        0.9889 |         5 |
|       40 | sm2                   |           0.7476 | 0.0098 |            0.6801 |        1.0000 |         5 |
|       40 | review_all_due        |           0.7399 | 0.0082 |            0.6665 |        0.9889 |         5 |
|       40 | greedy_marginal       |           0.7391 | 0.0070 |            0.6782 |        0.9889 |         5 |

**Reproduce.** `python -m tracks.budget_scheduler.run --days 90 --budget 20 --seeds 5`
<details>
<summary>Provenance</summary>

- generated: 2026-12-01T08:16:34+00:00
- code: 2798863c58e3
- python 3.13.18 on Linux-6.18.44-fc-v1045-x86_64-with-glibc2.39
- packages: matplotlib 3.11.2, numpy 2.5.5, pandas 3.1.2, pyarrow 26.0.1, scipy 1.18.1
- command: `python -m tracks.budget_scheduler.run --days 90 --budget 20 --seeds 5`

</details>

