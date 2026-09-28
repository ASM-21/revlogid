# Data

## 0. What ships with the repo (no download)

`data/anki_export_josh.csv` -- a real Anki review log, 12,580 reviews over 190
days from one learner, taken from the `open-spaced-repetition/py-fsrs` test
fixtures and MIT licensed. Columns:

    card_id, review_rating, review_time, review_duration

Two things about it are worth knowing, because they cut against what the rest of
this document says about Anki data:

- **It has a wall clock.** The `anki-revlogs-10k` builder derives `day_offset`
  from `review_time` and then drops `review_time`. A raw export keeps it, so
  time-of-day analysis is possible here and impossible there. "Anki logs have no
  wall clock" is a fact about the published dataset, not about Anki.
- **It is one learner.** Nothing cross-learner is estimable from it, and the
  capability model refuses tracks 4, 5, 6 and 7 on that basis rather than
  letting them produce a degenerate answer.

Load it with `revlogid.adapters.anki_export`. Any other Anki export
in the same shape works; treat one as personal data unless its owner published
it.

## Sources checked and rejected

`open-spaced-repetition/srs-benchmark` is reachable on GitHub and carries
per-user evaluation metrics for 89 algorithms over the real 10k-user corpus,
which would be a substantial shortcut. It is **not** used here: its
`dataset/LICENSE` reads "This data is provided for usage in the FSRS project.
Please request permission on https://anki.tenderapp.com before using it in other
contexts", and the repository has no top-level licence. Publishing findings
derived from it without that permission is exactly the thing this repo's own
rules forbid. Ask first if you want it.

## The two manual downloads

Neither anchor dataset is fetchable from a sandboxed coding session. Both were
checked directly: `huggingface.co` and `dataverse.harvard.edu` both return 403
through the egress proxy, and neither file is mirrored on GitHub. The GitHub
repos that come up in search carry code, notebooks and figures, not the raw
logs.

So the fetch is manual, once, before any track runs. Track prompts assume the
files are already on disk and must not be allowed to go hunting for them.

## 1. Anki review logs (primary source for tracks 2, 3, 5, 7)

`open-spaced-repetition/anki-revlogs-10k` on Hugging Face. Roughly 10k Anki
users' review histories, converted from Anki's protobuf revlog format to
parquet by `open-spaced-repetition/anki-revlogs-dataset-builder`.

Download the processed parquet dataset and extract so the layout is:

```
data/anki-revlogs-10k/
  revlogs/user_id=<N>/data.parquet
  cards/user_id=<N>/data.parquet
  decks/user_id=<N>/data.parquet
```

Columns, confirmed against `build_parquet.py` in the builder repo:

| table   | columns                                                                                     |
| ------- | ------------------------------------------------------------------------------------------- |
| revlogs | `card_id, day_offset, rating, state, duration, elapsed_days, elapsed_seconds` (+ `user_id`)  |
| cards   | `card_id, note_id, deck_id` (+ `user_id`)                                                    |
| decks   | `deck_id, parent_id, preset_id` (+ `user_id`)                                                |

Things worth knowing before scoping a track on it:

- `rating` is Anki's 1-4 button. Rating 1 is "again", the only failure grade.
- `duration` is answer time in milliseconds, so response latency is available.
- **There is no wall clock.** The builder computes `day_offset` from
  `review_time` and then drops `review_time` from the output. Time of day and
  day of week are unrecoverable. Within-day session structure survives through
  `elapsed_seconds`.
- **There is no item text.** `card_id` and `note_id` are factorised integers.
  No lexical feature (word frequency, length, orthographic overlap) can be
  computed. `deck_id` survives, so deck-level grouping does.
- Licence: the builder repo is AGPL-3.0-or-later. Treat the dataset card on
  Hugging Face as authoritative for the data itself and record the answer here
  before publishing anything derived from it. This is the same open question
  that held up publication of a previous repo, so settle it early.

## 2. Duolingo learning traces (primary source for tracks 4, 6, 8)

`learning_traces.13m.csv.gz`, released with:

> B. Settles and B. Meeder. 2016. *A Trainable Spaced Repetition Model for
> Language Learning.* ACL, pages 1848-1858.

Code and column documentation: `github.com/duolingo/halflife-regression`
(MIT, (c) 2016 Duolingo, Inc.). The CSV is on Harvard Dataverse,
doi:10.7910/DVN/N8XJME.

Columns: `p_recall, timestamp, delta, user_id, learning_language, ui_language,
lexeme_id, lexeme_string, history_seen, history_correct, session_seen,
session_correct`.

Two properties dominate anything built on it:

- **Session-level, not per-review.** `p_recall` is the proportion correct over
  `session_seen` exercises. A row is a binomial observation, not a Bernoulli
  one. The canonical schema carries `trials` for exactly this reason; ignoring
  it understates uncertainty.
- **Two-week, left-truncated window** (28 Feb to 12 Mar 2013), sampled from
  learners already mid-course, so `history_seen` is non-zero on entry. Nothing
  about first-exposure learning or time-to-dropout is identifiable from it.

What it has that Anki does not: real UNIX timestamps, lexeme surface forms, and
language pairs.

## 3. Optional third source

The 2018 Duolingo SLAM shared task data (`sharedtask.duolingo.com`) covers three
language pairs over 30 days with per-exercise token-level labels. Reachable
mirrors of the *code* exist on GitHub; the data itself was distributed through
the shared task site. Only pull this in if track 6 needs richer per-token
context than lexeme strings give. It does not fix the attrition problem either,
30 days being still too short.

## Verifying a download

`scripts/verify_data.py` checks a manual download before hours of track time get
spent on a directory that is missing a table or has the wrong columns:

```
python scripts/verify_data.py --anki-root data/anki-revlogs-10k \\
    --duolingo data/learning_traces.13m.csv.gz
```

It verifies the column sets against the schemas documented above, flags a
partition count small enough to suggest a sample rather than the full dataset,
checks that `session_seen` is not degenerate (several models depend on that
binomial denominator), and confirms `history_seen` looks left-truncated as
documented. Exit code 1 on any problem.

## Rule for track prompts

Every track prompt states its dataset path as an input and fails immediately if
the path is absent. No track is permitted to substitute synthetic data for a
missing real dataset. `revlogid.synth` exists only so that track
code and tests can be written before the download lands, and every set it
produces is flagged `synthetic=True` with a name prefixed `synthetic-`.
