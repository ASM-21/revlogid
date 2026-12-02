"""Adapter for a raw Anki review-log export.

This is the CSV shape Anki add-ons and the py-fsrs test fixtures produce::

    card_id, review_rating, review_time, review_duration

and it differs from :mod:`~revlogid.adapters.anki_revlogs` in one
way that matters more than it sounds: **it keeps the wall clock.** The published
`anki-revlogs-10k` builder derives an integer ``day_offset`` from ``review_time``
and then drops ``review_time``, so time-of-day analysis is impossible there. A
raw export has the timestamp, so the same underlying application supports
questions the published dataset cannot.

That is worth stating plainly because the repo's dataset-to-track table is
easily misread as "Anki logs have no wall clock". They do. The *published 10k
dataset* does not.

What a single export cannot do is anything cross-learner. One export is one
person, so learner-grouped cross-validation, learner-clustered bootstraps and
attrition modelling are all unavailable. That is not a capability question in
the field-presence sense, which is why :mod:`revlogid.tracks` also
carries minimum independent-unit requirements.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..schema import (
    Capabilities,
    ReviewSet,
    add_elapsed_days,
    add_review_index,
    coerce,
    day_index,
    infer_rollover_hour_utc,
    normalise_ids,
)

RAW_COLUMNS = ("card_id", "review_rating", "review_time", "review_duration")

#: The py-fsrs fixture used as the reference example is MIT licensed, and the
#: learner published it deliberately as test data. Any other export carries
#: whatever terms its owner attaches; a personal review log is personal data and
#: should not be redistributed without the owner's say-so.
DEFAULT_LICENSE = "depends on the export; see docs/DATA.md"


def capabilities(
    observation_days: int,
    n_learners: int = 1,
    n_items: int = 0,
    provenance: str = "raw Anki export",
) -> Capabilities:
    return Capabilities(
        name="anki-export",
        binary_outcome=True,
        graded_response=True,
        response_latency=True,
        wall_clock=True,  # unlike the published 10k builder, this keeps it
        item_text=False,  # a revlog export carries card ids, not note fields
        item_grouping=False,  # no deck table in this export shape
        observation_days=observation_days,
        n_learners=n_learners,
        n_items=n_items,
        left_truncated=False,
        provenance=provenance,
    )


def load(
    path: str | Path,
    learner_id: int = 0,
    license: str = DEFAULT_LICENSE,
    provenance: str | None = None,
    rollover_hour_utc: int | str = "auto",
) -> ReviewSet:
    """Load one exported review log as a single-learner canonical set."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. See docs/DATA.md for where to get an Anki export."
        )
    raw = pd.read_csv(path)
    return from_raw(
        raw,
        learner_id=learner_id,
        license=license,
        provenance=provenance or f"raw Anki export {path.name}",
        rollover_hour_utc=rollover_hour_utc,
    )


def from_raw(
    raw: pd.DataFrame,
    learner_id: int = 0,
    license: str = DEFAULT_LICENSE,
    provenance: str = "raw Anki export",
    rollover_hour_utc: int | str = "auto",
) -> ReviewSet:
    """Build the canonical set from a raw export frame.

    ``rollover_hour_utc`` places the boundary between study days. Anki counts
    intervals in its own days, which start at a local hour (4am by default),
    not at UTC midnight. The export has UTC timestamps and no time zone, so
    ``"auto"`` infers the boundary from the learner's quiet hours
    (:func:`~revlogid.schema.infer_rollover_hour_utc`). Pass ``0`` for the old
    UTC-midnight behaviour or an explicit hour if the learner's zone is known.
    On the bundled export the learner studies from about 15:00 to 05:00 UTC,
    so UTC midnight fell in the middle of their sessions: it counted 370
    next-day reviews as same-day re-drills and 30 same-session reviews, 27 of
    them under an hour apart, as one-day intervals.
    """
    missing = set(RAW_COLUMNS) - set(raw.columns)
    if missing:
        raise ValueError(f"export is missing columns: {sorted(missing)}")

    df = raw.copy()
    # exports mix "...T20:32:32.250000+00:00" and "...T17:03:18+00:00" in one
    # file, so a single strptime format will not do
    ts = pd.to_datetime(df["review_time"], utc=True, format="ISO8601")
    if rollover_hour_utc == "auto":
        rollover = infer_rollover_hour_utc(ts)
    elif isinstance(rollover_hour_utc, (int, np.integer)) and not isinstance(
        rollover_hour_utc, bool
    ) and 0 <= rollover_hour_utc <= 23:
        rollover = int(rollover_hour_utc)
    else:
        raise ValueError(
            "rollover_hour_utc must be 'auto' or a whole UTC hour from 0 to 23, "
            f"not {rollover_hour_utc!r}"
        )
    day = day_index(ts, rollover)

    out = pd.DataFrame(
        {
            "learner_id": np.full(len(df), learner_id, dtype="int64"),
            "item_id": normalise_ids(df["card_id"]),
            "day_offset": (day - day.min()).astype("int64"),
            # rating 1 is "again", the only failure grade
            "outcome": (df["review_rating"].astype("int64") > 1).astype("float64"),
            "outcome_kind": "binary",
            "trials": 1,
            "rating": df["review_rating"].astype("Int8"),
            "latency_ms": df["review_duration"].astype("Int64"),
            "wall_clock_utc": ts,
            "group_id": pd.NA,
            "item_text": pd.NA,
        }
    )
    out = add_review_index(out)
    out = add_elapsed_days(out)
    out = coerce(out)

    span = int(out["day_offset"].max() - out["day_offset"].min()) + 1
    n_learners = int(out["learner_id"].nunique())
    rs = ReviewSet(
        frame=out,
        capabilities=capabilities(
            span,
            n_learners=n_learners,
            n_items=int(out["item_id"].nunique()),
            provenance=provenance,
        ),
        license=license,
        synthetic=False,
    )
    rs.notes.append(
        "outcome = (rating > 1); Anki's 'again' is the only failure grade"
    )
    rs.notes.append(
        f"study days start at {rollover:02d}:00 UTC"
        + (" (inferred from the learner's quiet hours)"
           if rollover_hour_utc == "auto" else "")
    )
    if n_learners == 1:
        rs.notes.append(
            "single learner: nothing cross-learner is estimable from this source, "
            "and any learner-clustered interval computed on it is a resample of "
            "one person"
        )
    return rs


def concat(review_sets) -> ReviewSet:
    """Stack several exports into one multi-learner set.

    Learner ids are reassigned so two exports cannot collide, and day offsets are
    rebased to a shared origin so the observation window means the same thing for
    everyone. Item ids are namespaced by learner, because card ids from two
    different collections are unrelated even when they happen to match.

    Each set keeps the study-day boundary it was loaded with (inferred or
    explicit), so every learner's intervals are exactly what they were alone.
    Only the origin is shared: a set's day 0 is placed on the UTC date of its
    first review, so learners are aligned to within a day of each other.
    """
    sets = list(review_sets)
    if not sets:
        raise ValueError("no review sets to concatenate")
    if len(sets) == 1:
        return sets[0]

    frames = []
    for i, rs in enumerate(sets):
        f = rs.frame.copy()
        f["learner_id"] = i
        f["item_id"] = f["item_id"] + i * 1_000_000_000
        # keep this set's own day boundary rather than re-deriving one here,
        # which would silently override an explicit rollover_hour_utc; only the
        # origin is shared, anchored on the UTC date of the set's first review
        first = pd.Series([f["wall_clock_utc"].min()])
        origin = int(day_index(first)[0]) - int(f["day_offset"].min())
        f["_abs_day"] = f["day_offset"].astype("int64") + origin
        frames.append(f)
    merged = pd.concat(frames, ignore_index=True)

    base = merged.pop("_abs_day").to_numpy(dtype="int64")
    merged["day_offset"] = (base - base.min()).astype("int64")
    merged = add_review_index(merged)
    merged = add_elapsed_days(merged)
    merged = coerce(merged)

    span = int(merged["day_offset"].max() - merged["day_offset"].min()) + 1
    return ReviewSet(
        frame=merged,
        capabilities=capabilities(
            span,
            n_learners=int(merged["learner_id"].nunique()),
            n_items=int(merged["item_id"].nunique()),
            provenance=f"{len(sets)} raw Anki exports",
        ),
        license="; ".join(sorted({rs.license for rs in sets})),
        synthetic=False,
    )
