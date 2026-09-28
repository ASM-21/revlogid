"""Adapter for ``open-spaced-repetition/anki-revlogs-10k``.

Source layout (parquet, partitioned by ``user_id``)::

    revlogs/user_id=N/data.parquet
        card_id, day_offset, rating, state, duration, elapsed_days, elapsed_seconds
    cards/user_id=N/data.parquet
        card_id, note_id, deck_id
    decks/user_id=N/data.parquet
        deck_id, parent_id, preset_id

Schema confirmed against ``open-spaced-repetition/anki-revlogs-dataset-builder``
(``build_parquet.py``, AGPL-3.0-or-later).

What this dataset does and does not carry, which is the whole reason
:class:`Capabilities` exists:

* ``rating`` is Anki's 1-4 button (again / hard / good / easy), so a binary
  outcome is ``rating > 1`` and a graded response is available.
* ``duration`` is per-review answer time in milliseconds, so response latency
  is available.
* Wall-clock time is **not** published. The builder derives an integer
  ``day_offset`` from ``review_time`` and then drops ``review_time``. Time of
  day and day of week are therefore unrecoverable. Within-day session structure
  survives via ``elapsed_seconds``.
* Item text is **not** published. Cards are opaque factorised integers, so no
  lexical feature (word frequency, length, orthographic similarity) can be
  computed. ``deck_id`` survives, so deck-level grouping does.

The dataset is not reachable from a sandboxed session (it is hosted on
huggingface.co). Download it manually and point ``root`` at the extracted
directory. See ``docs/DATA.md``.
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
)

#: The builder repo is AGPL-3.0-or-later; the dataset card on Hugging Face is
#: the authority for the data itself. Verify before publishing anything derived.
LICENSE = "see docs/DATA.md (builder AGPL-3.0-or-later; dataset card authoritative)"

RATING_LABELS = {1: "again", 2: "hard", 3: "good", 4: "easy"}


def capabilities(
    observation_days: int, n_learners: int = 0, n_items: int = 0
) -> Capabilities:
    return Capabilities(
        name="anki-revlogs-10k",
        binary_outcome=True,
        graded_response=True,
        response_latency=True,
        wall_clock=False,  # review_time is dropped by the published builder
        item_text=False,  # card ids are factorised integers, no surface form
        item_grouping=True,  # deck_id via the cards table
        observation_days=observation_days,
        n_learners=n_learners,
        n_items=n_items,
        left_truncated=False,  # sequences are filtered to start at a learn start
        provenance=(
            "open-spaced-repetition/anki-revlogs-10k via anki-revlogs-dataset-builder"
        ),
    )


def load(
    root: str | Path,
    users: int | list[int] | None = None,
    min_reviews_per_learner: int = 10,
) -> ReviewSet:
    """Load the dataset from a local extracted copy.

    Parameters
    ----------
    root:
        Directory containing ``revlogs/`` and ``cards/``.
    users:
        ``None`` for all, an int for the first N user partitions (sorted), or an
        explicit list of user ids.
    min_reviews_per_learner:
        Drop learners thinner than this. They add rows without adding
        independent information and distort learner-level variance.
    """
    root = Path(root)
    revlog_dir = root / "revlogs"
    if not revlog_dir.exists():
        raise FileNotFoundError(
            f"{revlog_dir} not found. This dataset is not fetchable from a "
            "sandbox; see docs/DATA.md for the manual download."
        )

    parts = sorted(revlog_dir.glob("user_id=*"))
    ids = [int(p.name.split("=")[1]) for p in parts]
    if isinstance(users, int):
        keep = set(sorted(ids)[:users])
    elif users is not None:
        keep = set(users)
    else:
        keep = set(ids)

    frames = []
    for p, uid in zip(parts, ids):
        if uid not in keep:
            continue
        rev = pd.read_parquet(p)
        rev["user_id"] = uid
        cards_path = root / "cards" / f"user_id={uid}"
        if cards_path.exists():
            cards = pd.read_parquet(cards_path)[["card_id", "deck_id"]]
            rev = rev.merge(cards, on="card_id", how="left")
        else:
            rev["deck_id"] = pd.NA
        frames.append(rev)

    if not frames:
        raise ValueError("no user partitions matched")

    raw = pd.concat(frames, ignore_index=True)
    return from_raw(raw, min_reviews_per_learner=min_reviews_per_learner)


def from_raw(raw: pd.DataFrame, min_reviews_per_learner: int = 10) -> ReviewSet:
    """Convert an already-loaded revlogs frame to the canonical schema."""
    required = {"user_id", "card_id", "day_offset", "rating", "duration"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"revlogs frame is missing columns: {sorted(missing)}")

    df = raw.copy()
    if min_reviews_per_learner > 1:
        counts = df.groupby("user_id")["card_id"].transform("size")
        df = df[counts >= min_reviews_per_learner]
    if df.empty:
        raise ValueError("no learners survived min_reviews_per_learner")

    df["day_offset"] = df.groupby("user_id")["day_offset"].transform(
        lambda s: s - s.min()
    )

    out = pd.DataFrame(
        {
            "learner_id": df["user_id"].astype("int64"),
            "item_id": df["card_id"].astype("int64"),
            "day_offset": df["day_offset"].astype("int64"),
            # rating 1 is "again", the only failure grade
            "outcome": (df["rating"].astype("int64") > 1).astype("float64"),
            "outcome_kind": "binary",
            "trials": 1,
            "rating": df["rating"].astype("Int8"),
            "latency_ms": df["duration"].astype("Int64"),
            "wall_clock_utc": pd.NaT,  # not published; see module docstring
            "group_id": df.get("deck_id", pd.Series(pd.NA, index=df.index)).astype(
                "string"
            ),
            "item_text": pd.NA,  # cards are anonymised; no lexical features
        }
    )
    out = add_review_index(out)
    out = add_elapsed_days(out)
    out = coerce(out)

    span = int(out["day_offset"].max() - out["day_offset"].min()) + 1
    rs = ReviewSet(
        frame=out,
        capabilities=capabilities(
            observation_days=span,
            n_learners=int(out["learner_id"].nunique()),
            n_items=int(out["item_id"].nunique()),
        ),
        license=LICENSE,
        synthetic=False,
    )
    rs.notes.append(
        "outcome = (rating > 1); Anki's 'again' is the failure grade and hard/good/"
        "easy are all successful retrievals"
    )
    rs.notes.append(
        "wall_clock_utc is NaT by construction: the published builder derives "
        "day_offset then drops review_time, so time-of-day analysis is impossible "
        "on this source"
    )
    return rs
