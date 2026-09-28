"""Adapter for the Duolingo half-life regression learning traces.

Source: ``learning_traces.13m.csv.gz``, released with Settles & Meeder (2016),
*A Trainable Spaced Repetition Model for Language Learning*, ACL. Code and data
description at ``github.com/duolingo/halflife-regression`` (MIT, (c) 2016
Duolingo, Inc.); the CSV itself is on Harvard Dataverse, doi:10.7910/DVN/N8XJME.

Columns::

    p_recall, timestamp, delta, user_id, learning_language, ui_language,
    lexeme_id, lexeme_string, history_seen, history_correct,
    session_seen, session_correct

Two properties of this source dominate every track that uses it:

1. It is **session-level**, not per-review. ``p_recall`` is the proportion of
   exercises in one lesson where the lexeme was recalled, over ``session_seen``
   trials. Treating a row as one Bernoulli observation throws away the
   denominator and understates uncertainty, so ``trials`` carries it.
2. It is a **two-week window** (28 Feb to 12 Mar 2013) sampled from learners who
   were already mid-course: ``history_seen`` is frequently non-zero on the first
   observed row. The set is therefore left-truncated, and nothing about
   time-to-dropout from onboarding, or about first-exposure learning, is
   identifiable from it.

What it does carry that the Anki logs do not: real UNIX timestamps (so time of
day and day of week work), ``lexeme_string`` surface forms (so lexical features
work), and ``learning_language``/``ui_language`` pairs (so cross-language
comparisons work).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..schema import (
    Capabilities,
    ReviewSet,
    add_review_index,
    coerce,
    day_index,
    normalise_ids,
)

LICENSE = "MIT (code and data release, (c) 2016 Duolingo, Inc.); cite Settles & Meeder 2016"

#: Published collection window, used to pin observation_days rather than
#: inferring it from whatever subsample happens to be loaded.
WINDOW_DAYS = 14

RAW_COLUMNS = (
    "p_recall",
    "timestamp",
    "delta",
    "user_id",
    "learning_language",
    "ui_language",
    "lexeme_id",
    "lexeme_string",
    "history_seen",
    "history_correct",
    "session_seen",
    "session_correct",
)


def capabilities(
    observation_days: int = WINDOW_DAYS, n_learners: int = 0, n_items: int = 0
) -> Capabilities:
    return Capabilities(
        name="duolingo-hlr-13m",
        binary_outcome=False,  # p_recall is a session proportion
        graded_response=False,  # no again/hard/good/easy grading
        response_latency=False,  # response times are not in the public release
        wall_clock=True,  # real UNIX timestamps
        item_text=True,  # lexeme_string
        item_grouping=True,  # learning_language / ui_language pair
        observation_days=observation_days,
        n_learners=n_learners,
        n_items=n_items,
        left_truncated=True,  # history_seen > 0 on entry
        provenance="Settles & Meeder 2016, learning_traces.13m.csv (Harvard Dataverse)",
    )


def load(
    path: str | Path,
    nrows: int | None = None,
    learning_language: str | None = None,
) -> ReviewSet:
    """Load ``learning_traces.13m.csv[.gz]`` from a local copy.

    Not fetchable from a sandboxed session: Harvard Dataverse is blocked and the
    file is not mirrored on GitHub. See ``docs/DATA.md``.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download from doi:10.7910/DVN/N8XJME; see docs/DATA.md."
        )
    raw = pd.read_csv(path, nrows=nrows)
    if learning_language:
        raw = raw[raw["learning_language"] == learning_language]
    return from_raw(raw)


def from_raw(raw: pd.DataFrame) -> ReviewSet:
    missing = set(RAW_COLUMNS) - set(raw.columns)
    if missing:
        raise ValueError(f"learning traces frame is missing columns: {sorted(missing)}")

    df = raw.copy()
    ts = pd.to_datetime(df["timestamp"].astype("int64"), unit="s", utc=True)
    day = pd.Series(day_index(ts), index=df.index)
    learner = pd.Series(normalise_ids(df["user_id"]), index=df.index)
    day_offset = day.groupby(learner).transform(lambda s: s - s.min())

    session_seen = df["session_seen"].astype("int64").clip(lower=1)

    out = pd.DataFrame(
        {
            "learner_id": learner.astype("int64"),
            "item_id": pd.Series(normalise_ids(df["lexeme_id"]), index=df.index),
            "day_offset": day_offset.astype("int64"),
            # delta is seconds since the previous session containing this lexeme,
            # and is present even on the first in-window row because the window
            # is left-truncated
            "elapsed_days": (df["delta"].astype("float64") / 86_400.0),
            "outcome": df["p_recall"].astype("float64").clip(0.0, 1.0),
            "outcome_kind": "session_proportion",
            "trials": session_seen,
            "rating": pd.NA,
            "latency_ms": pd.NA,
            "wall_clock_utc": ts,
            "group_id": (
                df["ui_language"].astype("string")
                + "->"
                + df["learning_language"].astype("string")
            ),
            "item_text": df["lexeme_string"].astype("string"),
        }
    )
    out = add_review_index(out)
    out = coerce(out)

    span = int(out["day_offset"].max() - out["day_offset"].min()) + 1
    rs = ReviewSet(
        frame=out,
        capabilities=capabilities(
            observation_days=max(span, 1),
            n_learners=int(out["learner_id"].nunique()),
            n_items=int(out["item_id"].nunique()),
        ),
        license=LICENSE,
        synthetic=False,
    )
    rs.notes.append(
        "outcome is a session proportion over `trials` exercises, not a Bernoulli "
        "draw; weight every likelihood by trials or the standard errors are wrong"
    )
    rs.notes.append(
        "left-truncated two-week window: history_seen is non-zero on entry, so "
        "review_index 1 is not first exposure and dropout is not measurable"
    )
    return rs
