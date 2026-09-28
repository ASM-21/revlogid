"""Grouped array operations without a Python loop per group.

Review logs are grouped every way they can be: by learner, by item, by
learner-item pair, by session. The natural pandas expression for a causal
history feature is ``groupby(...).transform(lambda s: s.shift(1).cumsum())``,
and it is a trap: ``transform`` with a lambda runs the Python callable once per
group, and there is a group for every learner-item pair. On a real review log
that single line dominated the runtime of three separate tracks by an order of
magnitude.

The functions here do the same arithmetic on contiguous blocks with numpy. They
require the frame to be **sorted by the grouping keys**, which every track
already does before computing history features, and they assert it rather than
trusting it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def block_starts(*keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Indices where a new group begins, plus each group's length.

    ``keys`` are the grouping columns as arrays, already sorted so that each
    group is contiguous.
    """
    if not keys:
        raise ValueError("at least one key is required")
    n = len(keys[0])
    if n == 0:
        return np.zeros(0, dtype="int64"), np.zeros(0, dtype="int64")
    changed = np.zeros(n, dtype=bool)
    changed[0] = True
    for k in keys:
        k = np.asarray(k)
        changed[1:] |= k[1:] != k[:-1]
    starts = np.flatnonzero(changed)
    lengths = np.diff(np.r_[starts, n])
    return starts, lengths


def exclusive_cumsum(values: np.ndarray, starts: np.ndarray,
                     lengths: np.ndarray) -> np.ndarray:
    """Running total within each block, excluding the current row.

    Equivalent to ``groupby(...).transform(lambda s: s.shift(1).cumsum())`` with
    zero in place of the leading NaN.
    """
    v = np.asarray(values, dtype="float64")
    if v.size == 0:
        return v
    c = np.cumsum(v)
    base = np.repeat(c[starts] - v[starts], lengths)
    return c - v - base


def shift_within(values: np.ndarray, starts: np.ndarray, fill=np.nan) -> np.ndarray:
    """Previous row's value within each block; ``fill`` at every block start."""
    v = np.asarray(values, dtype="float64")
    if v.size == 0:
        return v
    out = np.empty_like(v)
    out[1:] = v[:-1]
    out[0] = fill
    out[starts] = fill
    return out


def position_within(starts: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """0-based position of each row inside its block."""
    if len(starts) == 0:
        return np.zeros(0, dtype="int64")
    total = int(starts[-1] + lengths[-1])
    return np.arange(total, dtype="int64") - np.repeat(starts, lengths)


def demean_within(values: np.ndarray, starts: np.ndarray,
                  lengths: np.ndarray) -> np.ndarray:
    """Subtract each block's mean from its rows."""
    v = np.asarray(values, dtype="float64")
    if v.size == 0:
        return v
    sums = np.add.reduceat(v, starts)
    return v - np.repeat(sums / lengths, lengths)


def assert_sorted(df: pd.DataFrame, *columns: str) -> None:
    """Fail loudly if the frame is not grouped contiguously by ``columns``.

    Every helper above is only correct on a sorted frame, and an unsorted frame
    produces plausible numbers rather than an error, so the check is cheap
    insurance against the worst kind of bug.
    """
    if df.empty:
        return
    keys = [df[c].to_numpy() for c in columns]
    starts, _ = block_starts(*keys)
    seen = {}
    for s in starts:
        key = tuple(k[s] for k in keys)
        if key in seen:
            raise ValueError(
                f"frame is not sorted by {list(columns)}: group {key} appears in "
                "more than one block, so grouped cumulative features would be wrong"
            )
        seen[key] = True
