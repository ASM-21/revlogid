"""Tests for the grouped array helpers.

These replaced `groupby(...).transform(lambda ...)` across four tracks. The
lambda form runs Python once per group and there is a group for every
learner-item pair, which made a single history feature the dominant cost in
three separate tracks. Correctness here is load-bearing for all of them, so
every helper is checked against the pandas expression it replaced.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from revlogid import grouping


@pytest.fixture
def frame():
    rng = np.random.default_rng(0)
    rows = []
    for learner in range(6):
        for item in range(5):
            for day in range(int(rng.integers(1, 7))):
                rows.append(
                    {"learner_id": learner, "item_id": item, "day_offset": day,
                     "outcome": float(rng.random() < 0.8), "trials": int(rng.integers(1, 5))}
                )
    return pd.DataFrame(rows).sort_values(
        ["learner_id", "item_id", "day_offset"], kind="mergesort"
    ).reset_index(drop=True)


def _blocks(df):
    return grouping.block_starts(
        df["learner_id"].to_numpy(), df["item_id"].to_numpy()
    )


def test_block_starts_finds_every_group(frame):
    starts, lengths = _blocks(frame)
    assert len(starts) == frame.groupby(["learner_id", "item_id"]).ngroups
    assert lengths.sum() == len(frame)


def test_exclusive_cumsum_matches_the_pandas_expression_it_replaced(frame):
    """PINNED: identical arithmetic to shift(1).cumsum(), without the lambda."""
    starts, lengths = _blocks(frame)
    fast = grouping.exclusive_cumsum(
        frame["outcome"].to_numpy(dtype="float64"), starts, lengths
    )
    slow = (
        frame.groupby(["learner_id", "item_id"], sort=False)["outcome"]
        .transform(lambda s: s.shift(1).cumsum())
        .fillna(0.0)
        .to_numpy()
    )
    np.testing.assert_allclose(fast, slow)


def test_position_within_matches_cumcount(frame):
    starts, lengths = _blocks(frame)
    fast = grouping.position_within(starts, lengths)
    slow = frame.groupby(["learner_id", "item_id"], sort=False).cumcount().to_numpy()
    np.testing.assert_array_equal(fast, slow)


def test_shift_within_matches_grouped_shift(frame):
    starts, _ = _blocks(frame)
    fast = grouping.shift_within(
        frame["day_offset"].to_numpy(dtype="float64"), starts
    )
    slow = (
        frame.groupby(["learner_id", "item_id"], sort=False)["day_offset"]
        .shift(1)
        .to_numpy(dtype="float64")
    )
    np.testing.assert_allclose(fast, slow, equal_nan=True)


def test_demean_within_matches_grouped_demeaning(frame):
    starts, lengths = _blocks(frame)
    v = frame["trials"].to_numpy(dtype="float64")
    fast = grouping.demean_within(v, starts, lengths)
    slow = v - frame.groupby(["learner_id", "item_id"], sort=False)["trials"].transform(
        "mean"
    ).to_numpy(dtype="float64")
    np.testing.assert_allclose(fast, slow)


def test_helpers_handle_an_empty_frame():
    starts, lengths = grouping.block_starts(np.array([]), np.array([]))
    assert len(starts) == 0
    assert grouping.exclusive_cumsum(np.array([]), starts, lengths).size == 0
    assert grouping.position_within(starts, lengths).size == 0


def test_single_row_groups_have_no_history(frame):
    starts, lengths = _blocks(frame)
    fast = grouping.exclusive_cumsum(
        frame["outcome"].to_numpy(dtype="float64"), starts, lengths
    )
    assert (fast[starts] == 0.0).all()


def test_assert_sorted_rejects_an_interleaved_frame(frame):
    """PINNED: an unsorted frame gives plausible numbers, not an error.

    That is the dangerous case, so the check exists and is cheap.
    """
    grouping.assert_sorted(frame, "learner_id", "item_id")
    shuffled = frame.sample(frac=1.0, random_state=1)
    with pytest.raises(ValueError, match="not sorted"):
        grouping.assert_sorted(shuffled, "learner_id", "item_id")


def test_block_starts_requires_a_key():
    with pytest.raises(ValueError, match="at least one key"):
        grouping.block_starts()
