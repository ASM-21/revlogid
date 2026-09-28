"""Grouped and temporal splits.

Prior repos hit the same independence bug three times: pooling non-independent
rows and treating them as replicates. Review logs are worse than most data for
this, because a single learner contributes thousands of correlated rows and a
single item is reviewed many times by the same learner.

There is deliberately no row-level KFold in this module. If a track wants one it
has to write it itself and defend it.
"""

from __future__ import annotations

from typing import Iterator, Literal

import numpy as np
import pandas as pd

GroupKey = Literal["learner_id", "item_id"]


def group_kfold(
    df: pd.DataFrame,
    n_splits: int = 5,
    group: GroupKey = "learner_id",
    seed: int = 0,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (train_idx, test_idx) with every ``group`` value wholly on one side.

    Groups are shuffled with ``seed`` then assigned round-robin to folds by
    descending size, which keeps fold row counts close even when group sizes are
    heavily skewed (they always are: a few learners do most of the reviews).
    """
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2")
    sizes = df.groupby(group).size().sort_values(ascending=False)
    if len(sizes) < n_splits:
        raise ValueError(
            f"{len(sizes)} distinct {group} values cannot fill {n_splits} folds"
        )

    rng = np.random.default_rng(seed)
    keys = sizes.index.to_numpy()
    order = np.argsort(-sizes.to_numpy(), kind="stable")
    keys = keys[order]
    # break ties deterministically but without alphabetical bias
    jitter = rng.permutation(len(keys))
    keys = keys[np.argsort(np.argsort(-sizes.to_numpy()[order]) * len(keys) + jitter,
                           kind="stable")]

    loads = np.zeros(n_splits)
    assignment: dict = {}
    for k in keys:
        f = int(np.argmin(loads))
        assignment[k] = f
        loads[f] += float(sizes[k])

    fold_of_row = df[group].map(assignment).to_numpy()
    all_idx = np.arange(len(df))
    for f in range(n_splits):
        test = all_idx[fold_of_row == f]
        train = all_idx[fold_of_row != f]
        yield train, test


def temporal_holdout(
    df: pd.DataFrame, holdout_frac: float = 0.2, day_col: str = "day_offset"
) -> tuple[np.ndarray, np.ndarray]:
    """Split by calendar day: train on the past, test on the future.

    Use this, not a grouped split, whenever the claim is about *prediction*
    rather than about a population-level effect. A grouped split still lets the
    model see a learner's future when predicting their past.
    """
    if not 0 < holdout_frac < 1:
        raise ValueError("holdout_frac must be in (0, 1)")
    days = df[day_col].to_numpy()
    cut = np.quantile(days, 1 - holdout_frac)
    train = np.flatnonzero(days <= cut)
    test = np.flatnonzero(days > cut)
    if len(test) == 0 or len(train) == 0:
        raise ValueError("temporal split produced an empty side; widen the window")
    return train, test


def blocked_group_temporal(
    df: pd.DataFrame,
    n_splits: int = 5,
    holdout_frac: float = 0.2,
    group: GroupKey = "learner_id",
    day_col: str = "day_offset",
    seed: int = 0,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Grouped folds where the test side is additionally restricted to the future.

    The strictest of the three, and the right default for any claim of the form
    "model A predicts recall better than model B".
    """
    # This previously read df[group and "day_offset"]. That expression happens to
    # evaluate to "day_offset" for every truthy group, so the behaviour was
    # correct, but it read as though group selected the column. Spelled out.
    days = df[day_col].to_numpy()
    cut = np.quantile(days, 1 - holdout_frac)
    for train, test in group_kfold(df, n_splits=n_splits, group=group, seed=seed):
        train = train[days[train] <= cut]
        test = test[days[test] > cut]
        if len(train) and len(test):
            yield train, test


def independence_check(
    df: pd.DataFrame, arm_col: str, group: GroupKey = "learner_id", min_groups: int = 2
) -> None:
    """Fail if any arm of a comparison is backed by too few independent groups.

    This is the guard for the specific bug that produced a spurious effect in a
    previous repo: an apparent between-arm difference that was really a
    one-group-versus-one-group comparison.
    """
    counts = df.groupby(arm_col)[group].nunique()
    bad = counts[counts < min_groups]
    if len(bad):
        raise ValueError(
            f"arms {list(bad.index)} are backed by fewer than {min_groups} distinct "
            f"{group} values ({bad.to_dict()}); the comparison is not replicated"
        )


def warm_start_folds(
    df: pd.DataFrame,
    n_splits: int = 5,
    holdout_frac: float = 0.25,
    group: GroupKey = "learner_id",
    day_col: str = "day_offset",
    seed: int = 0,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Folds where the test learners are already represented in training.

    The mirror image of :func:`group_kfold`, and the two answer different
    questions. A learner-grouped split asks how a model does on a learner it has
    never seen, which is the cold-start case. This one trains on everyone's past
    and tests on a subset of learners' future, which is the case a deployed
    system is actually in most of the time.

    The distinction matters for any model with a per-learner parameter. Learner
    ability is unestimable for a held-out learner, so a grouped split scores
    only the item half of the model and will understate it. Reporting one number
    without saying which regime it came from is the common way this gets
    muddled.
    """
    days = df[day_col].to_numpy()
    cut = np.quantile(days, 1 - holdout_frac)
    train = np.flatnonzero(days <= cut)
    future = np.flatnonzero(days > cut)
    if len(train) == 0 or len(future) == 0:
        raise ValueError("temporal cut produced an empty side; widen the window")

    rng = np.random.default_rng(seed)
    keys = pd.unique(df.iloc[future][group])
    if len(keys) < n_splits:
        raise ValueError(
            f"{len(keys)} distinct {group} values in the future window cannot fill "
            f"{n_splits} folds"
        )
    assignment = dict(zip(keys, rng.integers(0, n_splits, size=len(keys))))
    fold_of = df.iloc[future][group].map(assignment).to_numpy()
    for f in range(n_splits):
        test = future[fold_of == f]
        if len(test):
            yield train, test
