"""Track 2 comparison harness.

Runs every (family, pooling regime) pair through the same blocked
group-and-temporal split and reports held-out log-loss, Brier, calibration
error, and the interval-band breakdown.

The split is deliberately the strictest of the three in
:mod:`revlogid.splits`: the test side is both a held-out learner and
a later date. A grouped split alone still lets a model see a learner's future
while predicting their past, and a temporal split alone still lets it memorise
individual learners.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from revlogid import metrics, splits, tracks
from revlogid.schema import ReviewSet

from .models import (
    MODEL_FAMILIES,
    POOLING_REGIMES,
    build,
    predict_in_context,
    retention_rows,
)


@dataclass
class FoldResult:
    model: str
    family: str
    pooling: str
    fold: int
    n_train: int
    n_test: int
    log_loss: float
    brier: float
    ece: float
    skill: float  # vs a constant at the TRAINING base rate, which is honest
    skill_vs_oracle: float  # vs a constant at the test base rate; an upper bound


def run_fold(family: str, group: str | None, train: pd.DataFrame, test: pd.DataFrame,
             fold: int, history: pd.DataFrame | None = None) -> FoldResult:
    """Fit on ``train`` and score ``test``.

    ``history`` is the full retention frame the fold was cut from. When given,
    each test card's earlier reviews are replayed as context before its test
    rows are predicted (see :func:`predict_in_context`); without it the card's
    state restarts at the split boundary.
    """
    model = build(family, group)
    model.fit(train)
    p = (
        predict_in_context(model, test, history)
        if history is not None
        else model.predict(test)
    )
    ordered = test.sort_values(
        ["learner_id", "item_id", "day_offset"], kind="mergesort"
    )
    y = ordered["outcome"].to_numpy(dtype="float64")
    w = ordered["trials"].to_numpy(dtype="float64")
    ll = metrics.log_loss(y, p, w)
    # the honest baseline is a constant at the rate the model could have seen
    train_w = train["trials"].to_numpy(dtype="float64")
    train_rate = float(
        np.sum(train_w * train["outcome"].to_numpy(dtype="float64")) / np.sum(train_w)
    )
    base = metrics.base_rate_log_loss(y, w, rate=train_rate)
    oracle = metrics.base_rate_log_loss(y, w)
    return FoldResult(
        model=model.label,
        family=family,
        pooling=group or "pooled",
        fold=fold,
        n_train=len(train),
        n_test=len(test),
        log_loss=ll,
        brier=metrics.brier(y, p, w),
        ece=metrics.calibration(y, p, w).ece,
        skill=float(1.0 - ll / base) if base > 0 else float("nan"),
        skill_vs_oracle=float(1.0 - ll / oracle) if oracle > 0 else float("nan"),
    )


def compare(
    rs: ReviewSet,
    families: tuple[str, ...] = tuple(MODEL_FAMILIES),
    regimes: tuple[str | None, ...] = POOLING_REGIMES,
    n_splits: int = 5,
    holdout_frac: float = 0.25,
    seed: int = 0,
    max_learners: int | None = None,
    group: str = "learner_id",
) -> pd.DataFrame:
    """Full model-by-pooling comparison. Returns one row per fold.

    ``group`` chooses what the held-out fold holds out, and the two options
    answer different questions. Grouping by learner asks whether the model
    generalises to a person it has never seen. Grouping by item asks whether it
    generalises to a card this population has never studied. A single-learner
    source can only answer the second, and saying which one a number came from
    is part of the number.

    ``max_learners`` subsamples whole learners, never rows. The two-component
    model carries state along each sequence in Python and the random-intercept
    fits solve one scalar problem per group, so a full pass over millions of
    rows is not practical; subsample learners and report the count rather than
    thinning rows, which would break the sequences the state model depends on.
    """
    tracks.require_for("forgetting-curves", rs.capabilities)
    df = retention_rows(rs.frame)
    if max_learners is not None:
        keep = (
            pd.Series(df["learner_id"].unique())
            .sample(n=min(max_learners, df["learner_id"].nunique()), random_state=seed)
            .to_numpy()
        )
        df = df[df["learner_id"].isin(keep)]
    if len(df) < 100:
        raise ValueError(
            f"only {len(df)} rows carry a retention interval; too thin to compare"
        )
    rows: list[FoldResult] = []
    if group not in ("learner_id", "item_id"):
        raise ValueError("group must be 'learner_id' or 'item_id'")
    folds = list(
        splits.blocked_group_temporal(
            df, n_splits=n_splits, holdout_frac=holdout_frac, group=group, seed=seed
        )
    )
    if not folds:
        raise ValueError("split produced no usable folds; widen the window")
    for family in families:
        regs = (None,) if family == "leitner" else regimes
        for regime in regs:
            for i, (tr, te) in enumerate(folds):
                rows.append(
                    run_fold(family, regime, df.iloc[tr], df.iloc[te], i, history=df)
                )
    return pd.DataFrame([r.__dict__ for r in rows])


def summarise(fold_results: pd.DataFrame) -> pd.DataFrame:
    """Mean and spread across folds, ranked by held-out log-loss."""
    g = fold_results.groupby(["family", "pooling"], as_index=False).agg(
        log_loss=("log_loss", "mean"),
        log_loss_sd=("log_loss", "std"),
        brier=("brier", "mean"),
        ece=("ece", "mean"),
        skill=("skill", "mean"),
        skill_vs_oracle=("skill_vs_oracle", "mean"),
        folds=("fold", "count"),
    )
    return g.sort_values("log_loss").reset_index(drop=True)


def decomposition(summary: pd.DataFrame) -> dict:
    """The two contrasts the model set was designed to isolate.

    ``shape_effect``: exponential minus power-law, holding the feature-based
    strength model fixed. Positive means the power law predicts better.

    ``strength_effect``: power-law minus two-component, holding the power decay
    shape fixed. Positive means the recursive state model predicts better.

    ``heuristic_gap``: leitner minus the best fitted model. If this is near zero
    the fitted families are not earning their parameters.
    """
    def best(fam):
        sub = summary[summary["family"] == fam]
        return float(sub["log_loss"].min()) if len(sub) else float("nan")

    fitted = summary[summary["family"] != "leitner"]["log_loss"]
    return {
        "shape_effect": best("exponential") - best("power-law"),
        "strength_effect": best("power-law") - best("two-component"),
        "heuristic_gap": best("leitner")
        - (float(fitted.min()) if len(fitted) else float("nan")),
    }


def interval_breakdown(
    rs: ReviewSet, family: str, group: str | None = None, holdout_frac: float = 0.25
) -> pd.DataFrame:
    """Where in the interval range a family actually wins or loses."""
    tracks.require_for("forgetting-curves", rs.capabilities)
    df = retention_rows(rs.frame)
    tr, te = splits.temporal_holdout(df, holdout_frac)
    model = build(family, group)
    model.fit(df.iloc[tr])
    test = df.iloc[te].sort_values(
        ["learner_id", "item_id", "day_offset"], kind="mergesort"
    )
    return metrics.by_interval(test, predict_in_context(model, df.iloc[te], df))


SHAPE_BANDS = (0.5, 1.0, 3.0, 7.0, 14.0, 30.0, np.inf)


def observed_interval_shape(
    rs: ReviewSet, bands: tuple[float, ...] = SHAPE_BANDS, min_rows: int = 30
) -> pd.DataFrame:
    """Observed recall by interval band, before any model is fitted.

    Every family in this track imposes recall that decreases monotonically with
    elapsed time. Whether the data actually has that shape is a question worth
    asking first, because if it does not then all four are misspecified together
    and comparing them is comparing degrees of wrongness.

    It is not a safe assumption on scheduler-driven logs. The interval is chosen
    by the scheduler as a function of the card's history, so long intervals are
    assigned to cards the learner has repeatedly got right. That selection can
    outweigh forgetting, and on real data it does.
    """
    df = retention_rows(rs.frame)
    t = df["elapsed_days"].to_numpy(dtype="float64")
    y = df["outcome"].to_numpy(dtype="float64")
    rows = []
    for lo, hi in zip(bands[:-1], bands[1:]):
        m = (t >= lo) & (t < hi)
        if m.sum() < min_rows:
            continue
        rows.append(
            {
                "interval_lo": lo,
                "interval_hi": hi,
                "n_rows": int(m.sum()),
                "observed_recall": float(y[m].mean()),
            }
        )
    return pd.DataFrame(rows)


def shape_verdict(shape: pd.DataFrame) -> dict:
    """Is observed recall monotonically decreasing in interval?

    A ``False`` here invalidates the whole family comparison rather than
    adjusting it, so it is reported before the rankings, not after.
    """
    if len(shape) < 3:
        return {"assessable": False, "reason": "too few populated interval bands"}
    r = shape["observed_recall"].to_numpy(dtype="float64")
    diffs = np.diff(r)
    peak = int(np.argmax(r))
    return {
        "assessable": True,
        "monotone_decreasing": bool(np.all(diffs <= 1e-9)),
        "rises_before_falling": bool(peak not in (0, len(r) - 1)),
        "peak_band": [
            float(shape.iloc[peak]["interval_lo"]),
            float(shape.iloc[peak]["interval_hi"]),
        ],
        "recall_at_shortest": float(r[0]),
        "recall_at_peak": float(r[peak]),
        "recall_at_longest": float(r[-1]),
        "note": (
            "the interval is assigned by the scheduler as a function of the "
            "card's history, so a positive marginal interval-recall association "
            "confounds the causal effect of delay with the scheduler's choice of "
            "which cards earn long intervals. Conditioning on how often a card "
            "has been failed reduces the rise but does not remove it"
        ),
    }
