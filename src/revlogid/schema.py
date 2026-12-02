"""Canonical review-log schema shared by every track.

Design rule carried over from prior repos: a claim to have measured something
must structurally carry the measurement. Here that is enforced by
:class:`Capabilities`. A ReviewSet declares which fields its source dataset
actually contains; a track that needs a field it does not have fails loudly at
construction rather than silently computing on nulls.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd

#: Columns every adapter must produce, in order.
CANONICAL_COLUMNS: tuple[str, ...] = (
    "learner_id",      # opaque, stable within a dataset
    "item_id",         # opaque, stable within a learner
    "day_offset",      # int, days since that learner's first observed review
    "elapsed_days",    # float, days since previous review of this item; NaN on first
    "review_index",    # int, 1-based position within (learner_id, item_id)
    "outcome",         # float in [0, 1]
    "outcome_kind",    # "binary" | "session_proportion"
    "trials",          # int, exercises behind `outcome` (1 when binary)
    "rating",          # Int8 1-4 (Anki again/hard/good/easy); NA if unavailable
    "latency_ms",      # Int64 response time; NA if unavailable
    "wall_clock_utc",  # datetime64[ns, UTC]; NaT if the source has no wall clock
    "group_id",        # deck / language-pair / course; NA if unavailable
    "item_text",       # surface form of the item; NA if the source is anonymised
)

DTYPES: dict[str, str] = {
    "learner_id": "int64",
    "item_id": "int64",
    "day_offset": "int64",
    "elapsed_days": "float64",
    "review_index": "int64",
    "outcome": "float64",
    "outcome_kind": "string",
    "trials": "int64",
    "rating": "Int8",
    "latency_ms": "Int64",
    "group_id": "string",
    "item_text": "string",
}

OUTCOME_KINDS = frozenset({"binary", "session_proportion"})


class CapabilityError(RuntimeError):
    """Raised when a track asks a dataset for something it does not contain."""


@dataclass(frozen=True)
class Capabilities:
    """What a source dataset structurally supports.

    These are properties of the *source*, not of a particular sample. They are
    set by the adapter that reads the dataset, never inferred from whether a
    column happens to be non-null in some slice.
    """

    name: str
    #: outcome is a per-review success/failure rather than a session proportion
    binary_outcome: bool
    #: a graded response (Anki-style again/hard/good/easy) is present
    graded_response: bool
    #: per-review response latency is present
    response_latency: bool
    #: real calendar timestamps, so time-of-day and day-of-week are recoverable
    wall_clock: bool
    #: the surface form of the item is present (needed for lexical features)
    item_text: bool
    #: a deck / course / language grouping is present
    item_grouping: bool
    #: observation window in days; bounds any survival or long-run claim
    observation_days: int
    #: Independent units in the source. Field presence is not sufficient to
    #: decide whether a question is answerable: a single-learner export has
    #: every field track 5 needs and still cannot support a learner-clustered
    #: interval, because every bootstrap resample is the same person. Counting
    #: independent units at the planning layer is what stops that from being
    #: discovered as a zero-width confidence interval three steps later.
    n_learners: int = 0
    n_items: int = 0
    #: True when the window starts mid-history, so the first observed review of
    #: an item is not that item's first-ever exposure. Any claim about learning
    #: from first exposure, or about time-to-dropout measured from onboarding,
    #: is invalid on a left-truncated source.
    left_truncated: bool = False
    #: free-text provenance, printed in every findings header
    provenance: str = ""

    def require(self, *names: str) -> None:
        """Assert that every named capability is available, else raise."""
        missing = []
        for n in names:
            if not hasattr(self, n):
                raise AttributeError(f"unknown capability: {n!r}")
            if not getattr(self, n):
                missing.append(n)
        if missing:
            raise CapabilityError(
                f"dataset {self.name!r} does not support: {', '.join(sorted(missing))}. "
                f"Provenance: {self.provenance or 'unspecified'}"
            )

    def require_complete_histories(self) -> None:
        if self.left_truncated:
            raise CapabilityError(
                f"dataset {self.name!r} is left-truncated: the first observed review "
                "of an item is not its first exposure, so this claim is not "
                "identifiable from it"
            )

    def require_learners(self, minimum: int) -> None:
        if self.n_learners and self.n_learners < minimum:
            raise CapabilityError(
                f"dataset {self.name!r} has {self.n_learners} learner(s), and this "
                f"claim needs at least {minimum} independent learners. Anything "
                "resampled or grouped over learners here would be a resample of "
                "the same person."
            )

    def require_items(self, minimum: int) -> None:
        if self.n_items and self.n_items < minimum:
            raise CapabilityError(
                f"dataset {self.name!r} has {self.n_items} item(s), and this claim "
                f"needs at least {minimum}"
            )

    def require_observation_days(self, minimum: int) -> None:
        if self.observation_days < minimum:
            raise CapabilityError(
                f"dataset {self.name!r} observes {self.observation_days} days, "
                f"which cannot support a claim needing {minimum}"
            )


@dataclass
class ReviewSet:
    """A validated canonical review log plus the capabilities of its source."""

    frame: pd.DataFrame
    capabilities: Capabilities
    #: SPDX-style identifier or short licence note for the underlying data
    license: str = "UNKNOWN"
    #: True when the rows were generated rather than observed
    synthetic: bool = False
    notes: list[str] = field(default_factory=list)
    #: Planted parameters, for synthetic sets only. A recovery test against known
    #: ground truth is the strongest check available without real data: it shows
    #: an estimator can find an effect that is genuinely there, which a null
    #: result on real data otherwise cannot distinguish from a broken estimator.
    #: Must stay empty for observed data; there is no ground truth to put in it.
    truth: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.frame = coerce(self.frame)
        if self.truth and not self.synthetic:
            raise ValueError(
                "truth is planted ground truth and only exists for generated "
                "data; an observed ReviewSet must not carry one"
            )

    def __len__(self) -> int:
        return len(self.frame)

    @property
    def n_learners(self) -> int:
        return int(self.frame["learner_id"].nunique())

    @property
    def n_items(self) -> int:
        return int(self.frame["item_id"].nunique())

    def require(self, *names: str) -> "ReviewSet":
        """Capability gate, chainable: ``rs.require("item_text").frame``."""
        self.capabilities.require(*names)
        return self

    def header(self) -> str:
        kind = "SYNTHETIC" if self.synthetic else "observed"
        return (
            f"{self.capabilities.name} [{kind}] "
            f"{len(self):,} reviews / {self.n_learners:,} learners / "
            f"{self.n_items:,} items / {self.capabilities.observation_days}d window "
            f"/ licence {self.license}"
        )


def empty_frame() -> pd.DataFrame:
    return coerce(pd.DataFrame({c: [] for c in CANONICAL_COLUMNS}))


def coerce(df: pd.DataFrame) -> pd.DataFrame:
    """Return ``df`` with canonical columns, order and dtypes."""
    missing = [c for c in CANONICAL_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"frame is missing canonical columns: {missing}")
    out = df.loc[:, list(CANONICAL_COLUMNS)].copy()
    for col, dtype in DTYPES.items():
        out[col] = out[col].astype(dtype)
    ts = pd.to_datetime(out["wall_clock_utc"], utc=True)
    # Pin the resolution. pandas infers it from the input, so the same column can
    # arrive as datetime64[s], [us] or [ns] depending on how it was built, and any
    # code that casts to int64 and divides by a hardcoded factor is then silently
    # wrong by a factor of a million. Use `epoch_seconds` rather than casting.
    try:
        ts = ts.dt.as_unit("us")
    except AttributeError:  # pandas < 2.0
        pass
    out["wall_clock_utc"] = ts
    return out.reset_index(drop=True)


EPOCH = pd.Timestamp("1970-01-01", tz="UTC")


def epoch_seconds(ts: pd.Series) -> np.ndarray:
    """Seconds since the epoch, independent of the column's datetime resolution.

    ``ts.astype("int64")`` returns whatever unit the column happens to carry, so
    dividing it by a fixed constant is a bug waiting to happen. This was not
    hypothetical: it collapsed every Duolingo review onto day 0 and merged every
    learner's history into a single study session before it was caught.
    """
    return pd.to_datetime(ts, utc=True).sub(EPOCH).dt.total_seconds().to_numpy(
        dtype="float64"
    )


def day_index(ts: pd.Series, rollover_hour_utc: float = 0.0) -> np.ndarray:
    """Whole days since the epoch, resolution-independent.

    ``rollover_hour_utc`` is the UTC hour at which one study day ends and the
    next begins. The default, 0, is UTC midnight. Anki itself starts a new day
    at a local hour (4am by default), so for a learner who studies across UTC
    midnight a UTC calendar day cuts one session in two; see
    :func:`infer_rollover_hour_utc`.
    """
    return np.floor(
        (epoch_seconds(ts) - 3600.0 * float(rollover_hour_utc)) / 86_400.0
    ).astype("int64")


def infer_rollover_hour_utc(ts: pd.Series, quiet_tolerance: float = 0.1) -> int:
    """The UTC hour to start a study day at, inferred from when reviews happen.

    A raw export carries UTC timestamps but not the learner's time zone or
    Anki's rollover setting, so the day boundary has to be placed from the data.
    Reviews are counted by UTC hour, and an hour is *quiet* when its count is
    at most ``quiet_tolerance`` (10% by default) of the way from the quietest
    hour's count to the mean hour's count. The boundary goes at the middle of the longest circular run of quiet
    hours, so one stray review in the night does not move it to a mid-afternoon
    lull, and ties between equally long runs go to the earliest UTC hour, so the
    answer is deterministic. For a learner who sleeps, the boundary lands inside
    the sleep gap, which is where Anki's own 4am-local rollover sits. For a
    learner with no gap it lands at the least-used hours, which is the least
    bad place for any fixed boundary.

    Returns 0 (UTC midnight, the old behaviour) when there is nothing to infer
    from: no timestamps, or every hour equally busy. Call it on one learner at a
    time; pooled learners in different zones have no shared quiet hours.
    """
    t = pd.to_datetime(pd.Series(ts), utc=True).dropna()
    if len(t) == 0:
        return 0
    counts = np.bincount(t.dt.hour.to_numpy(dtype="int64"), minlength=24)
    lo, mean = float(counts.min()), float(counts.mean())
    if lo == mean:
        return 0
    quiet = counts <= lo + quiet_tolerance * (mean - lo)
    best_len, best_start = 0, 0
    for start in range(24):
        if not quiet[start] or quiet[(start - 1) % 24]:
            continue  # only start counting at the first quiet hour of a run
        n = 0
        while n < 24 and quiet[(start + n) % 24]:
            n += 1
        if n > best_len:
            best_len, best_start = n, start
    return int((best_start + best_len // 2) % 24)


def add_review_index(
    df: pd.DataFrame, order_by: str = "day_offset"
) -> pd.DataFrame:
    """Add 1-based ``review_index`` within each (learner_id, item_id)."""
    df = df.sort_values(["learner_id", "item_id", order_by], kind="mergesort")
    df["review_index"] = df.groupby(["learner_id", "item_id"]).cumcount() + 1
    return df


def add_elapsed_days(
    df: pd.DataFrame, day_col: str = "day_offset"
) -> pd.DataFrame:
    """Add ``elapsed_days`` (NaN on the first review of an item)."""
    df = df.sort_values(["learner_id", "item_id", day_col], kind="mergesort")
    df["elapsed_days"] = (
        df.groupby(["learner_id", "item_id"])[day_col].diff().astype("float64")
    )
    return df


def normalise_ids(values: Iterable) -> np.ndarray:
    """Factorise arbitrary identifiers to dense int64 codes."""
    codes, _ = pd.factorize(pd.Series(list(values)), sort=True)
    return codes.astype("int64")
