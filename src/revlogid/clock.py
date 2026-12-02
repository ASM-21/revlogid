"""Elapsed time from the wall clock, not from a calendar-day index.

Every adapter derives ``elapsed_days`` by differencing an integer day index, so
an interval shorter than a day is 0 and an interval that straddles the day
boundary is 1, whatever the wall clock says. On a source that *has* a wall
clock, that is a loss of information the analysis did not choose. It has two
consequences that matter for track 2:

- Any re-drill threshold in (0, 1] day selects exactly the same rows, so a sweep
  over it cannot move. Three of the nine adversarial re-runs in
  ``tracks/forgetting_curves/challenge.py`` were vacuous for this reason.
- Where the day boundary falls is a convention. Indexed on UTC midnight, the
  bundled export's boundary lands in the middle of this learner's study
  sessions, so a re-drill a few minutes either side of it is counted as a
  one-day retention test, and a genuine next-day review inside one UTC day is
  discarded as a re-drill. The raw-export adapter now starts study days at the
  learner's inferred rollover hour, which removes those misfiled rows on this
  export; it cannot remove the first consequence, because it is still a day
  index.

This module restores sub-day resolution where the source has a clock and keeps
the day-derived value where it does not. It deliberately does not change the
canonical ``elapsed_days`` produced by the adapters, which every other track
uses and which stays at day resolution, so the clock-resolved figures are
offered as a re-run beside the day-resolution ones rather than silently
replacing them.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from .schema import CapabilityError, ReviewSet, epoch_seconds

SECONDS_PER_DAY = 86_400.0


def _ordered(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.sort_values(["learner_id", "item_id", "review_index"],
                             kind="mergesort")


def clock_elapsed_days(frame: pd.DataFrame) -> tuple[pd.Series, dict]:
    """Elapsed days between consecutive reviews of an item, from the clock.

    Returns the series (aligned to ``frame.index``) and a dict of counts saying
    how many rows used the clock and why any did not. Reviews are taken in
    ``review_index`` order, which is the order every track already uses, so the
    first review of an item stays NaN and nothing is reordered.

    A row falls back to the day-derived ``elapsed_days`` when either timestamp
    is missing, or when the clock says the review happened *before* the
    previous one. The second case means the source's review order and its clock
    disagree; a negative interval is not a measurement, and it is counted rather
    than silently clipped.
    """
    f = _ordered(frame)
    t = pd.Series(np.nan, index=f.index, dtype="float64")
    has_clock = f["wall_clock_utc"].notna().to_numpy()
    if has_clock.any():
        t.loc[has_clock] = epoch_seconds(f.loc[has_clock, "wall_clock_utc"])
    gap = t.groupby([f["learner_id"], f["item_id"]], sort=False).diff()
    gap = gap / SECONDS_PER_DAY

    day = f["elapsed_days"].astype("float64")
    first = f["review_index"].to_numpy() == 1
    missing = gap.isna().to_numpy() & ~first
    conflict = (gap < 0).to_numpy()
    use_day = missing | conflict
    out = gap.where(~use_day, day)
    out[first] = np.nan

    counts = {
        "rows": int(len(f)),
        "intervals": int((~first).sum()),
        "from_clock": int((~first & ~use_day).sum()),
        "fallback_no_clock": int(missing.sum()),
        "fallback_order_conflict": int(conflict.sum()),
    }
    return out.reindex(frame.index), counts


def with_clock_intervals(rs: ReviewSet) -> ReviewSet:
    """A copy of ``rs`` whose ``elapsed_days`` comes from the wall clock.

    Refuses a source that declares no wall clock, because then every row would
    fall back to the day index and the result would be the input relabelled.
    """
    if not rs.capabilities.wall_clock:
        raise CapabilityError(
            f"dataset {rs.capabilities.name!r} does not support: wall_clock. "
            "Clock-resolved intervals need real timestamps; the day index is "
            "all this source has."
        )
    frame = rs.frame.copy()
    elapsed, counts = clock_elapsed_days(frame)
    frame["elapsed_days"] = elapsed
    notes = list(rs.notes) + [
        "elapsed_days recomputed from wall_clock_utc: "
        f"{counts['from_clock']:,} of {counts['intervals']:,} intervals from the "
        f"clock, {counts['fallback_no_clock']:,} fell back for a missing "
        f"timestamp, {counts['fallback_order_conflict']:,} for an order conflict"
    ]
    return ReviewSet(
        frame=frame,
        capabilities=replace(rs.capabilities),
        license=rs.license,
        synthetic=rs.synthetic,
        notes=notes,
        truth=dict(rs.truth),
    )


def shift_day_boundary(rs: ReviewSet, utc_offset_hours: float) -> ReviewSet:
    """Recompute day-resolution ``elapsed_days`` with a different day boundary.

    The day index is taken as local calendar days for a learner at
    ``UTC + utc_offset_hours``, so ``0`` puts the boundary at UTC midnight
    (the raw-export adapter's ``rollover_hour_utc=0``) and ``-4`` puts it at
    midnight in UTC-4. A study day starting at ``h``:00 UTC, which is what the
    adapter's ``rollover_hour_utc=h`` produces, is ``-h``. Anki's own default
    rollover of 4 a.m. local is ``local_offset - 4``.

    The point is not to find the right boundary. It is to measure how much a
    day-resolution result moves when an arbitrary convention moves, which is a
    question a clock-resolved result does not have to answer.
    """
    if not rs.capabilities.wall_clock:
        raise CapabilityError(
            f"dataset {rs.capabilities.name!r} does not support: wall_clock. "
            "Without timestamps the day boundary cannot be moved."
        )
    frame = rs.frame.copy()
    f = _ordered(frame)
    secs = epoch_seconds(f["wall_clock_utc"]) + utc_offset_hours * 3600.0
    day = pd.Series(np.floor(secs / SECONDS_PER_DAY), index=f.index)
    elapsed = day.groupby([f["learner_id"], f["item_id"]], sort=False).diff()
    frame["elapsed_days"] = elapsed.reindex(frame.index)
    return ReviewSet(
        frame=frame,
        capabilities=replace(rs.capabilities),
        license=rs.license,
        synthetic=rs.synthetic,
        notes=list(rs.notes)
        + [f"day boundary moved to local midnight at UTC{utc_offset_hours:+g}h"],
        truth=dict(rs.truth),
    )
