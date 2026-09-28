"""Validation of a canonical review log.

Checks are split into ``errors`` (the frame is not usable) and ``warnings``
(usable but a track should say something about it in its caveats).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .schema import OUTCOME_KINDS, ReviewSet


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    def raise_if_invalid(self) -> "ValidationReport":
        if self.errors:
            raise ValueError("invalid review log:\n  - " + "\n  - ".join(self.errors))
        return self

    def __str__(self) -> str:
        lines = [f"validation: {'PASS' if self.ok else 'FAIL'}"]
        for k, v in self.stats.items():
            lines.append(f"  {k}: {v}")
        for e in self.errors:
            lines.append(f"  ERROR   {e}")
        for w in self.warnings:
            lines.append(f"  WARNING {w}")
        return "\n".join(lines)


def validate(rs: ReviewSet) -> ValidationReport:
    df = rs.frame
    rep = ValidationReport()

    if df.empty:
        rep.errors.append("review log is empty")
        return rep

    rep.stats = {
        "reviews": len(df),
        "learners": rs.n_learners,
        "items": rs.n_items,
        "outcome_kind": sorted(set(df["outcome_kind"].dropna())),
        "mean_outcome": round(float(df["outcome"].mean()), 4),
        "observation_days": rs.capabilities.observation_days,
        "synthetic": rs.synthetic,
    }

    kinds = set(df["outcome_kind"].dropna().unique())
    if not kinds <= OUTCOME_KINDS:
        rep.errors.append(f"unknown outcome_kind values: {sorted(kinds - OUTCOME_KINDS)}")
    if len(kinds) > 1:
        rep.errors.append(
            f"mixed outcome_kind in one review set: {sorted(kinds)}; "
            "binary and session-proportion outcomes are not poolable"
        )

    out = df["outcome"].to_numpy(dtype="float64")
    if np.isnan(out).any():
        rep.errors.append("outcome contains nulls")
    elif (out < 0).any() or (out > 1).any():
        rep.errors.append("outcome outside [0, 1]")
    if "binary" in kinds and not np.isin(out[~np.isnan(out)], (0.0, 1.0)).all():
        rep.errors.append("outcome_kind is 'binary' but outcome is not all 0/1")
    if (df["trials"] < 1).any():
        rep.errors.append("trials must be >= 1")
    if "binary" in kinds and not (df["trials"] == 1).all():
        rep.errors.append("outcome_kind is 'binary' but trials != 1")
    if rs.capabilities.binary_outcome and "session_proportion" in kinds:
        rep.errors.append(
            "capabilities declare binary_outcome but the frame carries proportions"
        )

    if (df["day_offset"] < 0).any():
        rep.errors.append("negative day_offset")

    elapsed = df["elapsed_days"].to_numpy(dtype="float64")
    neg = np.nansum(elapsed < 0)
    if neg:
        rep.errors.append(f"{neg} rows with negative elapsed_days")

    first = df["review_index"] == 1
    if rs.capabilities.left_truncated:
        rep.warnings.append(
            "source is left-truncated: review_index 1 is the first review inside the "
            "window, not the first exposure; do not read it as initial learning"
        )
    elif not df.loc[first, "elapsed_days"].isna().all():
        rep.errors.append("first review of an item must have NaN elapsed_days")
    if df.loc[~first, "elapsed_days"].isna().any():
        rep.errors.append("non-first reviews must have a defined elapsed_days")

    idx_ok = (
        df.sort_values(["learner_id", "item_id", "day_offset"], kind="mergesort")
        .groupby(["learner_id", "item_id"])["review_index"]
        .apply(lambda s: s.tolist() == list(range(1, len(s) + 1)))
    )
    if not bool(idx_ok.all()):
        rep.errors.append("review_index is not 1..n within every (learner, item)")

    span = int(df["day_offset"].max() - df["day_offset"].min()) + 1
    if span > rs.capabilities.observation_days:
        rep.errors.append(
            f"day_offset spans {span}d but capabilities declare "
            f"{rs.capabilities.observation_days}d"
        )

    if rs.capabilities.wall_clock and df["wall_clock_utc"].isna().any():
        rep.errors.append("wall_clock capability declared but wall_clock_utc has NaT")
    if rs.capabilities.item_text and df["item_text"].isna().all():
        rep.errors.append("item_text capability declared but item_text is all null")
    if rs.capabilities.response_latency and df["latency_ms"].isna().all():
        rep.errors.append("response_latency declared but latency_ms is all null")
    if rs.capabilities.graded_response and df["rating"].isna().all():
        rep.errors.append("graded_response declared but rating is all null")

    if rs.license.upper() == "UNKNOWN" and not rs.synthetic:
        rep.warnings.append("observed data with UNKNOWN licence; resolve before publishing")

    per_learner = df.groupby("learner_id").size()
    thin = int((per_learner < 10).sum())
    if thin:
        rep.warnings.append(
            f"{thin} learners have fewer than 10 reviews; they carry almost no "
            "signal and will dominate learner-level variance if left in"
        )

    singles = int((df.groupby(["learner_id", "item_id"]).size() == 1).sum())
    if singles:
        rep.warnings.append(
            f"{singles} learner-item pairs have a single review, so they contribute "
            "no interval information to a forgetting-curve fit"
        )

    dupes = int(df.duplicated(["learner_id", "item_id", "day_offset"]).sum())
    if dupes:
        rep.warnings.append(
            f"{dupes} rows share a (learner, item, day); same-day repeats are not "
            "independent observations"
        )

    return rep
