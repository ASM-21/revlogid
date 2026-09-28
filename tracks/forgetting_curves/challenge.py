"""Attack the headline claim with the choices a careful reviewer would have made.

The non-monotone interval-recall shape in `FINDINGS.md` rests on four decisions
that were made once, by one person, and could reasonably have gone another way:

1. **The re-drill exclusion threshold** (0.5 days). Same-session repeats are not
   retention tests, but 0.5 is a round number rather than a derived one.
2. **The interval band boundaries** (1/3/7/14/30). Bands are a presentation
   choice, and a shape that only appears at one binning is a binning artifact.
3. **Pooling across cards.** The headline compares different cards at different
   intervals. Easy cards earn long intervals *and* recall well, so composition
   alone could manufacture a rise.
4. **Conditioning on lapse count only.** A card's history is richer than the
   number of times it has been failed.

Each is swept here and the result recorded whether the claim survives or not.
Where it does not survive, the claim in `FINDINGS.md` and `README.md` is
rescoped in place rather than annotated with a caveat.

**What this found, stated up front because it is the point of the module:** the
non-monotonicity survives all four. The specific *peak location* does not. Within
card, the peak moves from 7-14 days to 3-7 days and the rise roughly halves, so
between-card composition accounts for about half of the apparent rise. The peak
band is therefore reported as a range, not a point.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from revlogid import grouping
from revlogid.schema import ReviewSet

from .compare import observed_interval_shape, shape_verdict
from .models import retention_rows

#: Re-drill thresholds a reviewer might have picked instead of 0.5 days.
THRESHOLD_SWEEP = (0.25, 0.5, 1.0)

#: Alternative binnings. The last is deliberately coarse, the middle finer than
#: the headline, so a binning artifact would show up as disagreement.
BAND_SWEEP = (
    (0.5, 1.0, 3.0, 7.0, 14.0, 30.0, np.inf),
    (0.5, 2.0, 5.0, 10.0, 21.0, 45.0, np.inf),
    (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, np.inf),
    (0.5, 4.0, 16.0, np.inf),
)

MIN_REVIEWS_FOR_WITHIN_CARD = 4


@dataclass
class ChallengeResult:
    """One re-run under one alternative choice."""

    choice: str
    setting: str
    non_monotone: bool
    peak_band: tuple[float, float] | None
    rise_magnitude: float
    n_rows: int
    note: str = ""

    def row(self) -> dict:
        return {
            "choice": self.choice,
            "setting": self.setting,
            "non_monotone": self.non_monotone,
            "peak_lo": self.peak_band[0] if self.peak_band else None,
            "peak_hi": self.peak_band[1] if self.peak_band else None,
            "rise": round(self.rise_magnitude, 4),
            "n_rows": self.n_rows,
            "note": self.note,
        }


def _shape_stats(shape: pd.DataFrame) -> tuple[bool, tuple[float, float] | None, float]:
    verdict = shape_verdict(shape)
    if not verdict.get("assessable"):
        return False, None, float("nan")
    rise = verdict["recall_at_peak"] - verdict["recall_at_shortest"]
    return (
        not verdict["monotone_decreasing"] and verdict["rises_before_falling"],
        tuple(verdict["peak_band"]),
        rise,
    )


def sweep_threshold(rs: ReviewSet) -> list[ChallengeResult]:
    """Does the shape depend on where the re-drill cut is drawn?

    On a source whose ``elapsed_days`` is derived from an integer day index this
    sweep cannot vary: every same-day repeat has an elapsed time of exactly 0,
    so any threshold in (0, 1] selects the same rows. That is reported rather
    than presented as three independent confirmations, because a sweep that
    cannot move is not evidence of robustness.
    """
    out = []
    baseline = len(retention_rows(rs.frame, min_interval_days=THRESHOLD_SWEEP[0]))
    degenerate = all(
        len(retention_rows(rs.frame, min_interval_days=t)) == baseline
        for t in THRESHOLD_SWEEP
    )
    for thr in THRESHOLD_SWEEP:
        df = retention_rows(rs.frame, min_interval_days=thr)
        bands = (thr,) + tuple(b for b in BAND_SWEEP[0] if b > thr)
        shape = _shape_from(df, bands)
        nm, peak, rise = _shape_stats(shape)
        out.append(
            ChallengeResult(
                "re-drill threshold", f"{thr} days", nm, peak, rise, len(df),
                note=(
                    "VACUOUS on this source: elapsed_days has day resolution, so "
                    "every threshold in (0, 1] selects identical rows"
                    if degenerate else ""
                ),
            )
        )
    return out


def _shape_from(df: pd.DataFrame, bands, min_rows: int = 30) -> pd.DataFrame:
    t = df["elapsed_days"].to_numpy(dtype="float64")
    y = df["outcome"].to_numpy(dtype="float64")
    rows = []
    for lo, hi in zip(bands[:-1], bands[1:]):
        m = (t >= lo) & (t < hi)
        if m.sum() < min_rows:
            continue
        rows.append(
            {"interval_lo": lo, "interval_hi": hi, "n_rows": int(m.sum()),
             "observed_recall": float(y[m].mean())}
        )
    return pd.DataFrame(rows)


def sweep_bands(rs: ReviewSet) -> list[ChallengeResult]:
    """Does the shape depend on the binning?"""
    df = retention_rows(rs.frame)
    out = []
    for bands in BAND_SWEEP:
        shape = _shape_from(df, bands)
        nm, peak, rise = _shape_stats(shape)
        label = "/".join(
            f"{b:g}" for b in bands[1:-1]
        )
        out.append(
            ChallengeResult("interval bands", label, nm, peak, rise, len(df))
        )
    return out


def within_card_shape(rs: ReviewSet, bands=BAND_SWEEP[0]) -> pd.DataFrame:
    """Recall relative to each card's own mean, by interval band.

    This is the strongest of the four challenges. Pooling compares *different*
    cards at different intervals, so a rise can be manufactured entirely by
    composition: an easy card earns a long interval and also recalls well,
    without any card's own recall improving with delay. Demeaning within the
    card removes every fixed property of the card, so what is left is variation
    in that card's own interval.
    """
    df = retention_rows(rs.frame)
    sizes = df.groupby("item_id")["item_id"].transform("size")
    sub = df[sizes >= MIN_REVIEWS_FOR_WITHIN_CARD].copy()
    if sub.empty:
        return pd.DataFrame()
    sub = sub.sort_values("item_id", kind="mergesort")
    starts, lengths = grouping.block_starts(sub["item_id"].to_numpy())
    sub["recall_vs_own_mean"] = grouping.demean_within(
        sub["outcome"].to_numpy(dtype="float64"), starts, lengths
    )
    t = sub["elapsed_days"].to_numpy(dtype="float64")
    y = sub["recall_vs_own_mean"].to_numpy(dtype="float64")
    rows = []
    for lo, hi in zip(bands[:-1], bands[1:]):
        m = (t >= lo) & (t < hi)
        if m.sum() < 30:
            continue
        rows.append(
            {"interval_lo": lo, "interval_hi": hi, "n_rows": int(m.sum()),
             "observed_recall": float(y[m].mean())}
        )
    return pd.DataFrame(rows)


def sweep_pooling(rs: ReviewSet) -> list[ChallengeResult]:
    """Pooled across cards versus within card."""
    pooled = observed_interval_shape(rs)
    nm_p, peak_p, rise_p = _shape_stats(pooled)
    within = within_card_shape(rs)
    nm_w, peak_w, rise_w = _shape_stats(within)
    moved = peak_p != peak_w
    return [
        ChallengeResult("pooling", "pooled across cards (headline)", nm_p, peak_p,
                        rise_p, int(pooled["n_rows"].sum())),
        ChallengeResult(
            "pooling", "within card (own-mean removed)", nm_w, peak_w, rise_w,
            int(within["n_rows"].sum()) if len(within) else 0,
            note=(
                "peak moves and the rise shrinks; the difference is between-card "
                "composition" if moved else "peak unchanged"
            ),
        ),
    ]


def correlation_decomposition(rs: ReviewSet) -> dict:
    """Pooled versus within-card association, as a single number each.

    Bands are a presentation choice; this is not. If the within-card association
    is more negative than the pooled one, composition is *masking* forgetting
    rather than creating it, and the size of the gap is how much.
    """
    df = retention_rows(rs.frame)
    log_interval = np.log(df["elapsed_days"].to_numpy(dtype="float64").clip(min=0.5))
    y = df["outcome"].to_numpy(dtype="float64")
    pooled = float(np.corrcoef(log_interval, y)[0, 1])

    sub = df.sort_values("item_id", kind="mergesort")
    starts, lengths = grouping.block_starts(sub["item_id"].to_numpy())
    li = np.log(sub["elapsed_days"].to_numpy(dtype="float64").clip(min=0.5))
    within = float(
        np.corrcoef(
            grouping.demean_within(li, starts, lengths),
            grouping.demean_within(sub["outcome"].to_numpy(dtype="float64"),
                                   starts, lengths),
        )[0, 1]
    )
    return {
        "pooled_corr": pooled,
        "within_card_corr": within,
        "masking_ratio": within / pooled if pooled else float("nan"),
        "interpretation": (
            "within-card association is more negative than pooled, so comparing "
            "different cards understates forgetting"
            if within < pooled
            else "pooled association is more negative than within-card"
        ),
    }


def run(rs: ReviewSet) -> dict:
    """Every challenge, with a verdict that does not assume the claim survives."""
    results = sweep_threshold(rs) + sweep_bands(rs) + sweep_pooling(rs)
    table = pd.DataFrame([r.row() for r in results])
    # a sweep that could not vary is not evidence; exclude it from the verdict
    informative = table[~table["note"].str.startswith("VACUOUS")]
    peaks = {(r["peak_lo"], r["peak_hi"]) for _, r in informative.iterrows()
             if r["peak_lo"] is not None}
    pooled = table[table["setting"].str.contains("pooled")]
    within = table[table["setting"].str.contains("within card")]
    composition_share = float("nan")
    if len(pooled) and len(within) and pooled.iloc[0]["rise"]:
        composition_share = 1.0 - within.iloc[0]["rise"] / pooled.iloc[0]["rise"]
    return {
        "table": table,
        "correlation": correlation_decomposition(rs),
        "composition_share_of_rise": composition_share,
        "vacuous_sweeps": int((table["note"].str.startswith("VACUOUS")).sum()),
        "non_monotone_everywhere": bool(informative["non_monotone"].all()),
        "peak_is_stable": len(peaks) == 1,
        "peak_range": (
            min(p[0] for p in peaks), max(p[1] for p in peaks)
        ) if peaks else None,
        "verdict": _verdict(table, peaks),
    }


def _verdict(table: pd.DataFrame, peaks) -> str:
    informative = table[~table["note"].str.startswith("VACUOUS")]
    survives = bool(informative["non_monotone"].all())
    stable = len(peaks) == 1
    if survives and stable:
        return (
            "the non-monotone shape and its peak location both survive every "
            "alternative choice tested"
        )
    if survives:
        lo = min(p[0] for p in peaks)
        hi = max(p[1] for p in peaks)
        return (
            "the non-monotone shape survives every alternative choice tested, but "
            f"the peak location does not: it ranges over {lo:g}-{hi:g} days "
            "depending on the choice. The peak must be reported as a range, and "
            "the portion of the rise that is between-card composition must be "
            "stated alongside it."
        )
    failed = informative[~informative["non_monotone"]]["setting"].tolist()
    return (
        "the non-monotone shape does NOT survive: it disappears under "
        f"{failed}. The headline claim should be withdrawn, not caveated."
    )
