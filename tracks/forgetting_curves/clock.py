"""Track 2c: re-run the headline with intervals measured on the wall clock.

``challenge.py`` attacks the headline with choices a reviewer might have made
differently, and reported that three of its nine re-runs could not vary on the
bundled export: ``elapsed_days`` had day resolution, so every re-drill threshold
in (0, 1] selected the same rows. This module removes that limitation and asks
what the headline looks like once it is gone.

Four questions, each answered whether or not the answer helps the headline:

1. **Which rows change class?** A day boundary inside the learner's sessions
   misfiles reviews in both directions: re-drills that straddle it become
   one-day retention tests, and next-day reviews inside one day index are
   dropped as re-drills. :func:`reclassification` counts both and reports their
   recall, against the day index the source was loaded with and against UTC
   midnight, the convention the raw-export adapter used before it inferred the
   learner's rollover hour.
2. **Do the vacuous sweeps become informative, and does the shape survive
   them?** :func:`run` re-runs every challenge on clock-resolved intervals.
3. **How much of the day-resolution result is the day-boundary convention?**
   :func:`boundary_sweep` moves the boundary through a full day and records how
   far each headline figure moves. A clock-resolved figure has no boundary.
4. **Is the rise distinguishable from sampling noise among cards?**
   :func:`card_bootstrap` resamples whole cards, the unit the composition
   argument is about. It is a within-learner bootstrap and says nothing about
   other learners.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from revlogid import grouping
from revlogid.clock import shift_day_boundary, with_clock_intervals
from revlogid.schema import ReviewSet

from .challenge import (
    MIN_REVIEWS_FOR_WITHIN_CARD,
    THRESHOLD_SWEEP,
    run as run_challenge,
)
from .compare import SHAPE_BANDS
from .models import MIN_RETENTION_INTERVAL_DAYS, retention_rows

#: Day boundaries tried, as UTC offsets in hours. A full day in two-hour steps:
#: every placement of the boundary that a learner's time zone or an app's
#: rollover hour could produce.
BOUNDARY_OFFSETS = tuple(range(-12, 13, 2))

MIN_ROWS_PER_BAND = 30

_ROLLOVER_NOTE = re.compile(r"study days start at (\d{1,2}):00 UTC")


def day_boundary_hour_utc(rs: ReviewSet) -> int | None:
    """The UTC hour the source's study days start at, as its adapter noted it.

    The raw-export adapter records the boundary it used, inferred or explicit,
    in ``rs.notes``. A source that records none, or records more than one (a
    concatenation of learners with different boundaries), returns ``None``.
    """
    hours = {
        int(m.group(1))
        for note in rs.notes
        if (m := _ROLLOVER_NOTE.search(note))
    }
    return hours.pop() if len(hours) == 1 else None


def reclassification(
    rs: ReviewSet, threshold: float = MIN_RETENTION_INTERVAL_DAYS
) -> dict:
    """Rows whose retention-test status differs between the two resolutions."""
    clock_rs = with_clock_intervals(rs)
    day = rs.frame
    clk = clock_rs.frame.reindex(day.index)
    later = day["review_index"].to_numpy() > 1
    d = day["elapsed_days"].to_numpy(dtype="float64")
    c = clk["elapsed_days"].to_numpy(dtype="float64")
    y = day["outcome"].to_numpy(dtype="float64")

    kept_day = later & (d >= threshold)
    kept_clock = later & (c >= threshold)
    false_tests = kept_day & ~kept_clock      # day says test, clock says re-drill
    lost_tests = ~kept_day & kept_clock       # day says re-drill, clock says test

    def _recall(mask):
        return float(y[mask].mean()) if mask.any() else float("nan")

    return {
        "threshold_days": threshold,
        "retention_rows_day": int(kept_day.sum()),
        "retention_rows_clock": int(kept_clock.sum()),
        "redrills_counted_as_tests": int(false_tests.sum()),
        "redrills_counted_as_tests_recall": _recall(false_tests),
        "redrills_counted_as_tests_median_hours": (
            float(np.median(c[false_tests]) * 24.0) if false_tests.any()
            else float("nan")
        ),
        "tests_discarded_as_redrills": int(lost_tests.sum()),
        "tests_discarded_as_redrills_recall": _recall(lost_tests),
        "tests_discarded_as_redrills_median_hours": (
            float(np.median(c[lost_tests]) * 24.0) if lost_tests.any()
            else float("nan")
        ),
    }


def _headline(out: dict) -> dict:
    table = out["table"]
    pooled = table[table["setting"].str.contains("pooled")].iloc[0]
    within = table[table["setting"].str.contains("within card")].iloc[0]
    return {
        "retention_rows": int(pooled["n_rows"]),
        "pooled_rise": float(pooled["rise"]),
        "within_rise": float(within["rise"]),
        "composition_share": float(out["composition_share_of_rise"]),
        "masking_ratio": float(out["correlation"]["masking_ratio"]),
        "peak_lo": out["peak_range"][0] if out["peak_range"] else float("nan"),
        "peak_hi": out["peak_range"][1] if out["peak_range"] else float("nan"),
        "vacuous_sweeps": int(out["vacuous_sweeps"]),
        "non_monotone_everywhere": bool(out["non_monotone_everywhere"]),
    }


def boundary_sweep(rs: ReviewSet, offsets=BOUNDARY_OFFSETS) -> pd.DataFrame:
    """Every day-resolution headline figure under every day-boundary placement."""
    rows = []
    for off in offsets:
        h = _headline(run_challenge(shift_day_boundary(rs, off)))
        rows.append({"utc_offset_hours": off, **h})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# card-clustered bootstrap
# --------------------------------------------------------------------------


def _band_index(t: np.ndarray, bands) -> np.ndarray:
    idx = np.searchsorted(np.asarray(bands, dtype="float64"), t, side="right") - 1
    idx[(t < bands[0]) | (idx >= len(bands) - 1)] = -1
    return idx


def _card_band_sums(df: pd.DataFrame, bands, value: str):
    """(cards x bands) matrices of row counts and value sums."""
    cards, card_code = np.unique(df["item_id"].to_numpy(), return_inverse=True)
    band = _band_index(df["elapsed_days"].to_numpy(dtype="float64"), bands)
    ok = band >= 0
    k = len(bands) - 1
    n = np.zeros((len(cards), k))
    s = np.zeros((len(cards), k))
    np.add.at(n, (card_code[ok], band[ok]), 1.0)
    np.add.at(s, (card_code[ok], band[ok]), df[value].to_numpy(dtype="float64")[ok])
    return cards, n, s


def _rise(means: np.ndarray, populated: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rise (peak minus shortest band) and a non-monotone flag, per replicate.

    ``means`` is (replicates x bands); only the ``populated`` bands of the point
    estimate are used, so every replicate is scored on the same bands.
    """
    m = means[:, populated]
    peak = np.nanargmax(m, axis=1)
    rise = m[np.arange(len(m)), peak] - m[:, 0]
    non_monotone = (peak != 0) & (peak != m.shape[1] - 1)
    return rise, non_monotone


def card_bootstrap(
    rs: ReviewSet,
    n_boot: int = 1000,
    seed: int = 0,
    bands=SHAPE_BANDS,
    min_interval_days: float = MIN_RETENTION_INTERVAL_DAYS,
) -> dict:
    """Resample whole cards and recompute the pooled and within-card rise.

    Matches the definitions in ``challenge.py``: the rise is recall at the peak
    band minus recall at the shortest populated band, the within-card shape
    uses cards with at least ``MIN_REVIEWS_FOR_WITHIN_CARD`` retention reviews,
    and a band needs ``MIN_ROWS_PER_BAND`` rows in the point estimate to count.
    The peak is re-located in every replicate, as the point estimate does, so
    the interval reflects the selection of the peak band as well as the noise.
    That makes the rise non-negative by construction: a replicate whose peak is
    the shortest band scores exactly zero. ``within_rise_positive_share`` is
    therefore the direct test of "the rise survives within card", and an
    interval whose lower end is 0.0 means that test failed in more than 2.5%
    of replicates.
    """
    df = retention_rows(rs.frame, min_interval_days=min_interval_days)
    df = df.sort_values("item_id", kind="mergesort").copy()
    sizes = df.groupby("item_id")["item_id"].transform("size").to_numpy()
    starts, lengths = grouping.block_starts(df["item_id"].to_numpy())
    df["demeaned"] = grouping.demean_within(
        df["outcome"].to_numpy(dtype="float64"), starts, lengths
    )
    df["eligible"] = sizes >= MIN_REVIEWS_FOR_WITHIN_CARD
    df["demeaned_eligible"] = np.where(df["eligible"], df["demeaned"], 0.0)

    cards, n_all, s_all = _card_band_sums(df, bands, "outcome")
    _, _, s_dm = _card_band_sums(df, bands, "demeaned_eligible")
    _, n_el, _ = _card_band_sums(df[df["eligible"]], bands, "outcome")
    # _card_band_sums on the eligible subset indexes only eligible cards; map
    # them back onto the full card list so one weight vector serves both
    el_cards = np.unique(df.loc[df["eligible"], "item_id"].to_numpy())
    n_within = np.zeros_like(n_all)
    n_within[np.searchsorted(cards, el_cards)] = n_el

    pop_pooled = n_all.sum(0) >= MIN_ROWS_PER_BAND
    pop_within = n_within.sum(0) >= MIN_ROWS_PER_BAND

    def stats(w: np.ndarray):
        with np.errstate(invalid="ignore", divide="ignore"):
            pooled = (w @ s_all) / (w @ n_all)
            within = (w @ s_dm) / (w @ n_within)
        rp, nm_p = _rise(pooled, pop_pooled)
        rw, nm_w = _rise(within, pop_within)
        return rp, rw, nm_p, nm_w

    rp0, rw0, _, _ = stats(np.ones((1, len(cards))))
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(cards), np.full(len(cards), 1.0 / len(cards)),
                        size=n_boot).astype("float64")
    rp, rw, nm_p, nm_w = stats(w)
    with np.errstate(invalid="ignore", divide="ignore"):
        share = 1.0 - rw / rp

    def ci(x):
        x = x[np.isfinite(x)]
        return (float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975)))

    return {
        "min_interval_days": float(min_interval_days),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "n_cards": int(len(cards)),
        "pooled_rise": float(rp0[0]),
        "pooled_rise_ci": ci(rp),
        "within_rise": float(rw0[0]),
        "within_rise_ci": ci(rw),
        "composition_share": float(1.0 - rw0[0] / rp0[0]) if rp0[0] else float("nan"),
        "composition_share_ci": ci(share),
        "pooled_non_monotone_share": float(nm_p.mean()),
        "within_non_monotone_share": float(nm_w.mean()),
        "within_rise_positive_share": float((rw > 0).mean()),
    }


def composition_by_threshold(
    rs: ReviewSet, thresholds=THRESHOLD_SWEEP, n_boot: int = 1000, seed: int = 0
) -> pd.DataFrame:
    """Composition share and its card-bootstrap interval at each re-drill cut.

    Only meaningful on clock-resolved intervals: at day resolution every cut in
    (0, 1] selects the same rows. Bands start at the cut, as in
    ``challenge.sweep_threshold``, so the shortest band is always the shortest
    interval the cut admits.
    """
    rows = []
    for thr in thresholds:
        bands = (thr,) + tuple(b for b in SHAPE_BANDS if b > thr)
        b = card_bootstrap(rs, n_boot=n_boot, seed=seed, bands=bands,
                           min_interval_days=thr)
        rows.append({
            "threshold_hours": thr * 24.0,
            "pooled_rise": b["pooled_rise"],
            "within_rise": b["within_rise"],
            "within_rise_ci_lo": b["within_rise_ci"][0],
            "within_rise_positive_share": b["within_rise_positive_share"],
            "composition_share": b["composition_share"],
            "share_ci_lo": b["composition_share_ci"][0],
            "share_ci_hi": b["composition_share_ci"][1],
        })
    return pd.DataFrame(rows)


def run(
    rs: ReviewSet,
    n_boot: int = 1000,
    seed: int = 0,
    offsets=BOUNDARY_OFFSETS,
) -> dict:
    """Every comparison, with a verdict that does not assume the headline holds."""
    clock_rs = with_clock_intervals(rs)
    day_out = run_challenge(rs)
    clock_out = run_challenge(clock_rs)
    sweep = boundary_sweep(rs, offsets)
    boot_clock = card_bootstrap(clock_rs, n_boot=n_boot, seed=seed)
    boot_day = card_bootstrap(rs, n_boot=n_boot, seed=seed)
    by_thr = composition_by_threshold(clock_rs, n_boot=n_boot, seed=seed)
    day_h = _headline(day_out)
    clock_h = _headline(clock_out)
    result = {
        "day": day_h,
        "clock": clock_h,
        "day_table": day_out["table"],
        "clock_table": clock_out["table"],
        "day_boundary_hour_utc": day_boundary_hour_utc(rs),
        "reclassification": reclassification(rs),
        # the convention the adapter used before it inferred the rollover hour
        "reclassification_utc_midnight": reclassification(
            shift_day_boundary(rs, 0)
        ),
        "boundary_sweep": sweep,
        "composition_range_day": (
            float(sweep["composition_share"].min()),
            float(sweep["composition_share"].max()),
        ),
        "masking_range_day": (
            float(sweep["masking_ratio"].min()),
            float(sweep["masking_ratio"].max()),
        ),
        "bootstrap_clock": boot_clock,
        "bootstrap_day": boot_day,
        "composition_by_threshold": by_thr,
        "composition_range_clock_thresholds": (
            float(by_thr["composition_share"].min()),
            float(by_thr["composition_share"].max()),
        ),
    }
    result["verdict"] = _verdict(result)
    return result


def _pct(x: float) -> str:
    return "n/a" if not np.isfinite(x) else f"{x:.0%}"


def _verdict(r: dict) -> str:
    clock = r["clock"]
    lo, hi = r["composition_range_day"]
    boot = r["bootstrap_clock"]
    parts = []
    if clock["vacuous_sweeps"] == 0 and clock["non_monotone_everywhere"]:
        parts.append(
            "with clock-resolved intervals no sweep is vacuous and the "
            "non-monotone shape survives every one of them"
        )
    elif clock["vacuous_sweeps"]:
        parts.append(
            f"{clock['vacuous_sweeps']} sweep(s) remain vacuous even on the clock"
        )
    else:
        parts.append(
            "with clock-resolved intervals the non-monotone shape does NOT "
            "survive every sweep; the headline shape should be rescoped"
        )
    if not (lo <= clock["composition_share"] <= hi):
        parts.append(
            f"the composition share moves from {_pct(r['day']['composition_share'])} "
            f"to {_pct(clock['composition_share'])}, outside the "
            f"{_pct(lo)}-{_pct(hi)} that day resolution produces under any day "
            "boundary, so the day-resolution figure should not be quoted alone"
        )
    else:
        parts.append(
            f"the clock-resolved composition share ({_pct(clock['composition_share'])}) "
            f"lies inside the day-boundary range ({_pct(lo)}-{_pct(hi)})"
        )
    tlo, thi = r["composition_range_clock_thresholds"]
    slo, shi = boot["composition_share_ci"]
    parts.append(
        f"even on the clock the share ranges over {_pct(tlo)}-{_pct(thi)} across "
        f"re-drill cuts and its card-bootstrap interval at the default cut is "
        f"{_pct(slo)}-{_pct(shi)}, so it is a substantial share of the rise but not a "
        "well-determined one"
    )
    wlo, whi = boot["within_rise_ci"]
    if boot["within_rise_positive_share"] >= 0.975:
        parts.append(
            "the within-card rise is above zero across the card-clustered "
            f"bootstrap (95% interval {wlo:.3f} to {whi:.3f})"
        )
    else:
        parts.append(
            "the within-card rise is NOT distinguishable from zero across the "
            f"card-clustered bootstrap (95% interval {wlo:.3f} to {whi:.3f}), so "
            "within one card the shape may be flat-then-falling rather than "
            "rising"
        )
    by_thr = r["composition_by_threshold"]
    weak = by_thr[by_thr["within_rise_positive_share"] < 0.975]
    if len(weak):
        cuts = ", ".join(f"{h:g}" for h in weak["threshold_hours"])
        parts.append(
            f"at a re-drill cut of {cuts} hours the within-card rise is zero in "
            "more than 2.5% of card resamples, so the within-card rise is not "
            "robust to the cut"
        )
    return "; ".join(parts) + "."
