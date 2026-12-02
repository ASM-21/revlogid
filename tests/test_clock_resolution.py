"""Track 2c: intervals measured on the wall clock rather than a day index.

Two kinds of test. The planted ones build tiny logs whose true gaps are known
and check that the clock path recovers them, that it falls back where it must,
and that it refuses a source with no clock. The real-data ones pin what the
re-run found on the bundled export, so a change that moves a quoted number
fails here before it reaches the prose.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from revlogid import synth
from revlogid.adapters import anki_export
from revlogid.clock import (
    clock_elapsed_days,
    shift_day_boundary,
    with_clock_intervals,
)
from revlogid.schema import CapabilityError
from revlogid.validate import validate
from tracks.forgetting_curves import clock as track2c
from tracks.forgetting_curves.clock_run import md_table

FIXTURE = Path(__file__).resolve().parents[1] / "data" / "anki_export_josh.csv"
needs_fixture = pytest.mark.skipif(
    not FIXTURE.exists(), reason="real export fixture not present; see docs/DATA.md"
)


def _export(rows, rollover_hour_utc="auto"):
    """A raw export from (card, rating, iso time) triples."""
    return anki_export.from_raw(
        pd.DataFrame(
            {
                "card_id": [r[0] for r in rows],
                "review_rating": [r[1] for r in rows],
                "review_time": [r[2] for r in rows],
                "review_duration": [5000] * len(rows),
            }
        ),
        rollover_hour_utc=rollover_hour_utc,
    )


# --------------------------------------------------------------------------
# planted
# --------------------------------------------------------------------------


@pytest.fixture
def straddle():
    """Card 1: a 20-minute re-drill across UTC midnight, then 30 hours later.
    Card 2: two reviews 16 hours apart inside one UTC day.

    Indexed on UTC midnight explicitly: the planted misfiles are the ones that
    boundary makes, whatever the adapter would infer from five reviews.
    """
    return _export([
        (1, 1, "2024-01-01T23:50:00+00:00"),
        (1, 3, "2024-01-02T00:10:00+00:00"),
        (1, 3, "2024-01-03T06:10:00+00:00"),
        (2, 3, "2024-01-05T01:00:00+00:00"),
        (2, 3, "2024-01-05T17:00:00+00:00"),
    ], rollover_hour_utc=0)


def _by_card(rs):
    f = rs.frame.sort_values(["item_id", "review_index"])
    return {k: g["elapsed_days"].tolist() for k, g in f.groupby("item_id")}


def test_day_index_misfiles_both_directions(straddle):
    day = _by_card(straddle)
    assert day[0][1] == 1.0   # 20 minutes, counted as a day
    assert day[1][1] == 0.0   # 16 hours, counted as a re-drill


def test_clock_recovers_the_true_gaps(straddle):
    got = _by_card(with_clock_intervals(straddle))
    assert np.isnan(got[0][0]) and np.isnan(got[1][0])
    assert got[0][1] == pytest.approx(20 / 1440)
    assert got[0][2] == pytest.approx(30 / 24)
    assert got[1][1] == pytest.approx(16 / 24)


def test_clock_intervals_still_validate(straddle):
    assert validate(with_clock_intervals(straddle)).ok


def test_missing_timestamp_falls_back_to_the_day_index(straddle):
    frame = straddle.frame.copy()
    target = frame.index[(frame["item_id"] == 1) & (frame["review_index"] == 2)][0]
    frame.loc[target, "wall_clock_utc"] = pd.NaT
    elapsed, counts = clock_elapsed_days(frame)
    assert counts["fallback_no_clock"] == 1
    assert elapsed[target] == frame.loc[target, "elapsed_days"]


def test_an_order_conflict_is_counted_not_clipped(straddle):
    frame = straddle.frame.copy()
    later = frame.index[(frame["item_id"] == 0) & (frame["review_index"] == 3)][0]
    frame.loc[later, "wall_clock_utc"] = pd.Timestamp("2023-12-01", tz="UTC")
    elapsed, counts = clock_elapsed_days(frame)
    assert counts["fallback_order_conflict"] >= 1
    assert (elapsed.dropna() >= 0).all()


def test_a_source_without_a_clock_is_refused():
    rs = synth.generate(n_learners=2, n_items=5, days=30, seed=0, wall_clock=False)
    with pytest.raises(CapabilityError, match="wall_clock"):
        with_clock_intervals(rs)
    with pytest.raises(CapabilityError, match="wall_clock"):
        shift_day_boundary(rs, -4)


def test_moving_the_day_boundary_moves_day_resolution(straddle):
    # at UTC-1 the 23:50/00:10 pair falls in one local day
    shifted = _by_card(shift_day_boundary(straddle, -1))
    assert shifted[0][1] == 0.0


def test_bootstrap_on_a_planted_flat_shape_finds_no_rise():
    """Recall independent of interval: the rise should be near zero."""
    rng = np.random.default_rng(3)
    rows, t0 = [], pd.Timestamp("2024-01-01", tz="UTC")
    for card in range(300):
        t = t0 + pd.Timedelta(hours=float(rng.uniform(0, 24)))
        for _ in range(8):
            rows.append((card, 3 if rng.random() < 0.8 else 1, t.isoformat()))
            t = t + pd.Timedelta(days=float(rng.choice([1.5, 4, 9, 20, 40])))
    rs = with_clock_intervals(_export(rows))
    b = track2c.card_bootstrap(rs, n_boot=200, seed=0)
    assert b["pooled_rise"] < 0.05
    assert b["pooled_rise_ci"][0] < 0.02


def test_markdown_table_keeps_integers_integral():
    text = md_table(pd.DataFrame({"a": [1, 2], "b": [0.5, np.inf]}))
    assert "| 1 | 0.5000 |" in text and "| 2 | inf |" in text


def test_synthetic_run_completes():
    rs = synth.generate(n_learners=1, n_items=120, days=200, seed=7,
                        wall_clock=True)
    r = track2c.run(rs, n_boot=50, offsets=(-4, 0, 4))
    assert isinstance(r["verdict"], str) and r["verdict"]


# --------------------------------------------------------------------------
# real data
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def real():
    if not FIXTURE.exists():
        pytest.skip("real export fixture not present")
    rs = anki_export.load(FIXTURE, license="MIT (py-fsrs test fixture)")
    return rs, track2c.run(rs, n_boot=1000, seed=0)


@needs_fixture
def test_shifting_the_boundary_reproduces_the_adapter(real):
    """Offset -h is a study day starting at h:00 UTC, the adapter's own index:
    -10 for the boundary it infers on this export, 0 for rollover_hour_utc=0."""
    rs, r = real
    assert r["day_boundary_hour_utc"] == 10
    for offset, loaded in (
        (-10, rs),
        (0, anki_export.load(FIXTURE, rollover_hour_utc=0)),
    ):
        a = loaded.frame["elapsed_days"].to_numpy()
        b = shift_day_boundary(loaded, offset).frame.reindex(
            loaded.frame.index)["elapsed_days"]
        np.testing.assert_array_equal(np.nan_to_num(a, nan=-1),
                                      np.nan_to_num(b.to_numpy(), nan=-1))


@needs_fixture
def test_every_interval_on_the_export_comes_from_the_clock(real):
    rs, _ = real
    _, counts = clock_elapsed_days(rs.frame)
    assert counts["from_clock"] == counts["intervals"] == 11_375
    assert counts["fallback_order_conflict"] == 0


@needs_fixture
def test_the_three_vacuous_sweeps_become_informative(real):
    """PINNED: the reason this track exists."""
    _, r = real
    assert r["day"]["vacuous_sweeps"] == 3
    assert r["clock"]["vacuous_sweeps"] == 0
    assert r["clock"]["non_monotone_everywhere"]
    rows = r["clock_table"][r["clock_table"]["choice"] == "re-drill threshold"]
    assert rows["n_rows"].nunique() == 3


@needs_fixture
def test_misfiled_rows(real):
    """PINNED: UTC midnight misfiles 400 rows; the inferred rollover hour none."""
    _, r = real
    rc = r["reclassification_utc_midnight"]
    assert rc["redrills_counted_as_tests"] == 30
    assert rc["tests_discarded_as_redrills"] == 370
    assert rc["retention_rows_day"] == 6_032
    assert rc["retention_rows_clock"] == 6_372
    assert rc["redrills_counted_as_tests_median_hours"] < 1.0
    now = r["reclassification"]
    assert now["redrills_counted_as_tests"] == 0
    assert now["tests_discarded_as_redrills"] == 0
    assert now["retention_rows_day"] == now["retention_rows_clock"] == 6_372


@needs_fixture
def test_composition_share_moves_outside_the_day_boundary_range(real):
    """PINNED: the day-resolution share is a property of the day boundary.

    63% under UTC midnight, 59% under the inferred rollover hour, 46% on the
    clock, which lies outside every boundary's day-resolution figure.
    """
    _, r = real
    assert r["day"]["composition_share"] == pytest.approx(0.590, abs=0.002)
    at = r["boundary_sweep"].set_index("utc_offset_hours")["composition_share"]
    assert at[0] == pytest.approx(0.628, abs=0.002)
    assert at[-10] == pytest.approx(r["day"]["composition_share"], abs=1e-12)
    assert r["clock"]["composition_share"] == pytest.approx(0.456, abs=0.002)
    lo, hi = r["composition_range_day"]
    assert lo == pytest.approx(0.523, abs=0.002)
    assert hi == pytest.approx(0.764, abs=0.002)
    assert not lo <= r["clock"]["composition_share"] <= hi


@needs_fixture
def test_masking_ratio_on_the_clock(real):
    _, r = real
    assert r["clock"]["masking_ratio"] == pytest.approx(2.22, abs=0.01)
    lo, hi = r["masking_range_day"]
    assert lo == pytest.approx(1.94, abs=0.01) and hi == pytest.approx(2.31, abs=0.01)


@needs_fixture
def test_bootstrap_matches_the_point_estimate(real):
    """The vectorised bootstrap must reproduce challenge.py at unit weights."""
    _, r = real
    b = r["bootstrap_clock"]
    assert b["pooled_rise"] == pytest.approx(r["clock"]["pooled_rise"], abs=1e-4)
    assert b["within_rise"] == pytest.approx(r["clock"]["within_rise"], abs=1e-4)
    d = r["bootstrap_day"]
    assert d["pooled_rise"] == pytest.approx(r["day"]["pooled_rise"], abs=1e-4)
    assert d["within_rise"] == pytest.approx(r["day"]["within_rise"], abs=1e-4)


@needs_fixture
def test_falsification_the_within_card_rise_survives_at_the_default_cut(real):
    """PINNED: the falsifier stated in FINDINGS.md did not fire at 12 hours."""
    _, r = real
    b = r["bootstrap_clock"]
    assert b["within_rise_positive_share"] >= 0.975
    assert b["pooled_non_monotone_share"] >= 0.975
    assert b["composition_share_ci"][0] == pytest.approx(0.28, abs=0.02)
    assert b["composition_share_ci"][1] == pytest.approx(0.63, abs=0.02)


@needs_fixture
def test_falsification_fires_at_a_24_hour_cut(real):
    """PINNED: and it did fire at 24 hours, which the verdict must say."""
    _, r = real
    t = r["composition_by_threshold"].set_index("threshold_hours")
    assert t.loc[24.0, "within_rise_positive_share"] < 0.975
    assert "not robust to the cut" in r["verdict"]


@needs_fixture
def test_clock_result_is_invariant_to_where_midnight_falls(real):
    rs, r = real
    frame = rs.frame.copy()
    frame["wall_clock_utc"] = frame["wall_clock_utc"] + pd.Timedelta(hours=7)
    moved = type(rs)(frame=frame, capabilities=rs.capabilities, license=rs.license)
    from tracks.forgetting_curves import run_challenge
    out = run_challenge(with_clock_intervals(moved))
    assert out["composition_share_of_rise"] == pytest.approx(
        r["clock"]["composition_share"], abs=1e-12)
