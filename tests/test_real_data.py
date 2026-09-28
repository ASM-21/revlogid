"""Tests against a real, openly-licensed review log.

Everything else in this repo is tested against generated data, which measures
the code but not the assumptions. This file uses a real 12,580-review Anki
export (MIT, from the py-fsrs test fixtures) and pins the things running on real
data actually taught us -- each of which was invisible on synthetic data.

If the fixture is not present these tests skip rather than fail, because the
export is a data file rather than code.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from revlogid import tracks
from revlogid.adapters import anki_export
from revlogid.schema import CapabilityError
from revlogid.validate import validate

FIXTURE = Path(__file__).resolve().parents[1] / "data" / "anki_export_josh.csv"
pytestmark = pytest.mark.skipif(
    not FIXTURE.exists(), reason="real export fixture not present; see docs/DATA.md"
)


@pytest.fixture(scope="module")
def rs():
    return anki_export.load(FIXTURE, license="MIT (py-fsrs test fixture)")


def test_real_export_loads_and_validates(rs):
    report = validate(rs)
    assert report.ok, report
    assert len(rs) == 12_580
    assert rs.n_learners == 1
    assert rs.n_items == 1_205


def test_a_raw_export_has_the_wall_clock_the_published_dataset_drops(rs):
    """PINNED: 'Anki logs have no wall clock' is about the 10k builder, not Anki.

    The published dataset derives day_offset from review_time then drops
    review_time. A raw export keeps it, so the same application supports
    time-of-day questions the published dataset cannot.
    """
    assert rs.capabilities.wall_clock is True
    assert rs.frame["wall_clock_utc"].notna().all()
    assert rs.capabilities.item_text is False


def test_single_learner_source_is_refused_by_the_learner_gated_tracks(rs):
    """PINNED: field presence is not enough; independent units are gated too."""
    for slug in ("desirable-difficulty", "attrition", "item-difficulty"):
        with pytest.raises(CapabilityError, match="learner"):
            tracks.require_for(slug, rs.capabilities)


def test_tracks_that_only_need_one_learner_still_pass(rs):
    for slug in ("forgetting-curves", "timing"):
        tracks.require_for(slug, rs.capabilities)


def test_cluster_bootstrap_refuses_to_resample_one_person(rs):
    """PINNED: the bug this fixture found.

    Before the guard, a learner-clustered bootstrap on this exact file returned
    a zero-width interval of [-0.175, -0.175] and `excludes_zero: True` -- a
    confident significant finding produced by resampling the same person twenty
    times.
    """
    from tracks.desirable_difficulty.analysis import (
        build_pairs,
        cluster_bootstrap,
        residualise_latency,
    )

    pairs = residualise_latency(build_pairs(rs.frame))
    assert pairs["learner_id"].nunique() == 1
    with pytest.raises(ValueError, match="at least"):
        cluster_bootstrap(pairs, n_boot=10, seed=0)


def test_same_session_redrills_are_nearly_half_of_all_intervals(rs):
    """PINNED: the exclusion that made track 2 interpretable.

    Anki re-reviews a lapsed card within minutes as a learning step. Those are
    the same retrieval repeated, not a retention test at an interval. Leaving
    them in put every fitted family at 2-3 nats of held-out log loss and below a
    lookup table.
    """
    from tracks.forgetting_curves import excluded_counts

    counts = excluded_counts(rs.frame)
    assert counts["first_exposures"] == 1_205
    assert counts["same_session_redrills"] == 5_343
    assert 0.45 < counts["same_session_share_of_intervals"] < 0.49
    assert counts["retained"] == 6_032


def test_observed_recall_is_not_monotone_in_interval(rs):
    """PINNED: the sharpest result this project produced.

    Recall rises with interval out to 7-14 days and only then falls. Every
    forgetting-curve family in track 2 imposes monotone decay, so all four are
    misspecified for this shape together. The cause is that the interval is
    assigned by the scheduler as a function of the card's history, which makes
    it endogenous.
    """
    from tracks.forgetting_curves import observed_interval_shape, shape_verdict

    shape = observed_interval_shape(rs)
    verdict = shape_verdict(shape)
    assert verdict["assessable"] is True
    assert verdict["monotone_decreasing"] is False
    assert verdict["rises_before_falling"] is True
    assert verdict["peak_band"] == [7.0, 14.0]
    assert verdict["recall_at_shortest"] == pytest.approx(0.773, abs=0.01)
    assert verdict["recall_at_peak"] == pytest.approx(0.860, abs=0.01)
    assert verdict["recall_at_longest"] == pytest.approx(0.457, abs=0.01)


def test_the_rise_survives_conditioning_on_lapse_count(rs):
    """PINNED: it is not simply that failed cards get short intervals.

    The rise is clear in the two strata carrying most of the data (never-failed
    and failed-once) and flat in the failed-twice stratum, where recall is
    already lower at short intervals. So a single control for how often the card
    has been failed reduces the pattern but does not remove it. Stated as
    measured rather than as "every stratum", which is not what the data says.
    """
    import pandas as pd

    from revlogid import grouping
    from tracks.forgetting_curves import retention_rows

    d = retention_rows(rs.frame).sort_values(
        ["learner_id", "item_id", "day_offset"], kind="mergesort"
    )
    starts, lengths = grouping.block_starts(
        d["learner_id"].to_numpy(), d["item_id"].to_numpy()
    )
    prior_success = grouping.exclusive_cumsum(
        d["outcome"].to_numpy(dtype="float64"), starts, lengths
    )
    lapses = grouping.position_within(starts, lengths) - prior_success
    d = d.assign(lapses=lapses)
    band = pd.cut(d["elapsed_days"], [0.5, 3.0, 14.0])
    table = d[d["lapses"] <= 2].pivot_table(
        index="lapses", columns=band, values="outcome", aggfunc="mean", observed=True
    )
    short, longer = table.iloc[:, 0], table.iloc[:, 1]
    # never-failed and failed-once both rise, and substantially
    assert longer.loc[0.0] > short.loc[0.0] + 0.05
    assert longer.loc[1.0] > short.loc[1.0] + 0.03
    # failed-twice is flat, not rising; recorded so the claim is not overstated
    assert abs(longer.loc[2.0] - short.loc[2.0]) < 0.02


@pytest.mark.slow
def test_no_fitted_family_beats_a_constant_on_this_learner(rs):
    """PINNED: the consequence of the misspecification, measured.

    Skill is against a constant at the *training* base rate, which is the
    honest baseline. Every family scores below it.
    """
    from tracks.forgetting_curves import compare, summarise

    summary = summarise(compare(rs, n_splits=5, seed=0, group="item_id"))
    assert (summary["skill"] < 0).all()
    assert summary.iloc[0]["family"] == "two-component"
    assert summary.iloc[0]["log_loss"] == pytest.approx(0.614, abs=0.01)


def test_timing_effects_are_measurable_on_a_real_clock(rs):
    """PINNED: the clock half runs on real data, which the 10k dataset blocks."""
    from tracks.timing import run_clock_half, run_session_half

    session = run_session_half(rs)
    clock = run_clock_half(rs, utc_offset_hours=-4)
    assert session["significant_at_01"] is True
    assert clock["significant_at_01"] is True
    assert clock["utc_offset_assumed"] == -4


# ==========================================================================
# adversarial re-run of the headline
# ==========================================================================


def test_non_monotone_shape_survives_every_alternative_choice(rs):
    """PINNED: the shape is not an artifact of how it was binned or pooled.

    Nine alternative analyst choices: three re-drill thresholds, four binnings,
    and pooled versus within-card. The shape holds in all of the informative
    ones.
    """
    from tracks.forgetting_curves import run_challenge

    out = run_challenge(rs)
    assert out["non_monotone_everywhere"] is True


def test_the_peak_location_does_not_survive(rs):
    """PINNED: the claim that had to be rescoped.

    An earlier version of this repository reported the peak at 7-14 days as
    though it were a property of the data. It is a property of the binning and
    the pooling, and ranges over 3-21 days. It is now reported as a range.
    """
    from tracks.forgetting_curves import run_challenge

    out = run_challenge(rs)
    assert out["peak_is_stable"] is False
    assert out["peak_range"] == (3.0, 21.0)
    assert "peak location does not" in out["verdict"]


def test_most_of_the_rise_is_between_card_composition(rs):
    """PINNED: comparing different cards manufactures most of the rise."""
    from tracks.forgetting_curves import run_challenge

    out = run_challenge(rs)
    assert 0.55 < out["composition_share_of_rise"] < 0.70


def test_pooling_understates_forgetting(rs):
    """PINNED: the more dangerous half of the composition effect.

    The within-card association is roughly twice as negative as the pooled one,
    so comparing across cards does not only inflate the rise at short intervals,
    it hides how fast forgetting actually is.
    """
    from tracks.forgetting_curves import correlation_decomposition

    corr = correlation_decomposition(rs)
    assert corr["within_card_corr"] < corr["pooled_corr"] < 0
    assert 1.8 < corr["masking_ratio"] < 2.2


def test_a_sweep_that_cannot_vary_is_reported_as_vacuous(rs):
    """PINNED: three confirmations from a sweep that could not move is not evidence.

    elapsed_days is derived from an integer day index, so every re-drill
    threshold in (0, 1] selects identical rows. Presenting that as robustness
    would be a lie of omission, so it is labelled and excluded from the verdict.
    """
    from tracks.forgetting_curves import run_challenge

    out = run_challenge(rs)
    assert out["vacuous_sweeps"] == 3
    vacuous = out["table"][out["table"]["note"].str.startswith("VACUOUS")]
    assert set(vacuous["choice"]) == {"re-drill threshold"}
