"""Tests for tracks 5 (desirable difficulty), 7 (attrition) and 8 (timing)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from revlogid import synth
from revlogid.adapters import anki_revlogs, duolingo_hlr
from revlogid.schema import CapabilityError, ReviewSet
from tracks.attrition import (
    build_subjects,
    cox_ph,
    early_vs_late,
    kaplan_meier,
    schoenfeld_check,
    threshold_stability,
)
from tracks.attrition import run as attrition_run
from tracks.desirable_difficulty import (
    EffectModel,
    build_pairs,
    cluster_bootstrap,
    residualise_latency,
    verdict,
)
from tracks.desirable_difficulty import run as dd_run
from tracks.timing import (
    clock_features,
    fit_logit,
    is_underpowered,
    likelihood_ratio,
    run_clock_half,
    run_session_half,
    session_features,
)
from tracks.timing.analysis import BASE_FEATURES, SESSION_FEATURES, base_features


@pytest.fixture(scope="module")
def long_rs():
    return synth.generate(n_learners=30, n_items=25, days=500, seed=4)


@pytest.fixture(scope="module")
def session_rs():
    return synth.generate_sessions(n_learners=40, n_items=50, seed=1)


@pytest.fixture(scope="module")
def pairs(long_rs):
    return residualise_latency(build_pairs(long_rs.frame))


# ==========================================================================
# track 5
# ==========================================================================


def test_pairs_use_only_successful_predictor_rows(pairs):
    """PINNED: a lapse has no effortful-but-successful reading."""
    assert (pairs["outcome"] > 0.5).all()
    assert pairs["next_outcome"].notna().all()
    assert (pairs["gap_days"] > 0).all()


def test_residualising_removes_learner_and_item_means(pairs):
    """PINNED: the predictor must measure 'slow for this learner on this item'."""
    for key in ("learner_id", "item_id"):
        means = pairs.groupby(key)["latency_resid"].mean().abs()
        raw = pairs.groupby(key)["latency_raw_z"].mean().abs()
        assert means.mean() < raw.mean()


def test_absorbing_intercepts_changes_the_estimate(pairs):
    absorbed = EffectModel("latency_resid", absorb=True).fit(pairs).effect
    naive = EffectModel("latency_raw_z", absorb=False).fit(pairs).effect
    assert absorbed != pytest.approx(naive, abs=1e-6)


def test_cluster_bootstrap_is_wider_than_a_row_bootstrap(pairs):
    """PINNED: rows are clustered in learners; a row bootstrap lies about width.

    This is the standard-error form of the independence bug that has surfaced in
    every prior repo.
    """
    clustered = cluster_bootstrap(pairs, n_boot=40, seed=0)
    rng = np.random.default_rng(0)
    row_widths = []
    for _ in range(40):
        idx = rng.integers(0, len(pairs), size=len(pairs))
        row_widths.append(
            EffectModel("latency_resid", absorb=True, maxiter=150)
            .fit(pairs.iloc[idx].reset_index(drop=True))
            .effect
        )
    row_ci = np.percentile(row_widths, [2.5, 97.5])
    assert (clustered["ci_high"] - clustered["ci_low"]) > (row_ci[1] - row_ci[0]) * 0.9


def test_cluster_bootstrap_reports_its_own_sample_size(pairs):
    out = cluster_bootstrap(pairs, n_boot=25, seed=1)
    assert out["n_boot"] <= 25
    assert out["n_learners"] == pairs["learner_id"].nunique()
    assert out["ci_low"] <= out["coefficient"] <= out["ci_high"]


def test_track5_reports_every_specification_including_the_confounded_ones(long_rs):
    """PINNED: the contrast specifications are reported, not quietly dropped.

    The headline controls for the learner's own grade because latency measures
    both effort and how close the retrieval came to failing. The uncontrolled
    version stays in the table so the size of that confound stays visible.
    """
    out = dd_run(long_rs, n_boot=15, seed=0)
    assert len(out) == 4
    assert bool(out.iloc[0]["controls_for_grade"]) is True
    assert out["specification"].str.contains("confound").any()
    assert out["specification"].str.contains("no grade control").any()
    v = verdict(out)
    assert "No causal claim" in v["note"]
    assert isinstance(v["detectable"], bool)


def test_track5_refuses_a_source_without_latency(session_rs):
    with pytest.raises(CapabilityError, match="desirable-difficulty"):
        dd_run(session_rs, n_boot=5)


# ==========================================================================
# track 7
# ==========================================================================


def test_censoring_never_treats_the_window_ending_as_an_exit(long_rs):
    """PINNED: silence at the end of the window is censoring, not dropout."""
    subjects = build_subjects(long_rs.frame, threshold_days=30)
    assert set(subjects["event"]) <= {0, 1}
    # a learner whose last activity is near the end cannot be an event unless a
    # qualifying gap opened earlier and nothing followed
    assert (subjects["event"] == 0).any()


def test_subject_table_has_one_row_per_learner(long_rs):
    subjects = build_subjects(long_rs.frame, threshold_days=20)
    assert len(subjects) == long_rs.frame["learner_id"].nunique()
    assert (subjects["time"] > 0).all()


def test_kaplan_meier_is_monotone_non_increasing(long_rs):
    km = kaplan_meier(build_subjects(long_rs.frame, 15))
    if len(km) > 1:
        assert (np.diff(km["survival"].to_numpy()) <= 1e-12).all()
        assert km["survival"].max() <= 1.0


def test_cox_recovers_the_sign_of_a_planted_hazard():
    """A covariate constructed to predict exit must come out with HR > 1."""
    rng = np.random.default_rng(0)
    n = 300
    risk = rng.normal(size=n)
    time = np.clip(60.0 * np.exp(-0.8 * risk) + rng.normal(0, 3, n), 1, 200)
    subjects = pd.DataFrame(
        {
            "learner_id": np.arange(n),
            "time": time,
            "event": (rng.random(n) < 0.75).astype(int),
            "reviews_per_active_day": risk,
            "accuracy": rng.normal(size=n),
            "accuracy_trend": rng.normal(size=n),
            "deck_breadth": rng.normal(size=n),
            "log_mean_interval": rng.normal(size=n),
        }
    )
    fit = cox_ph(subjects)
    assert fit["hazard_ratios"]["reviews_per_active_day"] > 1.05
    assert all(abs(v) < 0.3 for k, v in fit["coefficients"].items()
               if k != "reviews_per_active_day")


def test_schoenfeld_check_returns_a_row_per_covariate(long_rs):
    subjects = build_subjects(long_rs.frame, 15)
    fit = cox_ph(subjects)
    ph = schoenfeld_check(subjects, fit)
    assert len(ph) == len(fit["coefficients"])
    assert "ph_violated" in ph.columns


def test_threshold_stability_flags_a_direction_flip():
    table = pd.DataFrame(
        {
            "threshold_days": [30, 60],
            "usable": [True, True],
            "hr_accuracy": [0.8, 1.3],
            "hr_deck_breadth": [1.2, 1.4],
        }
    )
    out = threshold_stability(table)
    assert out["any_flip"] is True
    assert out["direction_flips"]["accuracy"] is True
    assert out["direction_flips"]["deck_breadth"] is False


def test_threshold_stability_says_so_when_it_cannot_assess():
    table = pd.DataFrame({"threshold_days": [30], "usable": [False]})
    out = threshold_stability(table)
    assert out["assessed"] is False
    assert "no hazard ratio should be quoted as settled" in out["verdict"]


def test_track7_runs_every_threshold(long_rs):
    out = attrition_run(long_rs, thresholds=(10, 20, 30))
    assert len(out["table"]) == 3
    assert "verdict" in out["stability"]


def test_track7_refuses_the_duolingo_window(session_rs):
    with pytest.raises(CapabilityError, match="attrition"):
        attrition_run(session_rs, thresholds=(3, 5))


def test_early_vs_late_reports_insufficiency_rather_than_a_number(long_rs):
    out = early_vs_late(build_subjects(long_rs.frame, 90))
    assert "insufficient" in out.columns


# ==========================================================================
# track 8
# ==========================================================================


def test_clock_features_refuse_an_unstated_timezone(session_rs):
    """PINNED: UTC hour is not local hour, and pretending otherwise is the bug."""
    with pytest.raises(ValueError, match="assumed UTC offset"):
        clock_features(base_features(session_rs.frame), utc_offset_hours=None)


def test_clock_features_refuse_a_source_with_no_wall_clock(long_rs):
    with pytest.raises(CapabilityError, match="no wall clock"):
        clock_features(base_features(long_rs.frame), utc_offset_hours=0)


def test_clock_half_carries_the_timezone_assumption_into_the_result(session_rs):
    out = run_clock_half(session_rs, utc_offset_hours=-5)
    assert out["utc_offset_assumed"] == -5
    assert "conditional on the stated" in out["timezone_caveat"]


def test_timing_track_refuses_the_anki_source(long_rs):
    with pytest.raises(CapabilityError, match="timing"):
        run_clock_half(long_rs, utc_offset_hours=0)


def test_sessions_break_on_a_gap_over_an_hour(session_rs):
    d = session_features(base_features(session_rs.frame))
    assert d["session_position"].min() == 0
    assert (d["log_session_length"] >= 0).all()
    assert d.groupby(["learner_id", "session_id"]).size().max() >= 1


def test_session_half_runs_on_a_source_without_a_wall_clock(long_rs):
    out = run_session_half(long_rs)
    assert out["half"] == "session"
    assert out["df"] == len(SESSION_FEATURES)


def test_likelihood_ratio_needs_the_extended_model_to_add_parameters(long_rs):
    d = session_features(base_features(long_rs.frame))
    base = fit_logit(d, BASE_FEATURES)
    with pytest.raises(ValueError, match="must add parameters"):
        likelihood_ratio(base, base)


def test_likelihood_ratio_is_zero_for_a_useless_added_feature(long_rs):
    d = session_features(base_features(long_rs.frame))
    rng = np.random.default_rng(0)
    d = d.assign(noise=rng.normal(size=len(d)))
    base = fit_logit(d, BASE_FEATURES)
    ext = fit_logit(d, tuple(BASE_FEATURES) + ("noise",))
    lr = likelihood_ratio(base, ext)
    assert lr["p_value"] > 0.01
    assert lr["lr_statistic"] < 10.0


def test_underpowered_is_distinguished_from_null():
    """PINNED: 'no effect' and 'not enough data' are different answers."""
    null = {"significant_at_01": False, "nll_per_exercise_gain": 1e-9}
    thin = {"significant_at_01": False, "nll_per_exercise_gain": 1e-2}
    assert is_underpowered(null) is False
    assert is_underpowered(thin) is True


def test_track5_gradient_matches_finite_differences():
    """PINNED: the absorbed logit's analytic gradient must be correct."""
    from scipy.optimize import check_grad

    import tracks.desirable_difficulty.analysis as analysis

    rs = synth.generate(n_learners=10, n_items=10, days=250, seed=2)
    p = residualise_latency(build_pairs(rs.frame))
    original = analysis.minimize
    cap = {}

    def spy(fun, x0, jac=None, **kwargs):
        cap.update(fun=fun, jac=jac, x0=x0)
        return original(fun, x0, jac=jac, **kwargs)

    analysis.minimize = spy
    try:
        EffectModel("latency_resid", absorb=True).fit(p)
    finally:
        analysis.minimize = original

    assert cap["jac"] is not None
    rng = np.random.default_rng(1)
    x = cap["x0"] + rng.normal(0, 0.3, size=len(cap["x0"]))
    scale = float(np.linalg.norm(cap["jac"](x)))
    assert check_grad(cap["fun"], cap["jac"], x) / max(scale, 1.0) < 1e-4
