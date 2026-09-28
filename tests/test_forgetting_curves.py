"""Tests for track 2 (forgetting curves) and the shared metrics module."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from revlogid import metrics, synth
from revlogid.adapters import duolingo_hlr
from revlogid.schema import CapabilityError, ReviewSet
from tracks.forgetting_curves import (
    ExponentialCurve,
    LeitnerCurve,
    PowerLawCurve,
    TwoComponentCurve,
    build,
    compare,
    decomposition,
    history_features,
    interval_breakdown,
    summarise,
)
from tracks.forgetting_curves.models import retention_rows


@pytest.fixture(scope="module")
def rs():
    return synth.generate(n_learners=25, n_items=20, days=180, seed=1)


@pytest.fixture(scope="module")
def rows(rs):
    return retention_rows(rs.frame)


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------


def test_log_loss_is_weighted_by_trials():
    y = np.array([1.0, 0.0])
    p = np.array([0.9, 0.9])
    unweighted = metrics.log_loss(y, p)
    weighted = metrics.log_loss(y, p, trials=np.array([1.0, 9.0]))
    assert weighted > unweighted  # the badly-predicted row now carries 9 exercises


def test_perfect_calibration_has_zero_ece():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.95, size=40_000)
    y = (rng.uniform(size=p.size) < p).astype(float)
    assert metrics.calibration(y, p, n_bins=10).ece < 0.01


def test_base_rate_log_loss_is_the_floor_for_a_constant_predictor():
    y = np.array([1.0] * 90 + [0.0] * 10)
    base = metrics.base_rate_log_loss(y)
    for guess in (0.5, 0.7, 0.99):
        assert metrics.log_loss(y, np.full(len(y), guess)) >= base - 1e-9


def test_by_interval_reports_tail_sample_size(rows):
    p = np.full(len(rows), 0.9)
    out = metrics.by_interval(rows, p)
    assert {"n_rows", "n_exercises", "observed_recall"} <= set(out.columns)
    assert out["n_rows"].sum() <= len(rows)


# --------------------------------------------------------------------------
# feature construction
# --------------------------------------------------------------------------


def test_history_features_are_causal(rows):
    """PINNED: no feature row may depend on a later review of the same pair."""
    full = history_features(rows)
    ordered = rows.sort_values(
        ["learner_id", "item_id", "day_offset"], kind="mergesort"
    ).reset_index(drop=True)
    cut = len(ordered) // 2
    truncated = history_features(ordered.iloc[:cut])
    np.testing.assert_allclose(full[:cut], truncated, rtol=1e-9, atol=1e-9)


def test_first_review_has_zero_history(rows):
    ordered = rows.sort_values(
        ["learner_id", "item_id", "day_offset"], kind="mergesort"
    )
    x = history_features(ordered)
    first = (ordered["review_index"] == 2).to_numpy()  # first retention row
    assert (x[first, 2] + x[first, 3] <= 1.0 + 1e-9).all()


# --------------------------------------------------------------------------
# models
# --------------------------------------------------------------------------


def test_models_refuse_the_raw_frame_with_first_exposures(rs):
    """PINNED: scoring a first exposure is a ~20 nat error, so it is blocked."""
    with pytest.raises(ValueError, match="retention_rows"):
        ExponentialCurve().fit(rs.frame)


def test_retention_rows_drops_exactly_the_first_review_of_each_item(rs):
    kept = retention_rows(rs.frame)
    assert (kept["review_index"] >= 2).all()
    n_pairs = rs.frame.groupby(["learner_id", "item_id"]).ngroups
    assert len(kept) == len(rs.frame) - n_pairs


@pytest.mark.parametrize("family", ["exponential", "power-law", "two-component"])
def test_recall_decreases_with_elapsed_time(rows, family):
    """PINNED: every fitted curve family is monotonically decreasing in interval."""
    model = build(family).fit(rows)
    probe = rows.iloc[:200].copy()
    prev = None
    for t in (0.5, 2.0, 7.0, 30.0, 120.0):
        probe["elapsed_days"] = t
        p = float(np.mean(model.predict(probe)))
        if prev is not None:
            assert p < prev + 1e-9
        prev = p


@pytest.mark.parametrize("family", ["exponential", "power-law", "two-component", "leitner"])
def test_every_family_predicts_valid_probabilities(rows, family):
    p = build(family).fit(rows).predict(rows)
    assert len(p) == len(rows)
    assert np.isfinite(p).all()
    assert ((p > 0.0) & (p < 1.0)).all()


def test_power_law_recovers_a_positive_decay_exponent(rows):
    m = PowerLawCurve().fit(rows)
    assert 0.01 < m.decay < 5.0


def test_two_component_stability_grows_on_success_and_collapses_on_lapse(rows):
    m = TwoComponentCurve().fit(rows)
    s0, growth, lapse_keep, decay = m._unpack(m.params)
    assert growth > 0.0
    assert 0.0 < lapse_keep < 1.0
    assert decay > 0.0


def test_leitner_backs_off_to_the_base_rate_on_an_unseen_cell(rows):
    m = LeitnerCurve().fit(rows)
    probe = rows.iloc[:5].copy()
    probe["elapsed_days"] = 10_000.0  # a band no training cell reaches
    p = m.predict(probe)
    assert np.isfinite(p).all()
    assert ((p > 0.0) & (p < 1.0)).all()


def test_predict_aligned_preserves_the_callers_index(rows):
    m = ExponentialCurve().fit(rows)
    shuffled = rows.sample(frac=1.0, random_state=3)
    aligned = m.predict_aligned(shuffled)
    assert list(aligned.index) == list(shuffled.index)
    assert aligned.notna().all()


def test_pooling_changes_the_fit(rows):
    pooled = ExponentialCurve().fit(rows)
    per_learner = ExponentialCurve(group="learner_id").fit(rows)
    assert per_learner.offsets
    assert not np.allclose(pooled.predict(rows), per_learner.predict(rows))


def test_predict_before_fit_raises(rows):
    with pytest.raises(RuntimeError, match="not fitted"):
        PowerLawCurve().predict(rows)


# --------------------------------------------------------------------------
# harness
# --------------------------------------------------------------------------


def test_compare_covers_every_family_and_regime(rs):
    res = compare(rs, families=("exponential", "leitner"), n_splits=2, seed=0)
    got = set(zip(res["family"], res["pooling"]))
    assert ("leitner", "pooled") in got
    assert {("exponential", p) for p in ("pooled", "learner_id", "item_id")} <= got


def test_compare_is_deterministic_given_a_seed(rs):
    a = compare(rs, families=("exponential",), n_splits=2, seed=4)
    b = compare(rs, families=("exponential",), n_splits=2, seed=4)
    pd.testing.assert_frame_equal(a, b)


def test_summarise_ranks_by_held_out_log_loss(rs):
    res = compare(rs, families=("exponential", "leitner"), n_splits=2, seed=0)
    s = summarise(res)
    assert list(s["log_loss"]) == sorted(s["log_loss"])


def test_decomposition_reports_the_two_designed_contrasts():
    summary = pd.DataFrame(
        {
            "family": ["exponential", "power-law", "two-component", "leitner"],
            "pooling": ["pooled"] * 4,
            "log_loss": [0.50, 0.40, 0.35, 0.60],
        }
    )
    d = decomposition(summary)
    assert d["shape_effect"] == pytest.approx(0.10)
    assert d["strength_effect"] == pytest.approx(0.05)
    assert d["heuristic_gap"] == pytest.approx(0.25)


def test_compare_refuses_a_dataset_that_cannot_answer_the_question(rs):
    """PINNED: track 2 is not runnable on the Duolingo traces."""
    mislabelled = ReviewSet(
        frame=rs.frame.copy(),
        capabilities=duolingo_hlr.capabilities(),
        license=rs.license,
        synthetic=True,
    )
    with pytest.raises(CapabilityError, match="forgetting-curves"):
        compare(mislabelled, families=("exponential",), n_splits=2)


def test_interval_breakdown_separates_short_from_long(rs):
    out = interval_breakdown(rs, "power-law")
    assert len(out) >= 2
    assert (out["n_rows"] > 0).all()


# --------------------------------------------------------------------------
# runner
# --------------------------------------------------------------------------


def test_runner_refuses_to_fall_back_to_synthetic_data(monkeypatch, capsys):
    """PINNED: no track substitutes generated data for a missing real dataset."""
    import sys

    from tracks.forgetting_curves import run

    monkeypatch.setattr(sys, "argv", ["run"])
    with pytest.raises(SystemExit):
        run.main()
    assert "no automatic fallback" in capsys.readouterr().err


def test_runner_stamps_synthetic_output_as_not_a_finding(tmp_path, monkeypatch):
    import sys

    from tracks.forgetting_curves import run

    monkeypatch.setattr(
        sys,
        "argv",
        ["run", "--synthetic", "--splits", "2", "--max-learners", "25",
         "--out", str(tmp_path)],
    )
    assert run.main() == 0
    text = (tmp_path / "findings.md").read_text()
    assert "SYNTHETIC DATA. Not a finding." in text
    assert (tmp_path / "summary.csv").exists()
    assert (tmp_path / "calibration.png").exists()


def test_anki_loader_errors_clearly_when_the_download_is_missing(tmp_path):
    from revlogid.adapters import anki_revlogs

    with pytest.raises(FileNotFoundError, match="docs/DATA.md"):
        anki_revlogs.load(tmp_path)


# --------------------------------------------------------------------------
# vectorisation equivalence
# --------------------------------------------------------------------------


def test_two_component_packing_round_trips_to_row_order(rows):
    """PINNED: the padded layout must map back to the caller's row order.

    The recursion is vectorised across padded sequences. An off-by-one in the
    scatter back to row order would produce plausible predictions attached to
    the wrong rows, which no accuracy check would catch.
    """
    m = TwoComponentCurve().fit(rows)
    packed = m._pack(rows)
    d, T, Y, M, R, _ = packed
    assert int(M.sum()) == len(rows)
    # every row index appears exactly once in the packed layout
    assert sorted(R[M].tolist()) == list(range(len(rows)))
    # and the packed outcomes match the ordered frame at those positions
    np.testing.assert_array_equal(
        Y[M][np.argsort(R[M])], d["outcome"].to_numpy(dtype="float64")
    )


def test_two_component_matches_a_plain_sequential_recursion(rows):
    """PINNED: the fast path must agree with the obvious slow one."""
    m = TwoComponentCurve().fit(rows)
    fast = m.predict(rows)

    s0, growth, lapse_keep, decay = m._unpack(m.params)
    ordered = rows.sort_values(
        ["learner_id", "item_id", "day_offset"], kind="mergesort"
    )
    slow = np.empty(len(ordered))
    state = {}
    for i, (learner, item, y, t) in enumerate(
        zip(ordered["learner_id"], ordered["item_id"], ordered["outcome"],
            ordered["elapsed_days"])
    ):
        key = (learner, item)
        s = state.get(key, s0)
        s = min(max(s, 0.05), 3650.0)
        r = (1.0 + float(t) / s) ** (-decay)
        slow[i] = r
        s = s * (1.0 + growth * (1.0 - r)) if y > 0.5 else max(0.05, s * lapse_keep)
        state[key] = min(s, 3650.0)
    np.testing.assert_allclose(fast, np.clip(slow, 1e-9, 1 - 1e-9), rtol=1e-9)


def test_group_offsets_are_found_without_a_per_group_optimisation(rows):
    """PINNED: offsets come from a vector search, so cost is in rows not learners."""
    from tracks.forgetting_curves.models import _golden_offsets

    # a convex per-group objective with a known minimiser
    targets = np.array([-1.5, 0.0, 2.0])

    def objective(u):
        return (u - targets) ** 2

    found = _golden_offsets(objective, n_groups=3, ridge=0.0)
    np.testing.assert_allclose(found, targets, atol=1e-3)


def test_group_offsets_are_shrunk_toward_zero_by_the_ridge():
    from tracks.forgetting_curves.models import _golden_offsets

    targets = np.array([3.0, -3.0])

    def objective(u):
        return (u - targets) ** 2

    free = _golden_offsets(objective, 2, ridge=0.0)
    shrunk = _golden_offsets(objective, 2, ridge=5.0)
    assert np.all(np.abs(shrunk) < np.abs(free))
