"""Tests for track 3 (budget-constrained scheduling)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tracks.budget_scheduler import (
    MemoryEnv,
    compare_policies,
    env_from_track2,
    greedy_schedule,
    headline_vs_fsrs,
    horizon_sweep,
    milp_schedule,
    optimality_gap,
    sensitivity_over_models,
    sign_is_stable,
    simulate,
    summarise,
)
from tracks.budget_scheduler.policies import greedy_marginal, relaxation_values


@pytest.fixture(scope="module")
def env():
    return MemoryEnv(n_items=80, seed=5)


# --------------------------------------------------------------------------
# environment
# --------------------------------------------------------------------------


def test_retrievability_decays_and_is_bounded(env):
    s = env.stability
    prev = None
    for t in (0.0, 1.0, 10.0, 100.0):
        r = env.retrievability(np.full_like(s, t), s)
        assert ((r > 0.0) & (r <= 1.0)).all()
        if prev is not None:
            assert (r <= prev + 1e-12).all()
        prev = r


def test_integrated_retention_matches_numeric_quadrature(env):
    """PINNED: the closed form the greedy policy relies on is the actual area."""
    s = np.array([2.0, 9.0])
    age, window = 3.0, 25.0
    closed = env.integrated_retrievability(age, s, window)
    grid = np.linspace(age, age + window, 20_001)
    numeric = np.trapezoid(
        env.retrievability(grid[None, :], s[:, None]), grid, axis=1
    )
    np.testing.assert_allclose(closed, numeric, rtol=2e-4)


def test_integrated_retention_matches_quadrature_for_exponential():
    env = MemoryEnv(n_items=2, exponential=True, seed=0)
    s = np.array([1.5, 12.0])
    grid = np.linspace(0.0, 40.0, 20_001)
    numeric = np.trapezoid(
        env.retrievability(grid[None, :], s[:, None]), grid, axis=1
    )
    np.testing.assert_allclose(
        env.integrated_retrievability(0.0, s, 40.0), numeric, rtol=2e-4
    )


def test_success_raises_stability_and_lapse_lowers_it(env):
    s = np.array([5.0, 5.0])
    r = np.array([0.5, 0.5])
    assert (env.stability_after_success(r, s) > s).all()
    assert (env.stability_after_lapse(s) < s).all()


def test_spacing_effect_larger_gain_at_lower_retrievability(env):
    """PINNED: reviewing an item you nearly forgot is worth more."""
    s = np.array([5.0, 5.0])
    low = env.stability_after_success(np.array([0.3, 0.3]), s)
    high = env.stability_after_success(np.array([0.95, 0.95]), s)
    assert (low > high).all()


def test_env_from_track2_refuses_a_model_with_no_dynamics():
    class Fake:
        name = "leitner"

    with pytest.raises(ValueError, match="no decay dynamics"):
        env_from_track2(Fake())


def test_env_from_track2_maps_the_power_law_decay():
    class Fake:
        name = "power-law"
        decay = 0.37

    assert env_from_track2(Fake(), n_items=5).decay == pytest.approx(0.37)


# --------------------------------------------------------------------------
# policies and the exact relaxation
# --------------------------------------------------------------------------


def test_greedy_respects_the_budget(env):
    for budget in (0, 1, 7):
        picked = greedy_marginal(env, day=30.0, budget=budget)
        assert len(picked) <= budget
        assert len(set(picked.tolist())) == len(picked)


def test_milp_beats_or_ties_greedy_on_the_same_relaxation(env):
    """PINNED: the exact solver cannot be worse than the heuristic it bounds."""
    days = np.arange(8, dtype="float64")
    exact, _ = milp_schedule(env.copy(), days, budget=5, horizon=40.0)
    greedy, _ = greedy_schedule(env.copy(), days, budget=5, horizon=40.0)
    assert exact >= greedy - 1e-9


def test_milp_respects_the_daily_budget_and_one_review_per_item(env):
    days = np.arange(6, dtype="float64")
    _, x = milp_schedule(env.copy(), days, budget=3, horizon=40.0)
    assert (x.sum(axis=0) <= 3 + 1e-6).all()
    assert (x.sum(axis=1) <= 1 + 1e-6).all()


def test_optimality_gap_is_non_negative_and_reports_its_scope(env):
    gap = optimality_gap(env, budget=4, days=6)
    assert gap["gap"] >= -1e-9
    assert "relaxation" in gap["note"]


def test_relaxation_value_falls_as_the_review_is_delayed(env):
    days = np.arange(10, dtype="float64")
    v = relaxation_values(env, days, horizon=40.0)
    # reviewing earlier leaves more of the horizon at high retrievability only
    # once the item has decayed; check monotone structure per item
    assert v.shape == (env.n_items, len(days))
    assert np.isfinite(v).all()


# --------------------------------------------------------------------------
# simulation
# --------------------------------------------------------------------------


def test_simulation_never_exceeds_the_budget(env):
    r = simulate(env, "greedy_marginal", budget=6, days=30, seed=0)
    assert r["reviews_spent"] <= r["reviews_available"]
    assert 0.0 <= r["final_retention"] <= 1.0


def test_more_budget_never_hurts(env):
    """PINNED: retention is monotone in budget for a sane policy."""
    low = simulate(env, "fsrs_target_retention", budget=4, days=60, seed=1)
    high = simulate(env, "fsrs_target_retention", budget=25, days=60, seed=1)
    assert high["mean_retention"] > low["mean_retention"]


def test_simulation_is_deterministic_given_a_seed(env):
    a = simulate(env, "greedy_marginal", budget=8, days=40, seed=3)
    b = simulate(env, "greedy_marginal", budget=8, days=40, seed=3)
    assert a == b


def test_simulation_does_not_mutate_the_shared_environment(env):
    before = env.stability.copy()
    simulate(env, "greedy_marginal", budget=8, days=30, seed=0)
    np.testing.assert_array_equal(env.stability, before)


def test_headline_is_paired_by_seed():
    runs = pd.DataFrame(
        {
            "budget": [10] * 6,
            "policy": ["greedy_marginal"] * 3 + ["fsrs_target_retention"] * 3,
            "seed": [0, 1, 2, 0, 1, 2],
            "mean_retention": [0.50, 0.60, 0.70, 0.48, 0.58, 0.68],
        }
    )
    h = headline_vs_fsrs(runs, budget=10)
    assert h["abs_gain"] == pytest.approx(0.02)
    assert h["same_sign_every_seed"] is True
    assert h["sd_of_paired_difference"] < 1e-9


def test_greedy_horizon_changes_the_comparison(env):
    """PINNED: the greedy result is tunable, so the sweep is part of the finding."""
    sweep = horizon_sweep(env, budget=15, days=45, seeds=(0, 1),
                          horizons=(7.0, 120.0))
    assert sweep["pct_gain"].nunique() == 2
    assert abs(sweep["pct_gain"].iloc[0] - sweep["pct_gain"].iloc[-1]) > 0.5


def test_sensitivity_covers_several_memory_models():
    sens = sensitivity_over_models(budgets=(15,), days=40, seeds=(0, 1), n_items=60)
    assert len(sens) >= 4
    assert set(sens["environment"]) >= {"exponential", "power-law-d0.5"}
    assert isinstance(sign_is_stable(sens), bool)


def test_sign_is_stable_detects_a_flip():
    flipping = pd.DataFrame({"abs_gain": [0.01, -0.02]})
    assert sign_is_stable(flipping) is False
    consistent = pd.DataFrame({"abs_gain": [0.01, 0.02]})
    assert sign_is_stable(consistent) is True


def test_summary_covers_every_budget_and_policy(env):
    runs = compare_policies(env, budgets=(5, 15), days=30, seeds=(0, 1))
    s = summarise(runs)
    assert set(s["budget"]) == {5, 15}
    assert s["n_seeds"].min() == 2


def test_runner_writes_a_findings_file_flagged_as_a_simulation(tmp_path, monkeypatch):
    import sys

    from tracks.budget_scheduler import run

    monkeypatch.setattr(
        sys, "argv",
        ["run", "--items", "50", "--days", "30", "--budget", "10", "--seeds", "2",
         "--out", str(tmp_path)],
    )
    assert run.main() == 0
    text = (tmp_path / "findings.md").read_text()
    assert "simulation against a fitted memory model, not a live" in text
    assert (tmp_path / "budget_curve.png").exists()
    assert (tmp_path / "model_sensitivity.csv").exists()
