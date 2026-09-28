"""Tests for the power module and the design flaw it surfaced.

A null is only informative if the design could have found something, and a
p-value is only meaningful if the test holds its nominal rate on null data.
Both are simulation questions here, because the estimators combine grouped
resampling, absorbed intercepts and permutation nulls in ways no closed-form
power calculation covers.
"""

from __future__ import annotations

import numpy as np
import pytest

from revlogid import power, synth
from revlogid.power import PowerCurve


def _curve(power_values, sizes=(0.5, 1.0, 2.0), fpr=0.04):
    return PowerCurve(
        effect_sizes=list(sizes),
        power=list(power_values),
        n_reps=10,
        alpha=0.05,
        target_power=0.8,
        false_positive_rate=fpr,
        label="test",
    )


# --------------------------------------------------------------------------
# curve mechanics
# --------------------------------------------------------------------------


def test_mde_interpolates_between_tested_sizes():
    assert 1.0 < _curve([0.2, 0.6, 1.0]).minimum_detectable_effect < 2.0


def test_mde_is_none_when_nothing_reaches_the_target():
    """PINNED: 'could not detect anything' is the answer, not a number."""
    c = _curve([0.1, 0.2, 0.3])
    assert c.minimum_detectable_effect is None
    assert "uninformative" in c.statement()


def test_mde_takes_the_smallest_size_when_it_already_clears():
    assert _curve([0.9, 0.95, 1.0]).minimum_detectable_effect == pytest.approx(0.5)


def test_an_uncalibrated_test_gets_its_power_figure_suppressed():
    """PINNED: power computed from p-values that miss their rate is junk."""
    c = _curve([0.9, 0.95, 1.0], fpr=0.4)
    assert c.calibrated is False
    assert "not calibrated" in c.statement()
    assert "80%" not in c.statement()


def test_calibration_tolerates_small_excursions():
    assert _curve([0.9] * 3, fpr=0.06).calibrated is True
    assert _curve([0.9] * 3, fpr=0.30).calibrated is False


def test_power_curve_runs_the_supplied_estimator():
    """The curve must call the real detector, not a stand-in."""
    calls = []

    def generate(effect, seed):
        calls.append((effect, seed))
        return effect

    c = power.power_curve(generate, lambda e: e > 0.9,
                          effect_sizes=(0.0, 0.5, 1.0), n_reps=4)
    assert len(calls) == 12
    assert c.false_positive_rate == 0.0
    assert c.power == [0.0, 1.0]
    assert c.effect_sizes == [0.5, 1.0]


def test_a_failing_replicate_counts_as_a_miss_not_a_crash():
    def detect(effect):
        if effect > 0:
            raise RuntimeError("fit diverged")
        return False

    c = power.power_curve(lambda e, s: e, detect, effect_sizes=(0.0, 1.0), n_reps=4)
    assert c.power == [0.0]


def test_sample_size_curve_and_smallest_sufficient():
    curve = power.sample_size_curve(
        lambda n, s: n, lambda n: n >= 50, sizes=(10, 50, 100), n_reps=4
    )
    assert list(curve["power"]) == [0.0, 1.0, 1.0]
    assert power.smallest_sufficient(curve) == 50
    assert power.smallest_sufficient(curve[curve["n_learners"] < 50]) is None


# --------------------------------------------------------------------------
# the flaw it found in track 5
# --------------------------------------------------------------------------


def test_generator_grade_carries_retrievability():
    """PINNED: the grade must track near-failure, or the confound is untestable.

    Drawing the grade independently of how close the retrieval came to failing
    would make the confound impossible to reproduce and the control impossible
    to evaluate.
    """
    rs = synth.generate(n_learners=30, n_items=20, days=300, seed=1)
    successes = rs.frame[rs.frame["outcome"] > 0.5]
    hard = successes[successes["rating"] == 2]["latency_ms"].median()
    easy = successes[successes["rating"] == 4]["latency_ms"].median()
    assert hard > easy


def test_planted_desirable_difficulty_moves_the_coefficient():
    """PINNED: the estimator responds to a planted effect."""
    from tracks.desirable_difficulty.analysis import (
        EffectModel,
        build_pairs,
        residualise_latency,
    )

    def effect_at(dd):
        vals = []
        for seed in (7, 8, 9):
            rs = synth.generate(n_learners=60, n_items=30, days=400, seed=seed,
                                desirable_difficulty=dd)
            pairs = residualise_latency(build_pairs(rs.frame))
            vals.append(
                EffectModel("latency_resid", absorb=True, control_for_grade=True)
                .fit(pairs)
                .effect
            )
        return float(np.mean(vals))

    assert effect_at(3.0) > effect_at(0.0)


@pytest.mark.slow
def test_grade_control_restores_calibration():
    """PINNED: the headline specification controls for grade, and this is why.

    Latency measures effort *and* how close the retrieval came to failing.
    Without a control for the latter, the test fires on null data well above its
    nominal rate, and adding learners does not fix it because the problem is a
    confound. Measured: 0.125 uncontrolled, 0.062 controlled, at 60 learners.
    """
    from tracks.desirable_difficulty.analysis import (
        build_pairs,
        cluster_bootstrap,
        residualise_latency,
    )

    def generate(effect, seed):
        rs = synth.generate(n_learners=60, n_items=30, days=400, seed=seed,
                            desirable_difficulty=effect)
        return residualise_latency(build_pairs(rs.frame))

    rates = {}
    for grade in (False, True):
        rates[grade] = power.power_curve(
            generate,
            lambda pairs, g=grade: bool(
                cluster_bootstrap(pairs, n_boot=30, seed=0, control_for_grade=g)[
                    "excludes_zero"
                ]
            ),
            effect_sizes=(0.0,),
            n_reps=16,
        ).false_positive_rate

    assert rates[False] > rates[True]
    assert rates[True] <= 0.10


def test_track5_headline_specification_controls_for_grade():
    """PINNED: the first row of the results table is the grade-controlled one."""
    from tracks.desirable_difficulty import run as dd_run
    from tracks.desirable_difficulty import verdict

    rs = synth.generate(n_learners=25, n_items=20, days=400, seed=4)
    out = dd_run(rs, n_boot=8, seed=0)
    assert len(out) == 4
    assert bool(out.iloc[0]["controls_for_grade"]) is True
    assert "grade controlled" in out.iloc[0]["specification"]
    assert verdict(out)["grade_controlled"] is True
