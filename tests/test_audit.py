"""Tests for track 9 (falsification and cross-track audit)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from revlogid import synth
from tracks.audit import (
    aggregation_ratio,
    assumption_sweep,
    grade,
    replication_audit,
    run_full_audit,
    sample_size_sweep,
    seed_sweep,
    summary_line,
    three_way_verdict,
)


def test_aggregation_ratio_detects_a_planted_conflation():
    """PINNED: averaging within a group inflates a correlation.

    Constructed so the group means line up almost perfectly while the row-level
    association is near zero, which is exactly the shape of the error a previous
    repo shipped.
    """
    rng = np.random.default_rng(0)
    rows = []
    for g in range(25):
        centre = g / 25.0
        for _ in range(40):
            rows.append({"group": g, "x": centre + rng.normal(0, 0.35),
                         "y": centre + rng.normal(0, 0.35)})
    df = pd.DataFrame(rows)
    out = aggregation_ratio(df, "x", "y", "group")
    assert out["assessable"]
    assert abs(out["aggregated_r"]) > abs(out["row_level_r"])
    assert out["overstatement_factor"] > 1.5
    assert out["conflated"] is True


def test_aggregation_ratio_is_calm_when_there_is_nothing_to_find():
    rng = np.random.default_rng(1)
    df = pd.DataFrame(
        {"group": rng.integers(0, 20, 800), "x": rng.normal(size=800),
         "y": rng.normal(size=800)}
    )
    out = aggregation_ratio(df, "x", "y", "group")
    assert out["assessable"]


def test_aggregation_ratio_declines_when_there_are_too_few_groups():
    df = pd.DataFrame({"group": [1, 1, 2], "x": [1.0, 2, 3], "y": [1.0, 2, 3]})
    assert aggregation_ratio(df, "x", "y", "group")["assessable"] is False


def test_replication_audit_flags_a_one_versus_one_arm():
    df = pd.DataFrame(
        {"learner_id": [1, 1, 1, 2, 2, 2], "arm": ["a"] * 3 + ["b"] * 3}
    )
    out = replication_audit(df, "arm", min_groups=2)
    assert out["replicated"] is False
    assert set(out["underpowered_arms"]) == {"a", "b"}


def test_three_way_verdict_calls_a_tie_a_tie():
    """PINNED: a difference inside the band is not a direction."""
    assert three_way_verdict([0.001, -0.002, 0.0004])["verdict"] == "negligible"
    assert three_way_verdict([0.02, 0.03, 0.04])["verdict"] == "holds positive"
    assert three_way_verdict([-0.02, -0.03])["verdict"] == "holds negative"
    assert three_way_verdict([0.02, -0.03])["verdict"] == "reversed"


def test_three_way_verdict_band_is_configurable():
    assert three_way_verdict([0.01, -0.01])["verdict"] == "reversed"
    assert three_way_verdict([0.01, -0.01], negligible=0.05)["verdict"] == "negligible"


def test_seed_sweep_counts_failures_rather_than_raising():
    def flaky(seed):
        if seed == 2:
            raise RuntimeError("boom")
        return 0.05

    out = seed_sweep(flaky, seeds=(0, 1, 2))
    assert out["failed_seeds"] == 1
    assert out["verdict"] == "holds positive"


def test_sample_size_sweep_reports_the_sizes():
    out = sample_size_sweep(lambda n: 0.1 if n > 50 else -0.1, sizes=(10, 100))
    assert out["verdict"] == "reversed"
    assert out["sizes"] == [10, 100]


def test_assumption_sweep_names_a_conclusion_about_the_assumption():
    df = pd.DataFrame({"env": ["a", "b"], "gain": [0.05, -0.05]})
    out = assumption_sweep(df, "gain", "env")
    assert out["conclusion_is_about_the_assumption"] is True
    assert set(out["by_assumption"]) == {"a", "b"}


def test_grade_maps_verdicts_to_audit_outcomes():
    assert grade("x", three_way_verdict([0.1, 0.2])).verdict == "holds"
    assert grade("x", three_way_verdict([0.001, -0.001])).verdict == "qualified"
    assert grade("x", three_way_verdict([0.1, -0.2])).verdict == "fails"
    assert grade("x", three_way_verdict([])).verdict == "qualified"


def test_grade_explains_a_withdrawal_rather_than_softening_it():
    """PINNED: a failed re-derivation is a withdrawal, not a caveat."""
    res = grade("x", three_way_verdict([0.1, -0.2]))
    assert "withdrawn" in res.detail


def test_summary_line_counts_every_verdict():
    results = [
        grade("a", three_way_verdict([0.1, 0.2])),
        grade("b", three_way_verdict([0.1, -0.2])),
        grade("c", three_way_verdict([0.001, -0.001])),
    ]
    assert summary_line(results) == "1 hold, 1 qualified, 1 fail"


@pytest.mark.slow
def test_full_audit_runs_every_track_and_can_return_failures():
    curve = synth.generate(n_learners=18, n_items=15, days=700, seed=4)
    session = synth.generate_sessions(n_learners=30, n_items=35, seed=1)
    table, line = run_full_audit(curve, session, quick=True)
    assert len(table) >= 8
    assert set(table["verdict"]) <= {"holds", "qualified", "fails"}
    assert "hold" in line
    # the audit must be capable of a negative verdict, not just confirmation
    assert table["claim"].str.contains("track2").any()
    assert table["claim"].str.contains("track4").any()
