"""Tests for track 6 (interference and transfer), plus the datetime-unit regression.

The datetime tests are here rather than in the shared-layer file because this is
the track that surfaced the bug: session splitting collapsed every learner's
whole history into one sitting, which is the sort of failure that produces a
plausible-looking table rather than an error.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from revlogid import synth
from revlogid.adapters import anki_revlogs, duolingo_hlr
from revlogid.schema import (
    CapabilityError,
    ReviewSet,
    day_index,
    epoch_seconds,
)
from tracks.interference import (
    AbsorbedLogit,
    SimilarityTable,
    build_sessions,
    cross_course_exposure,
    edit_distance,
    neighbour_features,
    parse_lexeme,
    permutation_null,
    transfer_power,
    verdict,
)
from tracks.interference import run as interference_run


@pytest.fixture(scope="module")
def planted():
    return synth.generate_sessions(
        n_learners=45, n_items=40, seed=1, interference=1.2, n_courses=3
    )


@pytest.fixture(scope="module")
def flat():
    return synth.generate_sessions(
        n_learners=45, n_items=40, seed=1, interference=0.0, n_courses=3
    )


# ==========================================================================
# datetime resolution
# ==========================================================================


@pytest.mark.parametrize("unit", ["s", "us", "ns"])
def test_epoch_seconds_is_resolution_independent(unit):
    """PINNED: casting a datetime to int64 returns whatever unit it carries.

    `pd.to_datetime(..., unit="s")` yields datetime64[s], so an `astype("int64")
    / 1e9` written for nanoseconds is off by a factor of a million. That bug
    collapsed every Duolingo review onto day 0 and merged each learner's whole
    history into a single session before it was caught.
    """
    ts = pd.to_datetime(pd.Series([0, 172_800]), unit="s", utc=True).dt.as_unit(unit)
    np.testing.assert_array_equal(epoch_seconds(ts), [0.0, 172_800.0])
    np.testing.assert_array_equal(day_index(ts), [0, 2])


def test_duolingo_day_offset_spans_the_real_window():
    """PINNED: day offsets must reflect the actual calendar span, not collapse."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent))
    from test_shared_layer import fake_duolingo_traces

    rs = duolingo_hlr.from_raw(fake_duolingo_traces(n_users=5))
    span = int(rs.frame["day_offset"].max() - rs.frame["day_offset"].min())
    assert span >= 2, "day_offset collapsed; the timestamp conversion is wrong"
    assert rs.capabilities.observation_days > 1


def test_sessions_split_across_days(flat):
    """PINNED: a learner studying on 14 days is not one study session."""
    sessions = build_sessions(flat.frame)
    per_learner = sessions.groupby("learner_id")["session_id"].nunique()
    assert per_learner.min() > 1
    assert per_learner.mean() > 3


def test_canonical_frame_pins_its_datetime_resolution(flat):
    assert str(flat.frame["wall_clock_utc"].dtype) == "datetime64[us, UTC]"


# ==========================================================================
# similarity
# ==========================================================================


def test_lexeme_parsing_splits_surface_lemma_and_tags():
    lex = parse_lexeme("bebe/beber<vblex><pri><p3><sg>")
    assert lex.surface == "bebe"
    assert lex.lemma == "beber"
    assert lex.tags == {"vblex", "pri", "p3", "sg"}


def test_lexeme_parsing_survives_malformed_input():
    """One bad row must not take out a whole fit."""
    for raw in (None, "", "   ", "no-separators", float("nan")):
        lex = parse_lexeme(raw if isinstance(raw, str) or raw is None else None)
        assert isinstance(lex.tags, frozenset)


def test_edit_distance_basics():
    assert edit_distance("abc", "abc") == 0
    assert edit_distance("abc", "abd") == 1
    assert edit_distance("", "abc") == 3
    assert edit_distance("kitten", "sitting") == 3


def test_similarity_channels_measure_different_things():
    a = parse_lexeme("hablar/hablar<vblex>")
    b = parse_lexeme("hablas/hablar<vblex>")
    c = parse_lexeme("comer/comer<vblex>")
    table = SimilarityTable(lexemes={1: a, 2: b, 3: c})
    assert table.similarity(1, 2, "orthographic") > table.similarity(1, 3, "orthographic")
    assert table.similarity(1, 2, "lemma") == 1.0
    assert table.similarity(1, 3, "lemma") == 0.0
    assert table.similarity(1, 3, "morphological") == 1.0  # same tag set


def test_an_item_does_not_interfere_with_itself():
    table = SimilarityTable(lexemes={1: parse_lexeme("hablar/hablar<vblex>")})
    assert table.similarity(1, 1) == 0.0


def test_unknown_channel_raises():
    table = SimilarityTable(lexemes={1: parse_lexeme("a/a<n>"), 2: parse_lexeme("b/b<n>")})
    with pytest.raises(ValueError, match="unknown similarity channel"):
        table.similarity(1, 2, "semantic")


def test_similarity_is_cached_and_symmetric(flat):
    table = SimilarityTable.from_frame(flat.frame)
    ids = sorted(table.lexemes)[:2]
    a = table.similarity(ids[0], ids[1])
    b = table.similarity(ids[1], ids[0])
    assert a == b
    assert len(table._cache) == 1


# ==========================================================================
# neighbour features and the model
# ==========================================================================


def test_neighbour_features_respect_the_window(flat):
    table = SimilarityTable.from_frame(flat.frame)
    sessions = build_sessions(flat.frame)
    narrow = neighbour_features(sessions, table, window=1)
    wide = neighbour_features(sessions, table, window=6)
    assert narrow["n_neighbours"].mean() < wide["n_neighbours"].mean()
    assert (narrow["orthographic_max"] >= 0).all()
    assert (narrow["orthographic_max"] <= 1).all()


def test_absorbed_logit_returns_every_control(flat):
    table = SimilarityTable.from_frame(flat.frame)
    feats = neighbour_features(build_sessions(flat.frame), table)
    model = AbsorbedLogit("orthographic_max", maxiter=150).fit(feats)
    assert "orthographic_max" in model.coef_
    assert np.isfinite(model.effect)


# ==========================================================================
# the permutation null, which is the point of the track
# ==========================================================================


@pytest.mark.slow
def test_permutation_test_recovers_a_planted_interference_effect(planted):
    """PINNED: the estimator can find an effect that is genuinely there."""
    out = interference_run(planted, channels=("orthographic",), n_perm=30, seed=0)
    row = out["interference"].iloc[0]
    assert row["assessable"]
    assert row["observed"] < row["null_mean"]  # planted effect depresses recall
    assert row["p_value"] < 0.05
    assert bool(row["beyond_scheduling"]) is True
    assert verdict(out)["detectable"] is True


@pytest.mark.slow
def test_permutation_test_stays_quiet_when_nothing_is_planted(flat):
    """PINNED: and it does not manufacture one when it is not.

    Without this the previous test proves only that the code runs.
    """
    out = interference_run(flat, channels=("orthographic",), n_perm=30, seed=0)
    row = out["interference"].iloc[0]
    assert row["assessable"]
    assert row["p_value"] > 0.05
    assert bool(row["beyond_scheduling"]) is False
    assert "scheduling, not interference" in verdict(out)["summary"]


def test_permutation_null_reports_when_it_cannot_assess(flat):
    table = SimilarityTable.from_frame(flat.frame)
    feats = neighbour_features(build_sessions(flat.frame), table)
    out = permutation_null(feats, table, n_perm=2, seed=0)
    assert out["assessable"] is False


# ==========================================================================
# transfer half
# ==========================================================================


def test_transfer_power_is_computed_before_any_fit(flat):
    """PINNED: the qualifying count decides whether the half runs at all."""
    power = transfer_power(flat.frame)
    assert power["learners_multi_course"] <= power["learners_total"]
    assert isinstance(power["powered"], bool)
    assert power["minimum_required"] > 0


def test_transfer_half_is_dropped_rather_than_reported_noisily(flat):
    out = interference_run(flat, channels=("lemma",), n_perm=6, seed=0)
    if not out["transfer_power"]["powered"]:
        assert out["transfer"].startswith("dropped")


def test_single_course_data_has_no_transfer_population():
    rs = synth.generate_sessions(n_learners=20, n_items=20, seed=2, n_courses=1)
    power = transfer_power(rs.frame)
    assert power["learners_multi_course"] == 0
    assert power["powered"] is False


# ==========================================================================
# capability gate and runner
# ==========================================================================


def test_track6_refuses_the_anki_source(flat):
    mislabelled = ReviewSet(
        frame=flat.frame.copy(),
        capabilities=anki_revlogs.capabilities(observation_days=900),
        license=flat.license,
        synthetic=True,
    )
    with pytest.raises(CapabilityError, match="interference"):
        interference_run(mislabelled, channels=("lemma",), n_perm=3)


def test_build_sessions_refuses_a_source_with_no_wall_clock():
    rs = synth.generate(n_learners=5, n_items=5, days=60, seed=0)
    with pytest.raises(ValueError, match="needs a wall clock"):
        build_sessions(rs.frame)


def test_runner_refuses_to_fall_back_to_synthetic_data(monkeypatch, capsys):
    import sys

    from tracks.interference import run_cli

    monkeypatch.setattr(sys, "argv", ["run"])
    with pytest.raises(SystemExit):
        run_cli.main()
    assert "no automatic fallback" in capsys.readouterr().err


def test_runner_stamps_synthetic_output(tmp_path, monkeypatch):
    import sys

    from tracks.interference import run_cli

    monkeypatch.setattr(
        sys,
        "argv",
        ["run", "--synthetic", "--perm", "5", "--channels", "lemma",
         "--out", str(tmp_path)],
    )
    assert run_cli.main() == 0
    text = (tmp_path / "findings.md").read_text()
    assert "SYNTHETIC DATA. Not a finding." in text
    assert (tmp_path / "interference.csv").exists()


def test_track6_gradient_matches_finite_differences(flat):
    """PINNED: the absorbed logit's analytic gradient must be correct."""
    from scipy.optimize import check_grad

    import tracks.interference.analysis as analysis

    table = SimilarityTable.from_frame(flat.frame)
    feats = neighbour_features(build_sessions(flat.frame), table)
    original = analysis.minimize
    cap = {}

    def spy(fun, x0, jac=None, **kwargs):
        cap.update(fun=fun, jac=jac, x0=x0)
        return original(fun, x0, jac=jac, **kwargs)

    analysis.minimize = spy
    try:
        AbsorbedLogit("orthographic_max", maxiter=50).fit(feats)
    finally:
        analysis.minimize = original

    assert cap["jac"] is not None
    rng = np.random.default_rng(2)
    x = cap["x0"] + rng.normal(0, 0.3, size=len(cap["x0"]))
    scale = float(np.linalg.norm(cap["jac"](x)))
    assert check_grad(cap["fun"], cap["jac"], x) / max(scale, 1.0) < 1e-4


# ==========================================================================
# transfer half
# ==========================================================================


@pytest.fixture(scope="module")
def multi_course():
    return synth.generate_sessions(
        n_learners=140, n_items=40, seed=1, transfer=1.5, n_courses=3
    )


@pytest.fixture(scope="module")
def multi_course_flat():
    return synth.generate_sessions(
        n_learners=140, n_items=40, seed=1, transfer=0.0, n_courses=3
    )


def test_cross_course_exposure_only_looks_at_other_courses(multi_course):
    """PINNED: transfer is from another course, so same-course history is excluded."""
    table = SimilarityTable.from_frame(multi_course.frame)
    sessions = build_sessions(multi_course.frame)
    feats = cross_course_exposure(sessions, table)
    single = feats.groupby("learner_id")["group_id"].nunique() == 1
    single_learners = single[single].index
    only_one_course = feats[feats["learner_id"].isin(single_learners)]
    assert not only_one_course["has_cross_course_history"].any()
    assert (only_one_course["cross_orthographic_max"] == 0.0).all()


def test_cross_course_exposure_is_causal(multi_course):
    """PINNED: a learner's first review can have no prior exposure anywhere."""
    table = SimilarityTable.from_frame(multi_course.frame)
    feats = cross_course_exposure(build_sessions(multi_course.frame), table)
    first = feats.sort_values(["learner_id", "wall_clock_utc"]).groupby(
        "learner_id"
    ).head(1)
    assert not first["has_cross_course_history"].any()


def test_transfer_estimator_responds_to_a_planted_effect(
    multi_course, multi_course_flat
):
    """PINNED: the coefficient tracks the planted transfer, so the estimator works.

    This is separate from whether the permutation null has power to declare it
    significant, which is a property of the population rather than the
    estimator. See the identifiability test below.
    """
    table = SimilarityTable.from_frame(multi_course.frame)
    planted = AbsorbedLogit(
        "cross_orthographic_max", maxiter=200
    ).fit(cross_course_exposure(build_sessions(multi_course.frame), table)).effect
    flat = AbsorbedLogit(
        "cross_orthographic_max", maxiter=200
    ).fit(
        cross_course_exposure(build_sessions(multi_course_flat.frame), table)
    ).effect
    assert planted > flat + 0.2


def test_transfer_half_runs_when_the_population_clears_the_minimum(multi_course):
    out = interference_run(multi_course, channels=("orthographic",), n_perm=6, seed=0)
    assert out["transfer_power"]["powered"] is True
    assert not out["transfer"].startswith("dropped")
    assert "observed" in out["transfer_result"]


def test_transfer_reports_non_identifiability_rather_than_a_null(monkeypatch,
                                                                multi_course):
    """PINNED: 'cannot tell' and 'no effect' are different answers.

    If a donor learner's other-course vocabulary is effectively a copy of the
    learner's own, permuting it removes nothing and any p-value from the test is
    meaningless. The guard has to fire instead of reporting a comfortable null.
    """
    import tracks.interference.analysis as analysis

    table = SimilarityTable.from_frame(multi_course.frame)
    sessions = build_sessions(multi_course.frame)

    real = analysis.cross_course_exposure

    def identical(sessions_arg, tbl, channel="orthographic", max_vocab=60):
        # every donor sees exactly what the learner saw
        return real(sessions, tbl, channel, max_vocab)

    monkeypatch.setattr(analysis, "cross_course_exposure", identical)
    out = analysis.transfer_effect(sessions, table, n_perm=6, seed=0)
    assert out["assessable"] is False
    assert out["identifiable"] is False
    assert out["permuted_feature_correlation"] > 0.9
    assert "not identified" in out["reason"]


def test_transfer_declines_on_a_single_course_population():
    """PINNED: with one course there is nothing to transfer from, and it says so."""
    from tracks.interference.analysis import transfer_effect

    rs = synth.generate_sessions(n_learners=40, n_items=30, seed=2, n_courses=1)
    table = SimilarityTable.from_frame(rs.frame)
    out = transfer_effect(build_sessions(rs.frame), table, n_perm=3)
    assert out["assessable"] is False
    assert out["n_eligible_rows"] == 0
    assert "another course" in out["reason"]
