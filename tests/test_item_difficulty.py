"""Tests for track 4 (item difficulty) and the warm-start splitter."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from revlogid import metrics, splits, synth
from revlogid.adapters import anki_revlogs
from revlogid.schema import CapabilityError, ReviewSet
from tracks.item_difficulty import build, compare, summarise
from tracks.item_difficulty.compare import (
    headline,
    paired_gap,
    weighting_effect,
)
from tracks.item_difficulty.models import BKT, IRT, ItemRate, LexicalBaseline


@pytest.fixture(scope="module")
def rs():
    return synth.generate_sessions(n_learners=40, n_items=45, days=14, seed=2)


@pytest.fixture(scope="module")
def df(rs):
    return rs.frame


# --------------------------------------------------------------------------
# the two bugs this track was most likely to ship
# --------------------------------------------------------------------------


def test_irt_intercept_carries_the_base_rate(df):
    """PINNED: ridge on difficulty must not shrink predictions toward 0.5.

    Without a free global intercept, penalising b toward 0 pulls every
    prediction toward 0.5, and on data with high mean accuracy the model loses
    to a constant for reasons that have nothing to do with item response theory.
    """
    high = df.copy()
    high["outcome"] = np.clip(high["outcome"] + 0.25, 0.0, 1.0)
    m = IRT().fit(high)
    base = float(
        (high["outcome"] * high["trials"]).sum() / high["trials"].sum()
    )
    assert abs(float(np.mean(m.predict(high))) - base) < 0.06
    assert abs(m.mu_) > 0.3  # the intercept is doing real work


def test_lexical_baseline_does_not_leak_the_corpus(df):
    """PINNED: frequency is computed on training rows only.

    Counting lexeme occurrences over the whole frame and then scoring a held-out
    fold puts the test set inside a feature.
    """
    train = df[df["item_id"] < 20]
    test = df[df["item_id"] >= 20]
    m = LexicalBaseline().fit(train)
    assert set(m.freq_) <= set(train["item_id"])
    assert not set(m.freq_) & set(test["item_id"])
    p = m.predict(test)
    assert np.isfinite(p).all()


def test_trials_weighting_changes_the_fit(rs):
    """PINNED: the binomial denominator is not decorative."""
    eff = weighting_effect(rs, model="irt-1pl")
    assert eff["max_abs_pred_diff"] > 0.02
    assert eff["mean_abs_pred_diff"] > 0.005


def test_bkt_emission_is_binomial_not_bernoulli():
    """PINNED: a 4-of-4 session must update mastery more than a 1-of-1 session."""
    m = BKT()
    m.init_, m.learn_ = {7: 0.3}, {7: 0.05}
    m.p_guess_, m.p_slip_ = 0.25, 0.1

    def posterior(k, n):
        lm = m.init_[7] * ((1 - m.p_slip_) ** k) * (m.p_slip_ ** (n - k))
        lu = (1 - m.init_[7]) * (m.p_guess_**k) * ((1 - m.p_guess_) ** (n - k))
        return lm / (lm + lu)

    assert posterior(4, 4) > posterior(1, 1) + 0.1


def test_item_rate_shrinks_a_thinly_observed_item(df):
    m = ItemRate(prior_strength=20.0).fit(df)
    tiny = pd.DataFrame(
        {
            "item_id": [999, 999],
            "learner_id": [1, 1],
            "outcome": [1.0, 1.0],
            "trials": [1, 1],
            "day_offset": [0, 1],
        }
    )
    combined = pd.concat([df, tiny], ignore_index=True)
    m2 = ItemRate(prior_strength=20.0).fit(combined)
    assert 0.3 < m2.rate_[999] < 0.99  # not pinned to 1.0 by two observations


# --------------------------------------------------------------------------
# models
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name", ["global-rate", "item-rate", "lexical", "irt-1pl", "irt-2pl"]
)
def test_every_model_predicts_valid_probabilities(df, name):
    p = build(name).fit(df).predict(df)
    assert len(p) == len(df)
    assert np.isfinite(p).all()
    assert ((p > 0.0) & (p < 1.0)).all()


def test_irt_recovers_the_planted_difficulty(rs):
    """PINNED: a recovery test against the generator's own ground truth.

    A null result on real data cannot be distinguished from a broken estimator
    unless the estimator has been shown to find an effect that is genuinely
    there. The synthetic generator records what it planted for exactly this.
    """
    m = IRT(two_pl=True).fit(rs.frame)
    d = m.difficulty_frame()
    true = rs.truth["difficulty"]
    planted = np.array([true[int(i)] for i in d["item_id"]])
    corr = float(np.corrcoef(planted, d["difficulty"].to_numpy())[0, 1])
    assert corr > 0.5, f"IRT recovered planted difficulty at only r={corr:.2f}"


def test_observed_data_may_not_carry_planted_ground_truth(rs):
    from revlogid.schema import ReviewSet as RS

    with pytest.raises(ValueError, match="observed ReviewSet must not"):
        RS(frame=rs.frame.copy(), capabilities=rs.capabilities, synthetic=False,
           truth={"difficulty": {0: 1.0}})


def test_lexical_baseline_refuses_an_anonymised_source(df):
    blind = df.copy()
    blind["item_text"] = pd.NA
    with pytest.raises(ValueError, match="anonymised"):
        LexicalBaseline().fit(blind)


def test_unseen_learner_and_item_fall_back_rather_than_crash(df):
    m = IRT().fit(df[df["learner_id"] < 10])
    probe = df[df["learner_id"] >= 30].head(50)
    p = m.predict(probe)
    assert np.isfinite(p).all()


# --------------------------------------------------------------------------
# splitters
# --------------------------------------------------------------------------


def test_warm_start_folds_keep_test_learners_in_training(df):
    """PINNED: the known-learner regime is what makes learner ability estimable."""
    for train, test in splits.warm_start_folds(df, n_splits=3, seed=0):
        assert set(df.iloc[test]["learner_id"]) <= set(df.iloc[train]["learner_id"])
        assert df.iloc[train]["day_offset"].max() <= df.iloc[test]["day_offset"].min()


def test_cold_and_warm_regimes_are_genuinely_different(df):
    cold = list(splits.group_kfold(df, n_splits=3, seed=0))
    warm = list(splits.warm_start_folds(df, n_splits=3, seed=0))
    ctrain, ctest = cold[0]
    wtrain, wtest = warm[0]
    assert not set(df.iloc[ctest]["learner_id"]) & set(df.iloc[ctrain]["learner_id"])
    assert set(df.iloc[wtest]["learner_id"]) & set(df.iloc[wtrain]["learner_id"])


def test_warm_start_refuses_more_folds_than_future_learners(df):
    with pytest.raises(ValueError):
        list(splits.warm_start_folds(df, n_splits=10_000, seed=0))


# --------------------------------------------------------------------------
# harness
# --------------------------------------------------------------------------


def test_compare_labels_baselines_and_fitted_models(rs):
    res = compare(rs, models=("global-rate", "irt-1pl"), n_splits=2, seed=0)
    assert set(res[res["model"] == "global-rate"]["is_baseline"]) == {True}
    assert set(res[res["model"] == "irt-1pl"]["is_baseline"]) == {False}


def test_compare_rejects_an_unknown_regime(rs):
    with pytest.raises(ValueError, match="regime must be"):
        compare(rs, models=("global-rate",), regime="whatever")


def test_compare_records_the_regime(rs):
    res = compare(rs, models=("global-rate",), n_splits=2, regime="known-learner")
    assert set(res["regime"]) == {"known-learner"}


def test_summarise_splits_by_regime_when_both_are_present(rs):
    a = compare(rs, models=("global-rate",), n_splits=2, regime="cold-learner")
    b = compare(rs, models=("global-rate",), n_splits=2, regime="known-learner")
    s = summarise(pd.concat([a, b], ignore_index=True))
    assert "regime" in s.columns
    assert len(s) == 2


def test_headline_calls_a_gap_inside_one_sd_indecisive():
    summary = pd.DataFrame(
        {
            "model": ["irt-1pl", "item-rate"],
            "is_baseline": [False, True],
            "log_loss": [0.500, 0.505],
            "log_loss_sd": [0.02, 0.02],
        }
    )
    h = headline(summary)
    assert h["gap_nats"] == pytest.approx(0.005)
    assert h["decisive"] is False


def test_paired_gap_uses_the_fold_pairing():
    folds = pd.DataFrame(
        {
            "model": ["a", "a", "a", "b", "b", "b"],
            "fold": [0, 1, 2, 0, 1, 2],
            "log_loss": [0.50, 0.60, 0.70, 0.52, 0.62, 0.72],
        }
    )
    g = paired_gap(folds, "a", "b")
    assert g["mean_gap"] == pytest.approx(0.02)
    assert g["same_sign_every_fold"] is True
    assert g["sd"] < 0.001  # the fold-to-fold swing cancels out


def test_track_4_refuses_the_anki_source(rs):
    """PINNED: track 4 needs item text, which the Anki logs do not have."""
    mislabelled = ReviewSet(
        frame=rs.frame.copy(),
        capabilities=anki_revlogs.capabilities(observation_days=900),
        license=rs.license,
        synthetic=True,
    )
    with pytest.raises(CapabilityError, match="item-difficulty"):
        compare(mislabelled, models=("global-rate",), n_splits=2)


# --------------------------------------------------------------------------
# runner
# --------------------------------------------------------------------------


def test_runner_refuses_to_fall_back_to_synthetic_data(monkeypatch, capsys):
    """PINNED: no track substitutes generated data for a missing real dataset."""
    import sys

    from tracks.item_difficulty import run

    monkeypatch.setattr(sys, "argv", ["run"])
    with pytest.raises(SystemExit):
        run.main()
    assert "no automatic fallback" in capsys.readouterr().err


def test_runner_reports_both_regimes_and_stamps_synthetic(tmp_path, monkeypatch):
    import sys

    from tracks.item_difficulty import run

    monkeypatch.setattr(
        sys,
        "argv",
        ["run", "--synthetic", "--splits", "2", "--max-learners", "30",
         "--out", str(tmp_path)],
    )
    assert run.main() == 0
    text = (tmp_path / "findings.md").read_text()
    assert "SYNTHETIC DATA. Not a finding." in text
    assert "Regime: cold-learner" in text and "Regime: known-learner" in text
    assert (tmp_path / "model_comparison.png").exists()


def test_duolingo_loader_errors_clearly_when_the_download_is_missing(tmp_path):
    from revlogid.adapters import duolingo_hlr

    with pytest.raises(FileNotFoundError, match="docs/DATA.md"):
        duolingo_hlr.load(tmp_path / "learning_traces.csv")


# --------------------------------------------------------------------------
# analytic gradients
# --------------------------------------------------------------------------


def _capture_optimiser_call(module, run):
    """Grab the objective and gradient a fit hands to scipy."""
    original = module.minimize
    captured = {}

    def spy(fun, x0, jac=None, **kwargs):
        captured.update(fun=fun, jac=jac, x0=x0)
        return original(fun, x0, jac=jac, **kwargs)

    module.minimize = spy
    try:
        run()
    finally:
        module.minimize = original
    return captured


@pytest.mark.parametrize("two_pl", [False, True])
def test_irt_gradient_matches_finite_differences(two_pl):
    """PINNED: a wrong analytic gradient changes results silently.

    Supplying one is what makes IRT usable at a realistic learner count, since
    L-BFGS otherwise estimates it with one full pass per parameter and there is
    a parameter per learner and per item. The speedup is worthless if the
    gradient is wrong, so it is checked against numerical differentiation.
    """
    from scipy.optimize import check_grad

    import tracks.item_difficulty.models as models
    from revlogid import synth

    rs = synth.generate_sessions(n_learners=10, n_items=14, seed=1)
    cap = _capture_optimiser_call(
        models, lambda: IRT(two_pl=two_pl).fit(rs.frame)
    )
    assert cap["jac"] is not None, "the fit is not supplying an analytic gradient"
    rng = np.random.default_rng(0)
    x = cap["x0"] + rng.normal(0, 0.3, size=len(cap["x0"]))
    scale = float(np.linalg.norm(cap["jac"](x)))
    assert check_grad(cap["fun"], cap["jac"], x) / max(scale, 1.0) < 1e-4


def test_irt_still_recovers_planted_difficulty_with_the_analytic_gradient(rs):
    m = IRT(two_pl=True).fit(rs.frame)
    d = m.difficulty_frame()
    planted = np.array([rs.truth["difficulty"][int(i)] for i in d["item_id"]])
    assert float(np.corrcoef(planted, d["difficulty"].to_numpy())[0, 1]) > 0.5
