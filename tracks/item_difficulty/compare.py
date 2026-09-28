"""Track 4 comparison harness.

Grouped by learner, because the question is whether a model generalises to a
learner it has not seen, not whether it can memorise the ones it has.

The harness reports the baselines and the fitted models in the same table on
purpose. The useful half of this track is usually where the heuristic is as good
as the model: that is the result a practitioner acts on, and it is the half that
gets dropped when only the winner is reported.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from revlogid import metrics, splits, tracks
from revlogid.schema import ReviewSet

from .models import BASELINES, FITTED, build


@dataclass
class FoldResult:
    model: str
    fold: int
    n_train: int
    n_test: int
    n_test_exercises: float
    log_loss: float
    brier: float
    ece: float
    skill: float
    is_baseline: bool
    regime: str = "cold-learner"


def _score(model_name: str, train: pd.DataFrame, test: pd.DataFrame,
           fold: int) -> FoldResult:
    model = build(model_name).fit(train)
    p = model.predict(test)
    y = test["outcome"].to_numpy(dtype="float64")
    w = test["trials"].to_numpy(dtype="float64")
    ll = metrics.log_loss(y, p, w)
    base = metrics.base_rate_log_loss(y, w)
    return FoldResult(
        model=model_name,
        fold=fold,
        n_train=len(train),
        n_test=len(test),
        n_test_exercises=float(w.sum()),
        log_loss=ll,
        brier=metrics.brier(y, p, w),
        ece=metrics.calibration(y, p, w).ece,
        skill=float(1.0 - ll / base) if base > 0 else float("nan"),
        is_baseline=model_name in BASELINES,
    )


REGIMES = ("cold-learner", "known-learner")


def compare(
    rs: ReviewSet,
    models: tuple[str, ...] = BASELINES + FITTED,
    n_splits: int = 5,
    seed: int = 0,
    max_learners: int | None = None,
    regime: str = "cold-learner",
) -> pd.DataFrame:
    """One row per (model, fold).

    ``regime`` picks what question is being asked, and the answer differs:

    ``cold-learner``
        Learner-grouped folds. Test learners are unseen, so a per-learner
        ability parameter cannot be estimated and only the item half of an IRT
        model is being scored.
    ``known-learner``
        Train on everyone's past, test on a subset of learners' future. This is
        the regime a deployed scheduler is in, and the one where learner ability
        is estimable.

    Running only the first understates IRT; running only the second overstates
    how it would behave on a new user. The track reports both.
    """
    if regime not in REGIMES:
        raise ValueError(f"regime must be one of {REGIMES}")
    tracks.require_for("item-difficulty", rs.capabilities)
    df = rs.frame
    if max_learners is not None:
        keep = (
            pd.Series(df["learner_id"].unique())
            .sample(n=min(max_learners, df["learner_id"].nunique()), random_state=seed)
            .to_numpy()
        )
        df = df[df["learner_id"].isin(keep)]

    folds = (
        splits.group_kfold(df, n_splits=n_splits, group="learner_id", seed=seed)
        if regime == "cold-learner"
        else splits.warm_start_folds(df, n_splits=n_splits, seed=seed)
    )
    rows = []
    for i, (tr, te) in enumerate(folds):
        for name in models:
            r = _score(name, df.iloc[tr], df.iloc[te], i)
            r.regime = regime
            rows.append(r)
    return pd.DataFrame([r.__dict__ for r in rows])


def summarise(fold_results: pd.DataFrame) -> pd.DataFrame:
    keys = ["model", "is_baseline"]
    if fold_results["regime"].nunique() > 1:
        keys.append("regime")
    g = fold_results.groupby(keys, as_index=False).agg(
        log_loss=("log_loss", "mean"),
        log_loss_sd=("log_loss", "std"),
        brier=("brier", "mean"),
        ece=("ece", "mean"),
        skill=("skill", "mean"),
        folds=("fold", "count"),
    )
    return g.sort_values("log_loss").reset_index(drop=True)


def headline(summary: pd.DataFrame) -> dict:
    """Best fitted model against the best baseline, with a paired-fold caveat."""
    fitted = summary[~summary["is_baseline"]]
    base = summary[summary["is_baseline"]]
    best_f = fitted.iloc[0]
    best_b = base.iloc[0]
    gap = float(best_b["log_loss"] - best_f["log_loss"])
    pooled_sd = float(
        np.sqrt(best_f["log_loss_sd"] ** 2 + best_b["log_loss_sd"] ** 2)
    )
    return {
        "best_fitted": str(best_f["model"]),
        "best_baseline": str(best_b["model"]),
        "gap_nats": gap,
        "gap_over_sd": gap / pooled_sd if pooled_sd > 0 else float("nan"),
        "decisive": bool(gap > pooled_sd),
    }


def paired_gap(fold_results: pd.DataFrame, model_a: str, model_b: str) -> dict:
    """Per-fold paired difference, which is the right comparison across folds.

    Comparing two means each carrying their own across-fold spread throws away
    the pairing: both models see the same folds, and fold-to-fold difficulty
    varies far more than the gap between models does.
    """
    a = fold_results[fold_results["model"] == model_a].set_index("fold")["log_loss"]
    b = fold_results[fold_results["model"] == model_b].set_index("fold")["log_loss"]
    common = a.index.intersection(b.index)
    d = (b.loc[common] - a.loc[common]).to_numpy(dtype="float64")
    sd = float(d.std(ddof=1)) if len(d) > 1 else float("nan")
    return {
        "model_a": model_a,
        "model_b": model_b,
        "mean_gap": float(d.mean()),
        "sd": sd,
        "n_folds": int(len(d)),
        "same_sign_every_fold": bool(np.all(d > 0) or np.all(d < 0)),
    }


def weighting_effect(rs: ReviewSet, model: str = "irt-1pl", seed: int = 0) -> dict:
    """Fit with and without trials weighting and report how much it moves.

    Exists as a regression guard. If someone later drops the binomial weighting,
    this number collapses toward zero and the test that pins it fails.
    """
    tracks.require_for("item-difficulty", rs.capabilities)
    df = rs.frame
    tr, te = next(iter(splits.group_kfold(df, n_splits=4, seed=seed)))
    train, test = df.iloc[tr], df.iloc[te]

    weighted = build(model).fit(train).predict(test)
    flat = train.copy()
    flat["outcome"] = (flat["outcome"] >= 0.5).astype("float64")
    flat["trials"] = 1
    unweighted = build(model).fit(flat).predict(test)

    y = test["outcome"].to_numpy(dtype="float64")
    w = test["trials"].to_numpy(dtype="float64")
    return {
        "weighted_log_loss": metrics.log_loss(y, weighted, w),
        "unweighted_log_loss": metrics.log_loss(y, unweighted, w),
        "max_abs_pred_diff": float(np.max(np.abs(weighted - unweighted))),
        "mean_abs_pred_diff": float(np.mean(np.abs(weighted - unweighted))),
    }
