"""Track 8: does timing add predictive power beyond interval length?

Split by what each source can answer, and the split is not negotiable:

* **session position and session length** work on both sources
* **time of day and day of week** work only where a wall clock exists, which
  rules out the Anki logs entirely: the published builder derives ``day_offset``
  from ``review_time`` and then drops ``review_time``

The confound that sinks most time-of-day analyses is time zone. UNIX timestamps
are absolute and a learner's local hour is unknown, so UTC hour is not local
hour. :func:`clock_features` refuses to produce hour-of-day features unless the
caller states an assumed offset or restricts to a single course, and the
assumption is carried into the result so it cannot be dropped on the way to the
findings.

The comparison is a nested likelihood-ratio test rather than a delta in a
metric, because adding any feature moves a metric a little and the question is
whether it moves it more than chance.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import chi2

from revlogid import grouping, splits, tracks
from revlogid.schema import (
    CapabilityError,
    ReviewSet,
    epoch_seconds,
)

EPS = 1e-9
SESSION_GAP_HOURS = 1.0  # the convention used in prior work on these datasets

BASE_FEATURES = ("log_elapsed", "log_review_index", "prior_success_rate")
SESSION_FEATURES = ("session_position", "log_session_length")
CLOCK_FEATURES = ("hour_sin", "hour_cos", "is_weekend")


def base_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.sort_values(["learner_id", "item_id", "day_offset"], kind="mergesort")
    starts, lengths = grouping.block_starts(
        d["learner_id"].to_numpy(), d["item_id"].to_numpy()
    )
    prior_success = grouping.exclusive_cumsum(
        d["outcome"].to_numpy(dtype="float64"), starts, lengths
    )
    prior_n = grouping.position_within(starts, lengths)
    out = d.copy()
    out["log_elapsed"] = np.log1p(
        np.nan_to_num(d["elapsed_days"].to_numpy(dtype="float64"), nan=0.0)
    )
    out["log_review_index"] = np.log1p(d["review_index"].to_numpy(dtype="float64") - 1)
    out["prior_success_rate"] = (prior_success + 1.0) / (prior_n + 2.0)
    return out


def session_features(df: pd.DataFrame) -> pd.DataFrame:
    """Position within a study session and the session's length.

    A session is activity with no gap longer than :data:`SESSION_GAP_HOURS`.
    Derived from wall clock where present and from ``elapsed_seconds``-style
    within-day ordering otherwise, so this half runs on both sources.
    """
    d = df.copy()
    if d["wall_clock_utc"].notna().any():
        t = epoch_seconds(d["wall_clock_utc"])
    else:
        # no wall clock: fall back to day plus within-day order, which gives
        # session *position* but not session *timing*
        order = d.groupby(["learner_id", "day_offset"]).cumcount()
        t = d["day_offset"].to_numpy(dtype="float64") * 86400.0 + order * 60.0
    d = d.assign(_t=np.asarray(t, dtype="float64")).sort_values(["learner_id", "_t"])
    gap = d.groupby("learner_id")["_t"].diff()
    new_session = (gap.isna()) | (gap > SESSION_GAP_HOURS * 3600.0)
    d["session_id"] = new_session.groupby(d["learner_id"]).cumsum()
    d["session_position"] = d.groupby(["learner_id", "session_id"]).cumcount()
    length = d.groupby(["learner_id", "session_id"])["session_position"].transform(
        "max"
    ) + 1
    d["log_session_length"] = np.log1p(length.to_numpy(dtype="float64"))
    return d.drop(columns=["_t"])


def clock_features(
    df: pd.DataFrame, utc_offset_hours: float | None = None
) -> pd.DataFrame:
    """Hour-of-day and weekend features, with the timezone assumption made explicit.

    Passing ``utc_offset_hours=0`` is allowed but is a statement that UTC hour is
    being treated as local hour, and it gets recorded as such. Passing ``None``
    raises, because silently treating UTC as local is the failure this guard
    exists to prevent.
    """
    if utc_offset_hours is None:
        raise ValueError(
            "clock features need an assumed UTC offset. A learner's local hour is "
            "not in the data, so treating UTC hour as local hour is an assumption "
            "and has to be stated. Restrict to a single-country-dominant course "
            "and pass its offset, or drop the time-of-day half of this track."
        )
    if df["wall_clock_utc"].isna().all():
        raise CapabilityError(
            "no wall clock in this source, so time of day is unrecoverable"
        )
    local = df["wall_clock_utc"] + pd.to_timedelta(utc_offset_hours, unit="h")
    hour = local.dt.hour.to_numpy(dtype="float64")
    out = df.copy()
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    out["is_weekend"] = (local.dt.day_of_week >= 5).astype("float64").to_numpy()
    out.attrs["utc_offset_hours"] = utc_offset_hours
    return out


@dataclass
class LogitFit:
    features: tuple[str, ...]
    beta: np.ndarray
    nll: float
    n: int
    n_exercises: float

    @property
    def k(self) -> int:
        return len(self.beta)


def fit_logit(d: pd.DataFrame, features) -> LogitFit:
    x = np.column_stack(
        [np.ones(len(d))] + [d[f].to_numpy(dtype="float64") for f in features]
    )
    n = d["trials"].to_numpy(dtype="float64")
    k = np.clip(d["outcome"].to_numpy(dtype="float64"), 0, 1) * n

    def obj(b):
        p = np.clip(expit(x @ b), EPS, 1 - EPS)
        return -np.sum(k * np.log(p) + (n - k) * np.log(1 - p))

    res = minimize(obj, np.zeros(x.shape[1]), method="L-BFGS-B",
                   options={"maxiter": 400})
    return LogitFit(tuple(features), res.x, float(res.fun), len(d), float(n.sum()))


def likelihood_ratio(base: LogitFit, extended: LogitFit) -> dict:
    """Nested comparison. A metric delta alone cannot say whether it is chance."""
    stat = 2.0 * (base.nll - extended.nll)
    dof = extended.k - base.k
    if dof <= 0:
        raise ValueError("the extended model must add parameters")
    p = float(chi2.sf(max(stat, 0.0), dof))
    return {
        "lr_statistic": float(stat),
        "df": int(dof),
        "p_value": p,
        "significant_at_01": bool(p < 0.01),
        "nll_base": base.nll,
        "nll_extended": extended.nll,
        "nll_per_exercise_gain": float(
            (base.nll - extended.nll) / max(base.n_exercises, 1.0)
        ),
    }


def effect_sizes(fit: LogitFit, added) -> pd.DataFrame:
    names = ["intercept", *fit.features]
    idx = {n: i for i, n in enumerate(names)}
    return pd.DataFrame(
        [{"feature": f, "coefficient": float(fit.beta[idx[f]]),
          "odds_ratio": float(np.exp(fit.beta[idx[f]]))} for f in added]
    )


def run_session_half(rs: ReviewSet, holdout_frac: float = 0.25) -> dict:
    """Session position and length. Runs on either source."""
    d = session_features(base_features(rs.frame))
    tr, _ = splits.temporal_holdout(d, holdout_frac)
    train = d.iloc[tr]
    base = fit_logit(train, BASE_FEATURES)
    ext = fit_logit(train, BASE_FEATURES + SESSION_FEATURES)
    out = likelihood_ratio(base, ext)
    out["effects"] = effect_sizes(ext, SESSION_FEATURES)
    out["half"] = "session"
    out["source"] = rs.capabilities.name
    return out


def run_clock_half(
    rs: ReviewSet, utc_offset_hours: float | None = None, holdout_frac: float = 0.25
) -> dict:
    """Time of day and weekend. Requires a wall clock and a stated offset."""
    tracks.require_for("timing", rs.capabilities)
    d = clock_features(base_features(rs.frame), utc_offset_hours=utc_offset_hours)
    tr, _ = splits.temporal_holdout(d, holdout_frac)
    train = d.iloc[tr]
    base = fit_logit(train, BASE_FEATURES)
    ext = fit_logit(train, BASE_FEATURES + CLOCK_FEATURES)
    out = likelihood_ratio(base, ext)
    out["effects"] = effect_sizes(ext, CLOCK_FEATURES)
    out["half"] = "clock"
    out["source"] = rs.capabilities.name
    out["utc_offset_assumed"] = utc_offset_hours
    out["timezone_caveat"] = (
        "local hour is not in the data; results are conditional on the stated "
        f"UTC offset of {utc_offset_hours:+g}h applying to this population"
    )
    return out


def is_underpowered(result: dict, threshold: float = 1e-4) -> bool:
    """Distinguish "no effect" from "not enough data to see one".

    A non-significant likelihood ratio with a tiny per-exercise gain is a null.
    A non-significant one with a large gain is an underpowered test, and saying
    "no effect" there is wrong.
    """
    return (
        not result["significant_at_01"]
        and result["nll_per_exercise_gain"] > threshold
    )
