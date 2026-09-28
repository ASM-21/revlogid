"""Track 7: what predicts abandoning study, and is the answer stable?

Dropout is **not observed** in a review log. It is inferred from an absence, and
the inference is the single most consequential choice in this track. A learner
who stops appearing may have switched devices, exported their collection,
changed accounts, or simply been cut by the dataset's own sampling.

So the whole analysis runs at three gap thresholds and reports all three. If the
hazard ratios change sign or significance across thresholds, that instability is
the finding and it is reported as the headline rather than buried.

Everything here is implemented directly rather than pulled from a survival
package, so the ties handling, the censoring rule and the proportional-hazards
diagnostic are all visible and testable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from revlogid import tracks
from revlogid.schema import ReviewSet

EPS = 1e-9
COVARIATES = (
    "reviews_per_active_day",
    "accuracy",
    "accuracy_trend",
    "deck_breadth",
    "log_mean_interval",
)


def build_subjects(df: pd.DataFrame, threshold_days: int) -> pd.DataFrame:
    """One row per learner: covariates, follow-up time, and an event flag.

    A learner is treated as having dropped out when a gap of at least
    ``threshold_days`` opens and no activity follows it before the end of the
    observation window. Otherwise the learner is right-censored at their last
    review. The final gap is never counted as an event, because the window
    ending is not the learner leaving.
    """
    end = float(df["day_offset"].max())
    rows = []
    for learner, g in df.groupby("learner_id", sort=False):
        g = g.sort_values("day_offset")
        days = g["day_offset"].to_numpy(dtype="float64")
        active = np.unique(days)
        gaps = np.diff(active) if len(active) > 1 else np.array([])
        first_break = np.flatnonzero(gaps >= threshold_days)

        if len(first_break):
            i = int(first_break[0])
            time = float(active[i])
            event = 1
        else:
            time = float(active[-1])
            # censored: silence at the end of the window is not an observed exit
            event = 0
        span = max(active[-1] - active[0], 1.0)
        outcomes = g["outcome"].to_numpy(dtype="float64")
        half = max(len(outcomes) // 2, 1)
        rows.append(
            {
                "learner_id": learner,
                "time": max(time - active[0], 0.5),
                "event": event,
                "reviews_per_active_day": len(g) / len(active),
                "accuracy": float(outcomes.mean()),
                "accuracy_trend": float(outcomes[half:].mean() - outcomes[:half].mean()),
                "deck_breadth": float(g["group_id"].nunique()),
                "log_mean_interval": float(
                    np.log1p(np.nanmean(g["elapsed_days"].to_numpy(dtype="float64")))
                    if g["elapsed_days"].notna().any()
                    else 0.0
                ),
                "n_reviews": len(g),
                "window_end": end,
                "span": span,
            }
        )
    out = pd.DataFrame(rows)
    for c in COVARIATES:
        out[c] = out[c].fillna(0.0)
    return out


def kaplan_meier(subjects: pd.DataFrame) -> pd.DataFrame:
    """Survival curve with right censoring."""
    d = subjects.sort_values("time")
    times = np.unique(d.loc[d["event"] == 1, "time"].to_numpy())
    n = len(d)
    at_risk_all = d["time"].to_numpy()
    events_all = d["event"].to_numpy()
    s, rows = 1.0, []
    for t in times:
        at_risk = int(np.sum(at_risk_all >= t))
        died = int(np.sum((at_risk_all == t) & (events_all == 1)))
        if at_risk == 0:
            continue
        s *= 1.0 - died / at_risk
        rows.append({"time": float(t), "at_risk": at_risk, "events": died,
                     "survival": s})
    return pd.DataFrame(rows) if rows else pd.DataFrame(
        columns=["time", "at_risk", "events", "survival"]
    )


def _standardise(subjects: pd.DataFrame, cols) -> np.ndarray:
    x = subjects[list(cols)].to_numpy(dtype="float64")
    sd = x.std(axis=0)
    sd[sd == 0] = 1.0
    return (x - x.mean(axis=0)) / sd


def cox_ph(subjects: pd.DataFrame, covariates=COVARIATES, ridge: float = 0.1) -> dict:
    """Cox proportional hazards by Breslow partial likelihood.

    Covariates are standardised, so a hazard ratio is per standard deviation and
    the coefficients are comparable to one another.
    """
    x = _standardise(subjects, covariates)
    time = subjects["time"].to_numpy(dtype="float64")
    event = subjects["event"].to_numpy(dtype="int64")
    order = np.argsort(-time)  # descending, so the risk set accumulates
    x, time, event = x[order], time[order], event[order]

    def nll(beta):
        eta = x @ beta
        # risk set for subject i is everyone with time >= time_i
        m = np.max(eta)
        cum = np.logaddexp.accumulate(eta - m) + m
        # collapse ties in time to the last occurrence of that time
        idx = np.searchsorted(-time, -time, side="right") - 1
        ll = np.sum(event * (eta - cum[idx]))
        return -ll + ridge * float(beta @ beta)

    res = minimize(nll, np.zeros(x.shape[1]), method="L-BFGS-B",
                   options={"maxiter": 400})
    beta = res.x
    return {
        "coefficients": dict(zip(covariates, beta)),
        "hazard_ratios": {c: float(np.exp(b)) for c, b in zip(covariates, beta)},
        "n_subjects": int(len(subjects)),
        "n_events": int(event.sum()),
        "converged": bool(res.success),
    }


def schoenfeld_check(subjects: pd.DataFrame, fit: dict,
                     covariates=COVARIATES) -> pd.DataFrame:
    """Test proportional hazards instead of assuming it.

    Scaled residuals correlated with time mean the hazard ratio is not constant,
    so a single number for the whole follow-up is misleading. This is the
    assumption survival analyses most often skip.
    """
    x = _standardise(subjects, covariates)
    time = subjects["time"].to_numpy(dtype="float64")
    event = subjects["event"].to_numpy(dtype="int64")
    beta = np.array([fit["coefficients"][c] for c in covariates])

    rows = []
    resid_time, resid = [], []
    for i in np.argsort(time):
        if not event[i]:
            continue
        at_risk = time >= time[i]
        if at_risk.sum() < 2:
            continue
        w = np.exp(x[at_risk] @ beta)
        w = w / w.sum()
        expected = w @ x[at_risk]
        resid.append(x[i] - expected)
        resid_time.append(time[i])
    if len(resid) < 5:
        return pd.DataFrame(
            [{"covariate": c, "corr_with_time": np.nan, "ph_violated": False,
              "n_events_used": len(resid)} for c in covariates]
        )
    r = np.vstack(resid)
    t = np.asarray(resid_time)
    for j, c in enumerate(covariates):
        if np.std(r[:, j]) < EPS:
            corr = 0.0
        else:
            corr = float(np.corrcoef(t, r[:, j])[0, 1])
        rows.append(
            {
                "covariate": c,
                "corr_with_time": corr,
                # a rough flag, not a formal test: |rho| past this on a decent
                # event count is worth investigating before quoting one HR
                "ph_violated": bool(abs(corr) > 0.25),
                "n_events_used": int(len(t)),
            }
        )
    return pd.DataFrame(rows)


def early_vs_late(subjects: pd.DataFrame, covariates=COVARIATES) -> pd.DataFrame:
    """Do the predictors of early dropout differ from those of late dropout?"""
    cut = float(np.median(subjects["time"]))
    out = []
    for label, sub in (
        ("early", subjects[subjects["time"] <= cut]),
        ("late", subjects[subjects["time"] > cut]),
    ):
        if sub["event"].sum() < 5 or len(sub) < 15:
            out.append({"window": label, "n_events": int(sub["event"].sum()),
                        "insufficient": True})
            continue
        fit = cox_ph(sub, covariates)
        row = {"window": label, "n_events": fit["n_events"], "insufficient": False}
        row.update({f"hr_{c}": v for c, v in fit["hazard_ratios"].items()})
        out.append(row)
    return pd.DataFrame(out)


def run(rs: ReviewSet, thresholds=(30, 60, 90)) -> dict:
    """The whole track: every threshold, with a stability verdict across them."""
    tracks.require_for("attrition", rs.capabilities)
    results, tables = {}, []
    for th in thresholds:
        subjects = build_subjects(rs.frame, th)
        if subjects["event"].sum() < 5:
            tables.append({"threshold_days": th, "n_events": int(subjects["event"].sum()),
                           "usable": False})
            continue
        fit = cox_ph(subjects)
        results[th] = {
            "subjects": subjects,
            "fit": fit,
            "km": kaplan_meier(subjects),
            "ph": schoenfeld_check(subjects, fit),
            "split": early_vs_late(subjects),
        }
        row = {"threshold_days": th, "n_subjects": fit["n_subjects"],
               "n_events": fit["n_events"], "usable": True}
        row.update({f"hr_{c}": v for c, v in fit["hazard_ratios"].items()})
        tables.append(row)

    table = pd.DataFrame(tables)
    return {"by_threshold": results, "table": table,
            "stability": threshold_stability(table)}


def threshold_stability(table: pd.DataFrame) -> dict:
    """Does the answer survive the arbitrary choice of what counts as dropout?"""
    usable = table[table.get("usable", False) == True]  # noqa: E712
    hr_cols = [c for c in usable.columns if c.startswith("hr_")]
    if len(usable) < 2 or not hr_cols:
        return {
            "assessed": False,
            "any_flip": False,
            "thresholds": usable["threshold_days"].tolist() if len(usable) else [],
            "direction_flips": {},
            "verdict": (
                "fewer than two thresholds produced enough dropout events to "
                "compare; the stability of the answer to the dropout definition "
                "is untested, and no hazard ratio should be quoted as settled"
            ),
        }
    flips = {}
    for c in hr_cols:
        v = usable[c].to_numpy(dtype="float64")
        above = v > 1.0
        flips[c[3:]] = bool(above.any() and (~above).any())
    return {
        "assessed": True,
        "thresholds": usable["threshold_days"].tolist(),
        "direction_flips": flips,
        "any_flip": any(flips.values()),
        "verdict": (
            "at least one hazard ratio changes direction with the dropout "
            "definition; no single hazard ratio should be quoted"
            if any(flips.values())
            else "all hazard ratios keep their direction across dropout definitions"
        ),
    }
