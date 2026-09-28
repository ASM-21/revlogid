"""Track 9: generic checks for re-deriving a claim by an independent route.

These are not bespoke to any one track. Each encodes an error family that has
actually shipped in a previous repo, so the audit is a check for known failure
modes rather than a general gesture at rigour.

1. **Aggregation conflation.** A statistic computed on group means is quoted as
   if it were computed on individual observations. Averaging inside a group
   removes within-group variation, so the aggregated version is systematically
   larger. A previous repo overstated a correlation by up to 3.9x this way.
   :func:`aggregation_ratio`

2. **Pseudo-replication.** A comparison whose arms turn out to rest on very few
   independent units. :func:`replication_audit`

3. **Unstable sign.** An effect whose direction changes with the seed, the
   replicate count, or the subsample size, reported as a point estimate.
   :func:`three_way_verdict` replaces the point estimate with a negligible band
   and a holds / negligible / reversed verdict.

4. **Assumption dependence.** A conclusion that is really a statement about a
   modelling choice. :func:`assumption_sweep`
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd

NEGLIGIBLE = 0.005


@dataclass
class AuditResult:
    claim: str
    verdict: str  # "holds" | "qualified" | "fails"
    original: float | None
    rederived: float | None
    detail: str
    evidence: dict = field(default_factory=dict)

    def row(self) -> dict:
        return {
            "claim": self.claim,
            "verdict": self.verdict,
            "original": self.original,
            "rederived": self.rederived,
            "detail": self.detail,
        }


# --------------------------------------------------------------------------
# 1. aggregation conflation
# --------------------------------------------------------------------------


def aggregation_ratio(
    df: pd.DataFrame, x: str, y: str, group: str
) -> dict:
    """Correlation on individual rows versus on group means.

    Both are legitimate statistics; quoting one as the other is not. The
    operationally relevant version is almost always the row-level one, because a
    scheduler, a learner, or a machine faces individual events rather than group
    averages.
    """
    rows = df[[x, y, group]].dropna()
    if len(rows) < 10 or rows[group].nunique() < 3:
        return {"assessable": False, "reason": "too few rows or groups"}
    row_r = float(np.corrcoef(rows[x], rows[y])[0, 1])
    means = rows.groupby(group)[[x, y]].mean()
    agg_r = float(np.corrcoef(means[x], means[y])[0, 1])
    factor = abs(agg_r) / abs(row_r) if abs(row_r) > 1e-9 else float("inf")
    return {
        "assessable": True,
        "row_level_r": row_r,
        "aggregated_r": agg_r,
        "overstatement_factor": factor,
        "n_rows": int(len(rows)),
        "n_groups": int(rows[group].nunique()),
        "conflated": bool(factor > 1.2 or np.sign(agg_r) != np.sign(row_r)),
        "note": (
            "the row-level figure is the operationally relevant one; aggregating "
            "removes within-group variation and inflates the association"
        ),
    }


# --------------------------------------------------------------------------
# 2. pseudo-replication
# --------------------------------------------------------------------------


def replication_audit(
    df: pd.DataFrame, arm_col: str, group: str = "learner_id", min_groups: int = 2
) -> dict:
    """How many independent units back each arm of a comparison."""
    counts = df.groupby(arm_col)[group].nunique().to_dict()
    weak = {k: v for k, v in counts.items() if v < min_groups}
    return {
        "groups_per_arm": {str(k): int(v) for k, v in counts.items()},
        "underpowered_arms": {str(k): int(v) for k, v in weak.items()},
        "replicated": not weak,
        "note": (
            "an arm backed by one unit is one observation, however many rows it "
            "contributed"
        ),
    }


# --------------------------------------------------------------------------
# 3. unstable sign
# --------------------------------------------------------------------------


def three_way_verdict(
    estimates: Sequence[float], negligible: float = NEGLIGIBLE
) -> dict:
    """holds / negligible / reversed, instead of a point estimate.

    A difference smaller than ``negligible`` in absolute value is not a
    direction, it is a tie. Classifying a tie as a sign flip is how a previous
    repo reported a spurious seasonal reversal that was really replicate noise.
    """
    e = np.asarray(list(estimates), dtype="float64")
    e = e[np.isfinite(e)]
    if len(e) == 0:
        return {"verdict": "unassessable", "n": 0}
    positive = e > negligible
    negative = e < -negligible
    if positive.all():
        verdict = "holds positive"
    elif negative.all():
        verdict = "holds negative"
    elif not positive.any() and not negative.any():
        verdict = "negligible"
    else:
        verdict = "reversed"
    return {
        "verdict": verdict,
        "n": int(len(e)),
        "mean": float(e.mean()),
        "min": float(e.min()),
        "max": float(e.max()),
        "negligible_band": negligible,
        "estimates": [float(v) for v in e],
    }


def seed_sweep(
    fn: Callable[[int], float], seeds: Iterable[int] = (0, 1, 2, 3, 4),
    negligible: float = NEGLIGIBLE,
) -> dict:
    """Rerun an estimate under several seeds and classify the result."""
    values = []
    for s in seeds:
        try:
            values.append(float(fn(s)))
        except Exception as exc:  # a failing seed is evidence, not an error
            values.append(float("nan"))
            _ = exc
    out = three_way_verdict(values, negligible)
    out["failed_seeds"] = int(np.sum(~np.isfinite(np.asarray(values))))
    return out


def sample_size_sweep(
    fn: Callable[[int], float], sizes: Sequence[int], negligible: float = NEGLIGIBLE
) -> dict:
    """Rerun at several sample sizes. A sign that moves with n is not an effect."""
    values = [float(fn(n)) for n in sizes]
    out = three_way_verdict(values, negligible)
    out["sizes"] = list(sizes)
    return out


# --------------------------------------------------------------------------
# 4. assumption dependence
# --------------------------------------------------------------------------


def assumption_sweep(
    results: pd.DataFrame, value_col: str, assumption_col: str,
    negligible: float = NEGLIGIBLE
) -> dict:
    """Is the conclusion about the world, or about the assumption?"""
    v = three_way_verdict(results[value_col].to_numpy(dtype="float64"), negligible)
    v["assumption"] = assumption_col
    v["by_assumption"] = dict(
        zip(results[assumption_col].astype(str), results[value_col].astype(float))
    )
    v["conclusion_is_about_the_assumption"] = v["verdict"] == "reversed"
    return v


# --------------------------------------------------------------------------
# grading
# --------------------------------------------------------------------------


def grade(claim: str, sweep: dict, original: float | None = None) -> AuditResult:
    """Turn a sweep into a holds / qualified / fails verdict."""
    v = sweep.get("verdict", "unassessable")
    if v in ("holds positive", "holds negative"):
        verdict, detail = "holds", f"same direction across {sweep['n']} re-derivations"
    elif v == "negligible":
        verdict, detail = (
            "qualified",
            f"every re-derivation falls inside the negligible band "
            f"(+/-{sweep.get('negligible_band', NEGLIGIBLE)}); report a tie, "
            "not a direction",
        )
    elif v == "reversed":
        verdict, detail = (
            "fails",
            "direction changes across re-derivations; the point estimate should "
            "be withdrawn and replaced with the band",
        )
    else:
        verdict, detail = "qualified", "could not be re-derived; treat as unverified"
    return AuditResult(
        claim=claim,
        verdict=verdict,
        original=original,
        rederived=sweep.get("mean"),
        detail=detail,
        evidence=sweep,
    )


def audit_table(results: Sequence[AuditResult]) -> pd.DataFrame:
    return pd.DataFrame([r.row() for r in results])


def summary_line(results: Sequence[AuditResult]) -> str:
    counts = pd.Series([r.verdict for r in results]).value_counts().to_dict()
    return (
        f"{counts.get('holds', 0)} hold, {counts.get('qualified', 0)} qualified, "
        f"{counts.get('fails', 0)} fail"
    )
