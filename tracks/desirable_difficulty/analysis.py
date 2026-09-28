"""Track 5: is desirable difficulty visible in observational review logs?

The hypothesis is that a retrieval which was *effortful but successful* leaves a
stronger memory than an easy one. Latency is the only effort proxy in the data,
and it is a confounded one, so the whole design here is about separating three
things that all make responses slow:

1. the item is hard for everyone
2. the learner is slow at everything
3. this particular retrieval was harder than usual for this learner on this item

Only (3) speaks to the hypothesis. The predictor is therefore log latency
residualised against both a learner effect and an item effect, and the headline
specification carries explicit learner and item intercepts so that difficulty
and ability are absorbed rather than left to leak into the coefficient.

Two things this track will not do:

* claim causality. It is observational, and slow responses can equally indicate
  a retrieval that was about to fail. The findings state the randomised
  manipulation that would settle it.
* use naive standard errors. Rows are clustered within learners, so intervals
  come from a bootstrap that resamples whole learners.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from revlogid import grouping, tracks
from revlogid.schema import ReviewSet

EPS = 1e-9
CONTROLS = ("log_interval", "log_review_index", "prior_success_rate")

#: Anki's own grade on the current review, as dummies against "good".
#: Latency is not only a measure of effort; it is also a measure of how close
#: the retrieval came to failing, and a near-failure predicts the next outcome
#: on its own. Without a control for that, a null data-generating process still
#: produces a non-zero coefficient: measured on generated data with nothing
#: planted, the interval excluded zero on 12.5% of replicates against a nominal
#: 5%, and adding learners did not fix it, because the problem is a confound
#: rather than a sample size. With the grade control the rate falls to 6.2%.
GRADE_CONTROLS = ("grade_again", "grade_hard", "grade_easy")

#: Fewest learners a learner-clustered bootstrap will accept. Below this the
#: resample is not a resample.
MIN_BOOTSTRAP_CLUSTERS = 10


def build_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (successful review, its next review of the same item).

    Only successful retrievals are used as the predictor row. A lapse has no
    "effortful but successful" interpretation, and including lapses would make
    the coefficient a mixture of the desirable-difficulty effect and the plain
    fact that failing predicts failing.
    """
    d = df.sort_values(["learner_id", "item_id", "day_offset"], kind="mergesort")
    g = d.groupby(["learner_id", "item_id"], sort=False)
    starts, lengths = grouping.block_starts(
        d["learner_id"].to_numpy(), d["item_id"].to_numpy()
    )
    d = d.assign(
        next_outcome=g["outcome"].shift(-1),
        next_day=g["day_offset"].shift(-1),
        prior_success=grouping.exclusive_cumsum(
            d["outcome"].to_numpy(dtype="float64"), starts, lengths
        ),
        prior_n=grouping.position_within(starts, lengths),
    )
    d = d[
        d["next_outcome"].notna()
        & (d["outcome"] > 0.5)
        & d["latency_ms"].notna()
        & (d["latency_ms"] > 0)
    ].copy()
    d["gap_days"] = (d["next_day"] - d["day_offset"]).astype("float64")
    d = d[d["gap_days"] > 0]
    d["log_latency"] = np.log(d["latency_ms"].astype("float64"))
    d["log_interval"] = np.log1p(d["gap_days"])
    d["log_review_index"] = np.log1p(d["review_index"].astype("float64"))
    d["prior_success_rate"] = (d["prior_success"].fillna(0.0) + 1.0) / (
        d["prior_n"].astype("float64") + 2.0
    )
    rating = d["rating"].astype("Float64")
    d["grade_again"] = (rating == 1).astype("float64")
    d["grade_hard"] = (rating == 2).astype("float64")
    d["grade_easy"] = (rating == 4).astype("float64")
    d["has_grade"] = rating.notna().astype("float64")
    return d.reset_index(drop=True)


def residualise_latency(pairs: pd.DataFrame) -> pd.DataFrame:
    """Add the three latency variants the two specifications need.

    ``latency_resid`` removes the learner mean and the item mean, so it measures
    "slower than usual for this learner on this item". ``latency_raw_z`` keeps
    them, which is what a careless analysis would regress on.
    """
    p = pairs.copy()
    x = p["log_latency"].to_numpy(dtype="float64")
    grand = float(x.mean())
    learner_mean = p.groupby("learner_id")["log_latency"].transform("mean")
    item_mean = p.groupby("item_id")["log_latency"].transform("mean")
    resid = x - learner_mean.to_numpy() - item_mean.to_numpy() + grand
    sd = float(np.std(resid)) or 1.0
    p["latency_resid"] = resid / sd
    p["latency_raw_z"] = (x - grand) / (float(np.std(x)) or 1.0)
    within = p.groupby(["learner_id", "item_id"])["log_latency"].transform("mean")
    p["latency_within_pair"] = (x - within.to_numpy()) / sd
    return p


@dataclass
class EffectModel:
    """Penalised logistic regression with optional learner and item intercepts."""

    predictor: str = "latency_resid"
    absorb: bool = True
    control_for_grade: bool = False
    ridge: float = 1.0
    maxiter: int = 400
    coef_: dict = field(default_factory=dict)
    learner_: dict = field(default_factory=dict)
    item_: dict = field(default_factory=dict)

    @property
    def controls(self) -> tuple[str, ...]:
        return CONTROLS + (GRADE_CONTROLS if self.control_for_grade else ())

    def _design(self, p: pd.DataFrame) -> np.ndarray:
        if self.control_for_grade and not p["has_grade"].any():
            raise ValueError(
                "grade controls requested but this source has no rating column"
            )
        cols = [np.ones(len(p)), p[self.predictor].to_numpy(dtype="float64")]
        cols += [p[c].to_numpy(dtype="float64") for c in self.controls]
        return np.column_stack(cols)

    def fit(self, p: pd.DataFrame) -> "EffectModel":
        x = self._design(p)
        y = p["next_outcome"].to_numpy(dtype="float64")
        learners = pd.Index(pd.unique(p["learner_id"]))
        items = pd.Index(pd.unique(p["item_id"]))
        li = learners.get_indexer(p["learner_id"])
        ii = items.get_indexer(p["item_id"])
        nl, ni = (len(learners), len(items)) if self.absorb else (0, 0)
        k = x.shape[1]

        def split(v):
            return v[:k], v[k : k + nl], v[k + nl :]

        def obj(v):
            beta, ul, ui = split(v)
            eta = x @ beta
            if self.absorb:
                eta = eta + ul[li] + ui[ii]
            p_hat = np.clip(expit(eta), EPS, 1 - EPS)
            nll = -np.sum(y * np.log(p_hat) + (1 - y) * np.log(1 - p_hat))
            pen = self.ridge * (float(ul @ ul) + float(ui @ ui))
            return nll + pen

        def grad(v):
            # Analytic gradient. Without one, L-BFGS estimates it by finite
            # differences at a cost of one full pass per parameter, and there is
            # a parameter for every learner and every item. That cost is what
            # made the 200-replicate bootstrap infeasible at realistic sizes.
            beta, ul, ui = split(v)
            eta = x @ beta
            if self.absorb:
                eta = eta + ul[li] + ui[ii]
            resid = y - expit(eta)
            g = np.zeros_like(v)
            g[:k] = -(x.T @ resid)
            if self.absorb:
                g[k : k + nl] = (
                    -np.bincount(li, weights=resid, minlength=nl)
                    + 2.0 * self.ridge * ul
                )
                g[k + nl :] = (
                    -np.bincount(ii, weights=resid, minlength=ni)
                    + 2.0 * self.ridge * ui
                )
            return g

        v0 = np.zeros(k + nl + ni)
        res = minimize(obj, v0, jac=grad, method="L-BFGS-B",
                       options={"maxiter": self.maxiter})
        beta, ul, ui = split(res.x)
        names = ["intercept", self.predictor, *self.controls]
        self.coef_ = dict(zip(names, beta))
        self.learner_ = dict(zip(learners, ul)) if self.absorb else {}
        self.item_ = dict(zip(items, ui)) if self.absorb else {}
        return self

    @property
    def effect(self) -> float:
        return float(self.coef_[self.predictor])


def cluster_bootstrap(
    pairs: pd.DataFrame,
    predictor: str = "latency_resid",
    absorb: bool = True,
    n_boot: int = 200,
    seed: int = 0,
    control_for_grade: bool = False,
) -> dict:
    """Resample whole learners, not rows.

    A row-level bootstrap would treat one learner's 2,000 reviews as 2,000
    independent draws and produce an interval several times too narrow. This is
    the same independence failure that has shown up in every prior repo, in its
    standard-error form.
    """
    learners = pairs["learner_id"].unique()
    if len(learners) < MIN_BOOTSTRAP_CLUSTERS:
        # Second line of defence behind the track registry. With one learner
        # every resample is the same person, so the interval collapses to a
        # point and `excludes_zero` becomes trivially True: a confident
        # significant finding from a degenerate resample. Measured on a real
        # single-learner export before this guard existed, the reported interval
        # was exactly [-0.175, -0.175].
        raise ValueError(
            f"a learner-clustered bootstrap needs at least "
            f"{MIN_BOOTSTRAP_CLUSTERS} learners to resample; this data has "
            f"{len(learners)}. With fewer, every replicate is the same person "
            "and the interval collapses to a point."
        )
    point = (
        EffectModel(predictor=predictor, absorb=absorb,
                    control_for_grade=control_for_grade)
        .fit(pairs)
        .effect
    )
    # positional index per learner, so a resample is one concatenate rather than
    # a few hundred small DataFrame copies
    pos = {
        learner: np.flatnonzero((pairs["learner_id"] == learner).to_numpy())
        for learner in learners
    }
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        pick = rng.choice(len(learners), size=len(learners), replace=True)
        idx = np.concatenate([pos[learners[j]] for j in pick])
        boot = pairs.iloc[idx].reset_index(drop=True)
        # a resampled learner appears several times; relabel the copies so the
        # absorbed learner intercept is not shared across duplicate draws
        rep = np.concatenate(
            [np.full(len(pos[learners[j]]), r) for r, j in enumerate(pick)]
        )
        boot["learner_id"] = rep
        try:
            draws.append(
                EffectModel(
                    predictor=predictor, absorb=absorb, maxiter=150,
                    control_for_grade=control_for_grade,
                ).fit(boot).effect
            )
        except Exception:  # a degenerate resample is dropped, and counted
            continue
    draws_a = np.asarray(draws)
    lo, hi = np.percentile(draws_a, [2.5, 97.5]) if len(draws_a) > 10 else (np.nan,) * 2
    return {
        "predictor": predictor,
        "absorb_learner_item": absorb,
        "controls_for_grade": bool(control_for_grade),
        "coefficient": point,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_boot": int(len(draws_a)),
        "n_learners": int(len(learners)),
        "n_pairs": int(len(pairs)),
        "excludes_zero": bool(np.isfinite(lo) and (lo > 0 or hi < 0)),
    }


def run(rs: ReviewSet, n_boot: int = 200, seed: int = 0) -> pd.DataFrame:
    """Both specifications, side by side. Reporting only one is the failure mode."""
    tracks.require_for("desirable-difficulty", rs.capabilities)
    pairs = residualise_latency(build_pairs(rs.frame))
    if len(pairs) < 200:
        raise ValueError(f"only {len(pairs)} usable review pairs; too thin to fit")
    has_grade = bool(pairs["has_grade"].any())
    rows = [
        cluster_bootstrap(pairs, "latency_resid", True, n_boot, seed,
                          control_for_grade=has_grade),
        cluster_bootstrap(pairs, "latency_resid", True, n_boot, seed),
        cluster_bootstrap(pairs, "latency_within_pair", True, n_boot, seed),
        cluster_bootstrap(pairs, "latency_raw_z", False, n_boot, seed),
    ]
    out = pd.DataFrame(rows)
    out["specification"] = [
        "headline: learner and item absorbed, residualised latency, grade "
        "controlled" + ("" if has_grade else " (NO GRADE IN SOURCE)"),
        "no grade control - retains the near-failure confound, shown for contrast",
        "within-pair (deviation from this learner-item's own mean)",
        "between-item (raw latency, nothing absorbed) - confounded, shown for contrast",
    ]
    return out


def verdict(results: pd.DataFrame) -> dict:
    """The headline, phrased so that a null is a result rather than a failure."""
    within = results.iloc[0]
    between = results.iloc[3]
    return {
        "within_item_coefficient": float(within["coefficient"]),
        "within_item_ci": (float(within["ci_low"]), float(within["ci_high"])),
        "detectable": bool(within["excludes_zero"]),
        "direction": (
            "consistent with desirable difficulty"
            if within["coefficient"] > 0
            else "opposite to desirable difficulty"
        ),
        "confounded_estimate_differs": bool(
            np.sign(between["coefficient"]) != np.sign(within["coefficient"])
            or abs(between["coefficient"] - within["coefficient"]) > 0.05
        ),
        "grade_controlled": bool(within.get("controls_for_grade", False)),
        "note": (
            "observational; a slow response can equally mark a retrieval that was "
            "about to fail, which is why the headline specification controls for "
            "the learner's own grade. No causal claim is made."
        ),
    }
