"""Track 6: does reviewing similar items close together depress retention?

Two halves, and they are not equally viable.

**Interference.** For each review, measure how similar the items reviewed nearby
in the same session were, then ask whether that predicts lower recall once
learner ability, item difficulty, interval and session position are absorbed.

The confound that makes a naive version of this worthless: **which items appear
together in a session is chosen by the scheduler, not by chance.** Items due at
the same time share a history, and a shared history predicts recall on its own.
So the coefficient is compared against a permutation null that reshuffles which
items occupy which session slots within a learner, holding session sizes and the
item's own history fixed. If the observed coefficient sits inside the
permutation distribution, there is no interference signal beyond scheduling.

**Transfer.** For learners studying more than one language, does prior exposure
to a similar lexeme in course A predict better recall in course B? On a
two-week window the qualifying population is likely tiny, so
:func:`transfer_power` counts it *before* anything is fitted, and
:func:`run` drops the half rather than reporting a noisy estimate.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from revlogid import grouping, tracks
from revlogid.schema import ReviewSet, epoch_seconds

from .similarity import CHANNELS, SimilarityTable

EPS = 1e-9
SESSION_GAP_HOURS = 1.0
MIN_TRANSFER_LEARNERS = 30
CONTROLS = (
    "log_elapsed",
    "log_review_index",
    "prior_success_rate",
    "session_position",
    "log_session_length",
)


def build_sessions(df: pd.DataFrame) -> pd.DataFrame:
    """Session id, position and length, plus the causal history controls."""
    d = df.copy()
    if d["wall_clock_utc"].isna().all():
        raise ValueError(
            "session structure needs a wall clock; this source does not have one"
        )
    d["_t"] = epoch_seconds(d["wall_clock_utc"])
    d = d.sort_values(["learner_id", "_t"], kind="mergesort")
    gap = d.groupby("learner_id")["_t"].diff()
    new = gap.isna() | (gap > SESSION_GAP_HOURS * 3600.0)
    d["session_id"] = new.groupby(d["learner_id"]).cumsum()
    d["session_position"] = d.groupby(["learner_id", "session_id"]).cumcount()
    d["log_session_length"] = np.log1p(
        d.groupby(["learner_id", "session_id"])["session_position"].transform("max") + 1
    )

    d = d.sort_values(["learner_id", "item_id", "day_offset"], kind="mergesort")
    starts, lengths = grouping.block_starts(
        d["learner_id"].to_numpy(), d["item_id"].to_numpy()
    )
    prior_k = grouping.exclusive_cumsum(
        d["outcome"].to_numpy(dtype="float64"), starts, lengths
    )
    prior_n = grouping.position_within(starts, lengths)
    d["log_elapsed"] = np.log1p(
        np.nan_to_num(d["elapsed_days"].to_numpy(dtype="float64"), nan=0.0)
    )
    d["log_review_index"] = np.log1p(
        d["review_index"].to_numpy(dtype="float64") - 1.0
    )
    d["prior_success_rate"] = (prior_k + 1.0) / (prior_n + 2.0)
    return d.sort_values(
        ["learner_id", "session_id", "session_position"], kind="mergesort"
    ).drop(columns=["_t"])


def neighbour_features(
    sessions: pd.DataFrame,
    table: SimilarityTable,
    channel: str = "orthographic",
    window: int = 3,
) -> pd.DataFrame:
    """Similarity to the items reviewed within ``window`` slots in the same session."""
    d = sessions.sort_values(
        ["learner_id", "session_id", "session_position"], kind="mergesort"
    ).copy()
    max_sim = np.zeros(len(d))
    mean_sim = np.zeros(len(d))
    n_neighbours = np.zeros(len(d))

    start = 0
    items = d["item_id"].to_numpy()
    keys = list(zip(d["learner_id"].to_numpy(), d["session_id"].to_numpy()))
    for end in range(1, len(d) + 1):
        if end < len(d) and keys[end] == keys[start]:
            continue
        block = items[start:end]
        for offset in range(len(block)):
            lo = max(0, offset - window)
            hi = min(len(block), offset + window + 1)
            others = np.concatenate([block[lo:offset], block[offset + 1 : hi]])
            mx, mn = table.neighbour_similarity(block[offset], others, channel)
            max_sim[start + offset] = mx
            mean_sim[start + offset] = mn
            n_neighbours[start + offset] = len(others)
        start = end

    d[f"{channel}_max"] = max_sim
    d[f"{channel}_mean"] = mean_sim
    d["n_neighbours"] = n_neighbours
    return d


@dataclass
class AbsorbedLogit:
    """Binomial logistic with ridge-penalised learner and item intercepts.

    Absorbing both is what separates "this item is hard" and "this learner is
    weak" from the effect of what happened to sit next to it in the session.
    """

    predictor: str
    ridge: float = 1.0
    maxiter: int = 400
    coef_: dict = field(default_factory=dict)

    def fit(self, d: pd.DataFrame) -> "AbsorbedLogit":
        cols = [np.ones(len(d)), d[self.predictor].to_numpy(dtype="float64")]
        cols += [d[c].to_numpy(dtype="float64") for c in CONTROLS]
        x = np.column_stack(cols)
        n = d["trials"].to_numpy(dtype="float64")
        k = np.clip(d["outcome"].to_numpy(dtype="float64"), 0, 1) * n

        learners = pd.Index(pd.unique(d["learner_id"]))
        items = pd.Index(pd.unique(d["item_id"]))
        li = learners.get_indexer(d["learner_id"])
        ii = items.get_indexer(d["item_id"])
        nl, ni, p = len(learners), len(items), x.shape[1]

        def obj(v):
            beta, ul, ui = v[:p], v[p : p + nl], v[p + nl :]
            q = np.clip(expit(x @ beta + ul[li] + ui[ii]), EPS, 1 - EPS)
            nll = -np.sum(k * np.log(q) + (n - k) * np.log(1 - q))
            return nll + self.ridge * (float(ul @ ul) + float(ui @ ui))

        def grad(v):
            # Analytic gradient. Without one, L-BFGS estimates it by finite
            # differences at a cost of one full pass per parameter, and there is
            # a parameter for every learner and every item. That cost is what
            # made the bootstrap infeasible at realistic sizes.
            beta, ul, ui = v[:p], v[p : p + nl], v[p + nl :]
            resid = k - n * expit(x @ beta + ul[li] + ui[ii])
            g = np.zeros_like(v)
            g[:p] = -(x.T @ resid)
            g[p : p + nl] = (
                -np.bincount(li, weights=resid, minlength=nl) + 2.0 * self.ridge * ul
            )
            g[p + nl :] = (
                -np.bincount(ii, weights=resid, minlength=ni) + 2.0 * self.ridge * ui
            )
            return g

        res = minimize(obj, np.zeros(p + nl + ni), jac=grad, method="L-BFGS-B",
                       options={"maxiter": self.maxiter})
        self.coef_ = dict(
            zip(["intercept", self.predictor, *CONTROLS], res.x[:p])
        )
        return self

    @property
    def effect(self) -> float:
        return float(self.coef_[self.predictor])


def permutation_null(
    features: pd.DataFrame,
    table: SimilarityTable,
    channel: str = "orthographic",
    window: int = 3,
    n_perm: int = 30,
    seed: int = 0,
) -> dict:
    """Reshuffle which items occupy which session slots, within each learner.

    The permutation keeps every learner's session sizes, every item's own review
    history and every control untouched. Only co-occurrence is randomised, which
    is precisely the thing the scheduler determined and the hypothesis is about.
    """
    predictor = f"{channel}_max"
    observed = AbsorbedLogit(predictor, maxiter=200).fit(features).effect
    rng = np.random.default_rng(seed)
    draws = []
    base = features.copy()
    for _ in range(n_perm):
        shuffled = base.copy()
        shuffled["item_id"] = (
            base.groupby("learner_id")["item_id"]
            .transform(lambda s: rng.permutation(s.to_numpy()))
        )
        perm = neighbour_features(shuffled, table, channel=channel, window=window)
        # the item's own identity moved, so put the real one back for the
        # absorbed item intercept; only the neighbour feature is permuted
        perm["item_id"] = base.sort_values(
            ["learner_id", "session_id", "session_position"], kind="mergesort"
        )["item_id"].to_numpy()
        try:
            draws.append(AbsorbedLogit(predictor, maxiter=200).fit(perm).effect)
        except Exception:
            continue
    d = np.asarray(draws, dtype="float64")
    if len(d) < 5:
        return {"assessable": False, "observed": observed, "n_perm": int(len(d))}
    p_two_sided = float(np.mean(np.abs(d - d.mean()) >= abs(observed - d.mean())))
    return {
        "assessable": True,
        "channel": channel,
        "observed": observed,
        "null_mean": float(d.mean()),
        "null_sd": float(d.std(ddof=1)),
        "p_value": p_two_sided,
        "n_perm": int(len(d)),
        "beyond_scheduling": bool(p_two_sided < 0.05),
        "note": (
            "co-occurrence in a session is chosen by the scheduler, so the "
            "permutation null is the only thing that separates interference from "
            "shared scheduling history"
        ),
    }


def transfer_power(df: pd.DataFrame, min_learners: int = MIN_TRANSFER_LEARNERS) -> dict:
    """Count the qualifying population before fitting anything.

    Reporting a transfer estimate from a handful of learners would be noise
    dressed as a finding, so the count decides whether the half runs at all.
    """
    per_learner = df.groupby("learner_id")["group_id"].nunique()
    multi = per_learner[per_learner > 1]
    rows = int(df[df["learner_id"].isin(multi.index)].shape[0])
    return {
        "learners_total": int(len(per_learner)),
        "learners_multi_course": int(len(multi)),
        "rows_from_multi_course_learners": rows,
        "minimum_required": min_learners,
        "powered": bool(len(multi) >= min_learners),
        "note": (
            "a two-week window rarely contains many learners studying two courses; "
            "this count is computed before any model is fitted so the half can be "
            "dropped rather than reported noisily"
        ),
    }


def cross_course_exposure(
    sessions: pd.DataFrame,
    table: SimilarityTable,
    channel: str = "orthographic",
    max_vocab: int = 60,
) -> pd.DataFrame:
    """Similarity to what the learner already saw in a *different* course.

    For each review, look back over that learner's history in every other course
    and take the highest similarity to anything reviewed strictly earlier. Zero
    when the learner has no prior exposure in another course, which is most
    rows.

    Strictly earlier matters: including the same timestamp would let a lexeme
    "transfer" from a review that had not happened yet. ``max_vocab`` caps the
    look-back to the most recent items per course, which bounds the cost without
    changing the measure much, since the maximum over a similarity set is
    dominated by its nearest member.
    """
    d = sessions.sort_values(["learner_id", "wall_clock_utc"], kind="mergesort").copy()
    cross_max = np.zeros(len(d))
    has_prior = np.zeros(len(d), dtype=bool)

    start = 0
    learners = d["learner_id"].to_numpy()
    items = d["item_id"].to_numpy()
    courses = d["group_id"].astype("string").to_numpy()
    for end in range(1, len(d) + 1):
        if end < len(d) and learners[end] == learners[start]:
            continue
        seen: dict[str, list[int]] = {}
        for i in range(start, end):
            course = courses[i]
            others = [
                it
                for c, vocab in seen.items()
                if c != course
                for it in vocab[-max_vocab:]
            ]
            if others:
                has_prior[i] = True
                cross_max[i], _ = table.neighbour_similarity(
                    items[i], others, channel
                )
            seen.setdefault(course, []).append(int(items[i]))
        start = end

    d[f"cross_{channel}_max"] = cross_max
    d["has_cross_course_history"] = has_prior
    return d


def transfer_effect(
    sessions: pd.DataFrame,
    table: SimilarityTable,
    channel: str = "orthographic",
    n_perm: int = 20,
    seed: int = 0,
    max_vocab: int = 60,
) -> dict:
    """Does prior exposure to a similar lexeme in another course help?

    The null permutes *which learner's* other-course vocabulary is used, holding
    each learner's own reviews, controls and item identities fixed. That is the
    right null here because learners who study two courses are not a random
    sample: they are more committed, and more committed learners recall better
    for reasons that have nothing to do with transfer. Permuting the vocabulary
    rather than the outcome removes the transfer signal while leaving the
    selection effect in place on both sides of the comparison.
    """
    feats = cross_course_exposure(sessions, table, channel, max_vocab)
    eligible = feats[feats["has_cross_course_history"]]
    predictor = f"cross_{channel}_max"
    if len(eligible) < 200 or eligible[predictor].std() < 1e-9:
        return {
            "assessable": False,
            "reason": (
                f"only {len(eligible)} reviews follow prior exposure in another "
                "course, or the similarity has no variation"
            ),
            "n_eligible_rows": int(len(eligible)),
        }

    observed = AbsorbedLogit(predictor, maxiter=200).fit(feats).effect
    rng = np.random.default_rng(seed)
    learners = feats["learner_id"].to_numpy()
    uniq = pd.unique(learners)
    draws, feature_similarity = [], []
    real_feature = feats[predictor].to_numpy(dtype="float64")
    for _ in range(n_perm):
        mapping = dict(zip(uniq, rng.permutation(uniq)))
        donor = feats.copy()
        donor["learner_id"] = [mapping[x] for x in learners]
        shuffled = cross_course_exposure(donor, table, channel, max_vocab)
        shuffled["learner_id"] = learners  # own reviews back, donor vocabulary
        perm_feature = shuffled[predictor].to_numpy(dtype="float64")
        if real_feature.std() > 1e-9 and perm_feature.std() > 1e-9:
            feature_similarity.append(
                float(np.corrcoef(real_feature, perm_feature)[0, 1])
            )
        try:
            draws.append(AbsorbedLogit(predictor, maxiter=200).fit(shuffled).effect)
        except Exception:
            continue
    arr = np.asarray(draws, dtype="float64")
    if len(arr) < 5:
        return {
            "assessable": False,
            "reason": "too few usable permutations",
            "observed": observed,
            "n_perm": int(len(arr)),
            "n_eligible_rows": int(len(eligible)),
        }

    # Identifiability. The null only removes the transfer signal if a donor's
    # other-course vocabulary actually differs from the learner's own. Where
    # everyone studying a second course sees roughly the same words, the
    # permuted feature is a copy of the real one, the null absorbs the effect,
    # and the test returns a large p-value that means "cannot tell" rather than
    # "no effect". Those two answers are not interchangeable, so the design is
    # checked rather than assumed.
    overlap = float(np.mean(feature_similarity)) if feature_similarity else float("nan")
    if np.isfinite(overlap) and overlap > 0.9:
        return {
            "assessable": False,
            "identifiable": False,
            "channel": channel,
            "observed": observed,
            "permuted_feature_correlation": overlap,
            "n_eligible_rows": int(len(eligible)),
            "reason": (
                f"a donor learner's other-course vocabulary correlates {overlap:.2f} "
                "with the learner's own, so permuting it does not remove the "
                "transfer signal. The design is not identified on this data and "
                "no p-value from it would mean anything. This is a statement "
                "about the population, not a null result."
            ),
        }
    p_two_sided = float(np.mean(np.abs(arr - arr.mean()) >= abs(observed - arr.mean())))
    return {
        "assessable": True,
        "channel": channel,
        "observed": observed,
        "null_mean": float(arr.mean()),
        "null_sd": float(arr.std(ddof=1)),
        "p_value": p_two_sided,
        "n_perm": int(len(arr)),
        "n_eligible_rows": int(len(eligible)),
        "beyond_selection": bool(p_two_sided < 0.05),
        "direction": "helps" if observed > 0 else "hurts",
        "identifiable": True,
        "permuted_feature_correlation": overlap,
    }


def run(
    rs: ReviewSet,
    channels: tuple[str, ...] = CHANNELS,
    window: int = 3,
    n_perm: int = 30,
    seed: int = 0,
) -> dict:
    """Both halves, with the transfer half dropped when it is underpowered."""
    tracks.require_for("interference", rs.capabilities)
    table = SimilarityTable.from_frame(rs.frame)
    parsed = table.parsed_fraction()
    sessions = build_sessions(rs.frame)

    results = []
    for channel in channels:
        feats = neighbour_features(sessions, table, channel=channel, window=window)
        if feats[f"{channel}_max"].std() < 1e-9:
            results.append(
                {
                    "channel": channel,
                    "assessable": False,
                    "reason": "neighbour similarity has no variation on this channel",
                }
            )
            continue
        null = permutation_null(feats, table, channel=channel, window=window,
                               n_perm=n_perm, seed=seed)
        row = {"channel": channel, "assessable": null.get("assessable", False)}
        row.update({k: v for k, v in null.items() if k not in ("channel", "note")})
        results.append(row)

    power = transfer_power(rs.frame)
    if power["powered"]:
        transfer = transfer_effect(
            sessions, table, channel=channels[0], n_perm=max(n_perm // 2, 5),
            seed=seed,
        )
        transfer_status = (
            "run"
            if transfer.get("assessable")
            else f"attempted but not assessable: {transfer.get('reason', 'unknown')}"
        )
    else:
        transfer = {
            "assessable": False,
            "reason": (
                f"only {power['learners_multi_course']} learners study more than "
                f"one course, against a minimum of {power['minimum_required']}"
            ),
        }
        transfer_status = "dropped: too few multi-course learners to estimate anything"

    return {
        "interference": pd.DataFrame(results),
        "transfer_power": power,
        "transfer_result": transfer,
        "transfer": transfer_status,
        "parsed_lexeme_fraction": parsed,
        "window": window,
        "n_sessions": int(sessions.groupby(["learner_id", "session_id"]).ngroups),
    }


def verdict(out: dict) -> dict:
    """Headline phrased so that "no signal beyond scheduling" is a result."""
    df = out["interference"]
    usable = df[df["assessable"] == True]  # noqa: E712
    if usable.empty:
        return {"detectable": False,
                "summary": "no channel produced an assessable estimate"}
    beyond = usable[usable["beyond_scheduling"] == True]  # noqa: E712
    best = usable.sort_values("p_value").iloc[0]
    return {
        "detectable": bool(len(beyond)),
        "channels_beyond_scheduling": beyond["channel"].tolist(),
        "strongest_channel": str(best["channel"]),
        "strongest_coefficient": float(best["observed"]),
        "strongest_p_value": float(best["p_value"]),
        "summary": (
            f"{len(beyond)} of {len(usable)} similarity channels show an effect "
            "beyond what reshuffling session co-occurrence produces"
            if len(beyond)
            else "no similarity channel shows an effect beyond what reshuffling "
            "session co-occurrence produces; the apparent association is "
            "scheduling, not interference"
        ),
    }
