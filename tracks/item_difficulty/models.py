"""Item difficulty models for track 4.

The question is whether IRT and BKT beat cheap heuristics at predicting the next
response. The heuristics are not strawmen: per-item historical success rate is
what any production system already has, and lexeme frequency plus length is what
a linguist would reach for without fitting anything.

Two things govern every model here.

**Trials weighting.** The Duolingo outcome is `k` correct out of `session_seen`
exercises. Every likelihood in this module is binomial over ``trials``. Treating
a row as one Bernoulli draw discards the denominator, so a 1-of-1 session and a
6-of-6 session get equal weight and the standard errors come out too small.
:func:`fit_all` asserts the weighted and unweighted fits differ, so this cannot
regress silently.

**No corpus leakage.** Frequency is a property of the corpus, and the corpus is
the dataset. Counting lexeme occurrences over the whole frame and then
evaluating on a held-out fold leaks the test set into a feature. Every
corpus-derived feature here is computed inside ``fit`` on the training rows
only, and unseen items at predict time fall back to an explicit default.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

EPS = 1e-9


def _bits(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Successes and trials per row, as binomial counts."""
    n = df["trials"].to_numpy(dtype="float64")
    k = np.clip(df["outcome"].to_numpy(dtype="float64"), 0.0, 1.0) * n
    return k, n


def _binom_nll(k: np.ndarray, n: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, EPS, 1.0 - EPS)
    return float(-np.sum(k * np.log(p) + (n - k) * np.log(1.0 - p)))


class Model:
    name = "model"

    def fit(self, df: pd.DataFrame) -> "Model":
        raise NotImplementedError

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    @property
    def label(self) -> str:
        return self.name


# --------------------------------------------------------------------------
# baselines
# --------------------------------------------------------------------------


@dataclass
class GlobalRate(Model):
    """Predict the training base rate for everything. The floor."""

    name: str = "global-rate"
    rate_: float = 0.5

    def fit(self, df):
        k, n = _bits(df)
        self.rate_ = float(k.sum() / max(n.sum(), 1.0))
        return self

    def predict(self, df):
        return np.full(len(df), self.rate_)


@dataclass
class ItemRate(Model):
    """Per-item historical success rate, shrunk toward the global rate.

    Shrinkage is not cosmetic. A lexeme seen five times in training would
    otherwise get a rate of 0 or 1 and dominate the log-loss on the held-out
    fold. ``prior_strength`` is the number of pseudo-exercises of the global
    rate mixed in.
    """

    prior_strength: float = 20.0
    name: str = "item-rate"
    rate_: dict = field(default_factory=dict)
    global_: float = 0.5

    def fit(self, df):
        k, n = _bits(df)
        self.global_ = float(k.sum() / max(n.sum(), 1.0))
        g = pd.DataFrame({"item": df["item_id"].to_numpy(), "k": k, "n": n}).groupby(
            "item"
        ).sum()
        smoothed = (g["k"] + self.prior_strength * self.global_) / (
            g["n"] + self.prior_strength
        )
        self.rate_ = smoothed.to_dict()
        return self

    def predict(self, df):
        return (
            df["item_id"].map(self.rate_).fillna(self.global_).to_numpy(dtype="float64")
        )


@dataclass
class LexicalBaseline(Model):
    """Logistic model on lexeme frequency rank, surface length, and prior history.

    Frequency is computed from the training rows only. Items unseen in training
    get the median training rank, which is the honest default: at predict time
    you would not know their frequency either.
    """

    name: str = "lexical"
    coef_: np.ndarray | None = None
    freq_: dict = field(default_factory=dict)
    length_: dict = field(default_factory=dict)
    default_rank_: float = 0.5

    def _features(self, df: pd.DataFrame) -> np.ndarray:
        rank = (
            df["item_id"].map(self.freq_).fillna(self.default_rank_).to_numpy("float64")
        )
        # surface length is a property of the item, so compute it once per item
        # rather than once per row; string ops over millions of rows are not free
        if not self.length_:
            uniq = df[["item_id", "item_text"]].drop_duplicates("item_id")
            self.length_ = {
                int(i): float(len(str(t).split("/", 1)[0])) if isinstance(t, str) else 0.0
                for i, t in zip(uniq["item_id"], uniq["item_text"])
            }
        length = df["item_id"].map(self.length_).fillna(0.0).to_numpy(dtype="float64")
        prior = _prior_rate(df)
        return np.column_stack(
            [np.ones(len(df)), rank, np.log1p(length), prior]
        )

    def fit(self, df):
        if df["item_text"].isna().all():
            raise ValueError(
                "lexical baseline needs item_text; this source is anonymised"
            )
        counts = (
            pd.DataFrame({"item": df["item_id"], "n": df["trials"]})
            .groupby("item")["n"]
            .sum()
            .sort_values(ascending=False)
        )
        # normalised rank in [0, 1]: 0 is the most frequent lexeme in training
        self.freq_ = {
            item: i / max(len(counts) - 1, 1) for i, item in enumerate(counts.index)
        }
        self.default_rank_ = 0.5

        x = self._features(df)
        k, n = _bits(df)

        def obj(b):
            return _binom_nll(k, n, expit(x @ b)) + 1e-3 * float(b @ b)

        res = minimize(obj, np.zeros(x.shape[1]), method="L-BFGS-B",
                       options={"maxiter": 300})
        self.coef_ = res.x
        return self

    def predict(self, df):
        if self.coef_ is None:
            raise RuntimeError("lexical baseline is not fitted")
        return expit(self._features(df) @ self.coef_)


def _prior_rate(df: pd.DataFrame) -> np.ndarray:
    """Causal per-(learner, item) prior success rate, 0.5 before any history.

    Implemented with block cumulative sums rather than a grouped
    ``transform(lambda ...)``. The lambda form runs Python once per group, and
    there is a group for every learner-item pair, which made this single feature
    the slowest thing in the track by an order of magnitude. Sorting puts each
    pair in one contiguous block, so the running totals are a global cumsum
    minus the value at the block start. Identical arithmetic, no Python loop.
    """
    d = df.sort_values(["learner_id", "item_id", "day_offset"], kind="mergesort")
    k, n = _bits(d)
    learner = d["learner_id"].to_numpy()
    item = d["item_id"].to_numpy()
    new_block = np.r_[True, (learner[1:] != learner[:-1]) | (item[1:] != item[:-1])]
    starts = np.flatnonzero(new_block)
    lengths = np.diff(np.r_[starts, len(d)])

    def exclusive_cumsum(v: np.ndarray) -> np.ndarray:
        c = np.cumsum(v)
        base = np.repeat(c[starts] - v[starts], lengths)
        return c - v - base

    rate = (exclusive_cumsum(k) + 1.0) / (exclusive_cumsum(n) + 2.0)
    return pd.Series(rate, index=d.index).reindex(df.index).to_numpy(dtype="float64")


# --------------------------------------------------------------------------
# IRT
# --------------------------------------------------------------------------


@dataclass
class IRT(Model):
    """1PL (Rasch) or 2PL item response model with ridge-penalised parameters.

    p = sigmoid(mu + a_item * (theta_learner - b_item)), with a fixed at 1 for
    1PL.

    ``mu`` is a free global intercept and is deliberately left out of the ridge
    penalty. Without it, shrinking b toward 0 shrinks predictions toward 0.5
    rather than toward the base rate, which on data with 69% mean accuracy makes
    the model lose to a constant. That is a fitting artefact, not evidence about
    item response theory, and it is the kind of thing that quietly sinks a
    comparison.

    Learners and items unseen in training get theta = 0 and b = the mean
    training difficulty, which is what a deployed system would have to do.
    """

    two_pl: bool = False
    ridge: float = 0.5
    name: str = "irt-1pl"
    theta_: dict = field(default_factory=dict)
    b_: dict = field(default_factory=dict)
    a_: dict = field(default_factory=dict)
    b_mean_: float = 0.0
    mu_: float = 0.0

    def __post_init__(self):
        self.name = "irt-2pl" if self.two_pl else "irt-1pl"

    def fit(self, df):
        learners = pd.Index(pd.unique(df["learner_id"]))
        items = pd.Index(pd.unique(df["item_id"]))
        li = learners.get_indexer(df["learner_id"])
        ii = items.get_indexer(df["item_id"])
        k, n = _bits(df)
        nl, ni = len(learners), len(items)
        # Analytic gradient below. Without one, L-BFGS estimates it by finite
        # differences, which costs one full pass per parameter -- and there is a
        # parameter per learner and per item. On any realistic learner pool that
        # is the difference between a fit and an unusable one.

        def unpack(v):
            mu = v[0]
            theta = v[1 : 1 + nl]
            b = v[1 + nl : 1 + nl + ni]
            log_a = v[1 + nl + ni :] if self.two_pl else np.zeros(ni)
            return mu, theta, b, np.exp(np.clip(log_a, -2.0, 2.0))

        def obj(v):
            mu, theta, b, a = unpack(v)
            p = expit(mu + a[ii] * (theta[li] - b[ii]))
            # mu is intentionally unpenalised: it carries the base rate
            pen = self.ridge * (float(theta @ theta) + float(b @ b))
            if self.two_pl:
                la = v[1 + nl + ni :]
                pen += self.ridge * float(la @ la)
            return _binom_nll(k, n, p) + pen

        def grad(v):
            mu, theta, b, a = unpack(v)
            eta = mu + a[ii] * (theta[li] - b[ii])
            resid = k - n * expit(eta)  # d(-nll)/d(eta)
            g = np.zeros_like(v)
            g[0] = -np.sum(resid)
            g[1 : 1 + nl] = (
                -np.bincount(li, weights=a[ii] * resid, minlength=nl)
                + 2.0 * self.ridge * theta
            )
            g[1 + nl : 1 + nl + ni] = (
                np.bincount(ii, weights=a[ii] * resid, minlength=ni)
                + 2.0 * self.ridge * b
            )
            if self.two_pl:
                # da/d(log a) = a, so the chain rule keeps the factor of a
                g[1 + nl + ni :] = (
                    -np.bincount(
                        ii, weights=resid * a[ii] * (theta[li] - b[ii]), minlength=ni
                    )
                    + 2.0 * self.ridge * v[1 + nl + ni :]
                )
            return g

        size = 1 + nl + ni + (ni if self.two_pl else 0)
        v0 = np.zeros(size)
        v0[0] = float(logit(np.clip(k.sum() / max(n.sum(), 1.0), 0.01, 0.99)))
        res = minimize(obj, v0, jac=grad, method="L-BFGS-B",
                       options={"maxiter": 500})
        mu, theta, b, a = unpack(res.x)
        self.mu_ = float(mu)
        self.theta_ = dict(zip(learners, theta))
        self.b_ = dict(zip(items, b))
        self.a_ = dict(zip(items, a))
        self.b_mean_ = float(np.mean(b))
        return self

    def predict(self, df):
        theta = df["learner_id"].map(self.theta_).fillna(0.0).to_numpy("float64")
        b = df["item_id"].map(self.b_).fillna(self.b_mean_).to_numpy("float64")
        a = df["item_id"].map(self.a_).fillna(1.0).to_numpy("float64")
        return expit(self.mu_ + a * (theta - b))

    def difficulty_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "item_id": list(self.b_),
                "difficulty": list(self.b_.values()),
                "discrimination": [self.a_.get(i, 1.0) for i in self.b_],
            }
        )


# --------------------------------------------------------------------------
# BKT
# --------------------------------------------------------------------------


@dataclass
class BKT(Model):
    """Bayesian knowledge tracing with binomial emissions.

    Per-item ``p_init`` and ``p_learn``; ``p_guess`` and ``p_slip`` are shared,
    which keeps the parameter count near 2 per item and avoids the well-known
    identifiability problem where a per-item guess/slip pair can absorb the
    whole model.

    The emission is binomial rather than Bernoulli: a session of `n` exercises
    with `k` correct is one observation, not `n` of them. This is the piece
    standard BKT implementations get wrong on session-level data.
    """

    name: str = "bkt"
    max_items: int = 400
    p_guess_: float = 0.25
    p_slip_: float = 0.1
    init_: dict = field(default_factory=dict)
    learn_: dict = field(default_factory=dict)

    def _pack(self, df):
        """Pad the (learner, item) sequences into a rectangular array.

        The forward recursion is sequential within a sequence but independent
        across sequences, and sequences here are a handful of sessions long. So
        the loop runs over *position* with every sequence advanced in lockstep,
        which turns an O(rows) Python loop into O(max_length) vector steps. On a
        realistic subsample that is the difference between minutes and seconds,
        and it is the reason this model is usable at all here.
        """
        d = df.sort_values(
            ["learner_id", "item_id", "day_offset"], kind="mergesort"
        )
        k, n = _bits(d)
        pair = pd.MultiIndex.from_arrays(
            [d["learner_id"].to_numpy(), d["item_id"].to_numpy()]
        )
        gcode, guniq = pd.factorize(pair)
        pos = (
            pd.Series(np.ones(len(d)), index=gcode).groupby(level=0).cumcount()
            .to_numpy()
        )
        n_groups, length = len(guniq), int(pos.max()) + 1
        K = np.zeros((n_groups, length))
        N = np.zeros((n_groups, length))
        M = np.zeros((n_groups, length), dtype=bool)
        R = np.full((n_groups, length), -1, dtype="int64")
        K[gcode, pos] = k
        N[gcode, pos] = n
        M[gcode, pos] = True
        R[gcode, pos] = np.arange(len(d))
        group_items = np.asarray([it for _, it in guniq.tolist()])
        return d, K, N, M, R, group_items

    def _forward(self, K, N, M, pi, pl, guess, slip, want_nll=True):
        """Vectorised forward pass. Returns (nll, per-cell predictions)."""
        m = pi.copy()
        preds = np.zeros_like(K)
        nll = 0.0
        for t in range(K.shape[1]):
            active = M[:, t]
            p = np.clip(m * (1.0 - slip) + (1.0 - m) * guess, EPS, 1.0 - EPS)
            preds[:, t] = p
            if want_nll:
                kk, nn = K[:, t], N[:, t]
                contrib = kk * np.log(p) + (nn - kk) * np.log(1.0 - p)
                nll -= float(np.sum(np.where(active, contrib, 0.0)))
            kk, nn = K[:, t], N[:, t]
            lm = m * ((1.0 - slip) ** kk) * (slip ** (nn - kk))
            lu = (1.0 - m) * (guess**kk) * ((1.0 - guess) ** (nn - kk))
            post = lm / np.maximum(lm + lu, EPS)
            updated = post + (1.0 - post) * pl
            m = np.where(active, updated, m)
        return nll, preds

    def fit(self, df):
        d, K, N, M, R, group_items = self._pack(df)
        # fit per-item parameters only for the most-practised items; the tail
        # cannot support two parameters each and falls back to the population
        top = (
            d.groupby("item_id")["trials"].sum().sort_values(ascending=False)
            .head(self.max_items).index
        )
        items = {it: j for j, it in enumerate(top)}
        ni = max(len(items), 1)
        gi = np.asarray([items.get(it, -1) for it in group_items])
        known = gi >= 0

        def obj(v):
            init, learn = v[:ni], v[ni : 2 * ni]
            guess = float(np.clip(expit(v[-2]), 0.01, 0.6))
            slip = float(np.clip(expit(v[-1]), 0.01, 0.4))
            pi = np.where(known, expit(init[np.clip(gi, 0, ni - 1)]), 0.3)
            pl = np.where(known, expit(learn[np.clip(gi, 0, ni - 1)]), 0.1)
            nll, _ = self._forward(K, N, M, pi, pl, guess, slip)
            return nll + 0.1 * float(v[: 2 * ni] @ v[: 2 * ni])

        v0 = np.concatenate(
            [np.full(ni, logit(0.3)), np.full(ni, logit(0.1)),
             [logit(0.25), logit(0.1)]]
        )
        res = minimize(obj, v0, method="L-BFGS-B",
                       options={"maxiter": 150, "maxfun": 600})
        v = res.x
        self.init_ = {it: float(expit(v[j])) for it, j in items.items()}
        self.learn_ = {it: float(expit(v[ni + j])) for it, j in items.items()}
        self.p_guess_ = float(np.clip(expit(v[-2]), 0.01, 0.6))
        self.p_slip_ = float(np.clip(expit(v[-1]), 0.01, 0.4))
        return self

    def predict(self, df):
        d, K, N, M, R, group_items = self._pack(df)
        pi = np.asarray([self.init_.get(it, 0.3) for it in group_items])
        pl = np.asarray([self.learn_.get(it, 0.1) for it in group_items])
        _, preds = self._forward(
            K, N, M, pi, pl, self.p_guess_, self.p_slip_, want_nll=False
        )
        out = np.empty(len(d))
        out[R[M]] = preds[M]
        aligned = pd.Series(out, index=d.index).reindex(df.index)
        return np.clip(aligned.to_numpy(dtype="float64"), EPS, 1 - EPS)


MODELS = {
    "global-rate": GlobalRate,
    "item-rate": ItemRate,
    "lexical": LexicalBaseline,
    "irt-1pl": lambda: IRT(two_pl=False),
    "irt-2pl": lambda: IRT(two_pl=True),
    "bkt": BKT,
}

BASELINES = ("global-rate", "item-rate", "lexical")
FITTED = ("irt-1pl", "irt-2pl", "bkt")


def build(name: str) -> Model:
    factory = MODELS[name]
    return factory()
