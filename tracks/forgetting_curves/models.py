"""Forgetting-curve families for track 2.

Four models, deliberately arranged so the comparison decomposes rather than
producing one undifferentiated ranking:

============================  ===================  ==================
model                         memory strength      decay shape
============================  ===================  ==================
``ExponentialCurve``          feature regression   exponential
``PowerLawCurve``             feature regression   power law
``TwoComponentCurve``         recursive state      power law
``LeitnerCurve``              box index            empirical step
============================  ===================  ==================

Exponential versus power law isolates the **decay shape** with the strength
model held fixed. Power law versus two-component isolates the **strength
model** with the shape held fixed. A single four-way ranking would confound the
two, which is the usual way this comparison is reported and the reason it rarely
settles anything.

All history features are computed causally: the feature row for review *k* of a
(learner, item) pair uses only reviews 1..k-1 of that pair. Nothing peeks
forward, so a temporal split means what it says.

Fitting is trials-weighted maximum likelihood. On Anki logs every row has
``trials == 1`` and the weighting is a no-op; on Duolingo it is not.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from revlogid import grouping


def minimize(*args, **kwargs):
    """``scipy.optimize.minimize``, imported on first use.

    Only the fitting methods need scipy. Importing it lazily lets the
    model-free parts of this track (the observed shape, the adversarial
    re-run, the clock-resolution re-run) run and record honest provenance in
    an environment without scipy, instead of failing at import.
    """
    from scipy.optimize import minimize as _minimize

    return _minimize(*args, **kwargs)

EPS = 1e-9
MIN_STABILITY = 0.05
MAX_STABILITY = 3650.0

FEATURE_NAMES = (
    "intercept",
    "log_review_index",
    "n_prior_success",
    "n_prior_lapse",
    "log_prev_elapsed",
    "prior_success_rate",
)


def history_features(df: pd.DataFrame) -> np.ndarray:
    """Causal history features, one row per review, in ``FEATURE_NAMES`` order.

    Computed with block cumulative sums rather than a grouped
    ``transform(lambda ...)``. This function runs once per fit and once per
    prediction, so a per-group Python callable here is paid several hundred
    times over a full comparison.
    """
    df = df.sort_values(["learner_id", "item_id", "day_offset"], kind="mergesort")
    starts, lengths = grouping.block_starts(
        df["learner_id"].to_numpy(), df["item_id"].to_numpy()
    )
    outcome = df["outcome"].to_numpy(dtype="float64")
    prior_success = grouping.exclusive_cumsum(outcome, starts, lengths)
    prior_n = grouping.position_within(starts, lengths).astype("float64")
    prior_lapse = prior_n - prior_success
    prev_elapsed = np.nan_to_num(
        grouping.shift_within(
            df["elapsed_days"].to_numpy(dtype="float64"), starts, fill=np.nan
        ),
        nan=0.0,
    )
    rate = np.where(prior_n > 0, prior_success / np.maximum(prior_n, 1.0), 0.5)

    return np.column_stack(
        [
            np.ones(len(df)),
            np.log1p(df["review_index"].to_numpy(dtype="float64") - 1.0),
            prior_success,
            prior_lapse,
            np.log1p(prev_elapsed),
            rate,
        ]
    )


def _ordered(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(["learner_id", "item_id", "day_offset"], kind="mergesort")


#: Shortest gap that counts as a retention interval rather than a re-drill.
MIN_RETENTION_INTERVAL_DAYS = 0.5


def retention_rows(
    df: pd.DataFrame, min_interval_days: float = MIN_RETENTION_INTERVAL_DAYS
) -> pd.DataFrame:
    """Rows that carry a real retention interval.

    Two exclusions, both of which matter more than they sound.

    **First exposures.** A forgetting curve is a statement about recall after an
    interval, so the first review of an item is not an observation of one. With
    no interval every curve predicts p ~= 1, and a single failed first review
    costs about 20 nats.

    **Same-session re-drills.** Anki reviews a lapsed or new card again within
    minutes, as learning steps. Those are not retention tests at an interval;
    they are the same retrieval repeated. Measured on a real 12,580-review
    export, they were **44% of all post-first-exposure rows**, and they recalled
    at 0.72 while every curve predicted near 1.0 for them. Leaving them in took
    the fitted families from roughly 0.5 nats to about 1.8 nats of held-out log
    loss and made all of them lose to a lookup table. The published
    ``anki-revlogs-10k`` dataset carries a ``state`` column that identifies them;
    a raw export does not, so the filter has to be on elapsed time.

    The dropped counts are reported by :func:`excluded_counts` rather than being
    silently absorbed.
    """
    kept = df[df["review_index"] > 1]
    if min_interval_days > 0:
        kept = kept[kept["elapsed_days"] >= min_interval_days]
    return kept


def excluded_counts(
    df: pd.DataFrame, min_interval_days: float = MIN_RETENTION_INTERVAL_DAYS
) -> dict:
    """What :func:`retention_rows` removed, so a findings file can state it."""
    after_first = df[df["review_index"] > 1]
    same_session = int((after_first["elapsed_days"] < min_interval_days).sum())
    return {
        "total_rows": int(len(df)),
        "first_exposures": int(len(df) - len(after_first)),
        "same_session_redrills": same_session,
        "same_session_share_of_intervals": (
            same_session / len(after_first) if len(after_first) else 0.0
        ),
        "retained": int(len(after_first) - same_session),
        "min_interval_days": float(min_interval_days),
    }


def _elapsed(df: pd.DataFrame) -> np.ndarray:
    t = df["elapsed_days"].to_numpy(dtype="float64")
    if np.isnan(t).any():
        raise ValueError(
            "elapsed_days contains NaN: pass retention_rows(df), not the raw frame"
        )
    return t


def _weights(df: pd.DataFrame) -> np.ndarray:
    return df["trials"].to_numpy(dtype="float64")


def _nll(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    p = np.clip(p, EPS, 1.0 - EPS)
    return float(-np.sum(w * (y * np.log(p) + (1.0 - y) * np.log(1.0 - p))))


def _golden_offsets(objective, n_groups: int, ridge: float,
                    lo: float = -4.0, hi: float = 4.0, iters: int = 40) -> np.ndarray:
    """Golden-section search over a per-group offset, run for all groups at once.

    Each group's offset is a smooth 1-D problem given the shared coefficients, so
    the obvious implementation is one scalar optimisation per group. That is
    linear in the number of learners, and there are tens of thousands of them.
    This does a fixed number of vector passes instead, independent of group
    count, and is deterministic.
    """
    invphi = (np.sqrt(5.0) - 1.0) / 2.0
    a = np.full(n_groups, lo)
    b = np.full(n_groups, hi)
    c = b - invphi * (b - a)
    d = a + invphi * (b - a)
    fc = objective(c) + ridge * c * c
    fd = objective(d) + ridge * d * d
    for _ in range(iters):
        left = fc < fd
        b = np.where(left, d, b)
        a = np.where(left, a, c)
        c = b - invphi * (b - a)
        d = a + invphi * (b - a)
        fc = objective(c) + ridge * c * c
        fd = objective(d) + ridge * d * d
        if np.max(b - a) < 1e-4:
            break
    return (a + b) / 2.0


@dataclass
class BaseCurve:
    """Common fit/predict contract.

    ``group`` selects the pooling regime: ``None`` for pooled, or a column name
    (``learner_id`` / ``item_id``) for a shrunk random intercept on log
    stability. Offsets are fitted by backfitting: given the shared coefficients
    the per-group offsets are separable, so each is a fast 1-D problem with a
    ridge penalty toward zero.
    """

    name: str = "base"
    group: str | None = None
    ridge: float = 5.0
    theta: np.ndarray | None = None
    offsets: dict = field(default_factory=dict)
    fitted_: bool = False

    # -- subclass hooks ----------------------------------------------------
    def _p_from_stability(self, t: np.ndarray, s: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _extra_params(self) -> np.ndarray:
        return np.array([])

    def _set_extra(self, v: np.ndarray) -> None:
        pass

    def _stability(self, df: pd.DataFrame, x: np.ndarray) -> np.ndarray:
        log_s = x @ self.theta
        if self.group:
            off = df[self.group].map(self.offsets).fillna(0.0).to_numpy(dtype="float64")
            log_s = log_s + off
        return np.clip(np.exp(log_s), MIN_STABILITY, MAX_STABILITY)

    # -- public API --------------------------------------------------------
    def fit(self, df: pd.DataFrame) -> "BaseCurve":
        df = _ordered(df)
        x = history_features(df)
        y = df["outcome"].to_numpy(dtype="float64")
        w = _weights(df)
        t = _elapsed(df)

        n_extra = len(self._extra_params())
        p0 = np.concatenate([np.zeros(x.shape[1]), self._extra_params()])
        p0[0] = np.log(5.0)

        def obj(params):
            self.theta = params[: x.shape[1]]
            if n_extra:
                self._set_extra(params[x.shape[1] :])
            s = self._stability(df, x)
            return _nll(y, self._p_from_stability(t, s), w)

        res = minimize(obj, p0, method="L-BFGS-B", options={"maxiter": 400})
        self.theta = res.x[: x.shape[1]]
        if n_extra:
            self._set_extra(res.x[x.shape[1] :])

        if self.group:
            for _ in range(2):
                self._fit_offsets(df, x, y, w, t)
                res = minimize(obj, res.x, method="L-BFGS-B", options={"maxiter": 200})
                self.theta = res.x[: x.shape[1]]
                if n_extra:
                    self._set_extra(res.x[x.shape[1] :])
        self.fitted_ = True
        return self

    def _fit_offsets(self, df, x, y, w, t) -> None:
        base_log_s = x @ self.theta
        keys = pd.unique(df[self.group])
        code = pd.Index(keys).get_indexer(df[self.group])
        n_groups = len(keys)

        def per_group_nll(offsets_per_group):
            s = np.clip(
                np.exp(base_log_s + offsets_per_group[code]),
                MIN_STABILITY,
                MAX_STABILITY,
            )
            p = np.clip(self._p_from_stability(t, s), EPS, 1.0 - EPS)
            contrib = -w * (y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
            return np.bincount(code, weights=contrib, minlength=n_groups)

        found = _golden_offsets(per_group_nll, n_groups, self.ridge)
        self.offsets = {k: float(v) for k, v in zip(keys, found)}

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError(f"{self.name} is not fitted")
        df = _ordered(df)
        x = history_features(df)
        s = self._stability(df, x)
        return np.clip(self._p_from_stability(_elapsed(df), s), EPS, 1.0 - EPS)

    def predict_aligned(self, df: pd.DataFrame) -> pd.Series:
        """Predictions indexed like ``df``, so callers cannot mis-align rows."""
        ordered = _ordered(df)
        return pd.Series(self.predict(df), index=ordered.index).reindex(df.index)

    @property
    def label(self) -> str:
        return f"{self.name}[{self.group or 'pooled'}]"


class ExponentialCurve(BaseCurve):
    """Ebbinghaus exponential: p = exp(-t / s)."""

    def __init__(self, group: str | None = None, ridge: float = 5.0):
        super().__init__(name="exponential", group=group, ridge=ridge)

    def _p_from_stability(self, t, s):
        return np.exp(-t / s)


class PowerLawCurve(BaseCurve):
    """Power law: p = (1 + t / s) ** -d, with d fitted."""

    def __init__(self, group: str | None = None, ridge: float = 5.0):
        super().__init__(name="power-law", group=group, ridge=ridge)
        self.log_d = np.log(0.5)

    def _extra_params(self):
        return np.array([self.log_d])

    def _set_extra(self, v):
        self.log_d = float(np.clip(v[0], -3.0, 2.0))

    def _p_from_stability(self, t, s):
        return (1.0 + t / s) ** (-np.exp(self.log_d))

    @property
    def decay(self) -> float:
        return float(np.exp(self.log_d))


@dataclass
class TwoComponentCurve:
    """Recursive stability/retrievability, the family FSRS belongs to.

    Stability is a state carried along each (learner, item) sequence rather than
    a regression on summary features:

    * on a successful review, stability grows more when retrievability was low,
      which is the spacing effect
    * on a lapse, stability collapses toward a floor

    Decay shape is the same power law as :class:`PowerLawCurve`, so comparing
    the two isolates the strength model.
    """

    group: str | None = None
    ridge: float = 5.0
    name: str = "two-component"
    params: np.ndarray | None = None
    offsets: dict = field(default_factory=dict)
    fitted_: bool = False

    P0 = np.array([np.log(3.0), np.log(1.5), np.log(0.35), np.log(0.5)])

    def _unpack(self, p):
        return (
            float(np.exp(np.clip(p[0], -3, 6))),  # initial stability
            float(np.exp(np.clip(p[1], -3, 3))),  # success growth factor
            float(1.0 / (1.0 + np.exp(-p[2]))),  # lapse retention, in (0, 1)
            float(np.exp(np.clip(p[3], -3, 2))),  # decay exponent
        )

    def _pack(self, df: pd.DataFrame):
        """Pad the (learner, item) sequences into a rectangular array.

        The stability recursion is sequential *within* a sequence and independent
        *across* them, and sequences are a handful of reviews long. Looping over
        position with every sequence advanced in lockstep turns an O(rows) Python
        loop into O(max_length) vector steps. On a realistic subsample that is
        the difference between minutes and seconds per fit, and this model is
        fitted once per fold per pooling regime.
        """
        d = _ordered(df)
        y = d["outcome"].to_numpy(dtype="float64")
        t = _elapsed(d)
        pair = pd.MultiIndex.from_arrays(
            [d["learner_id"].to_numpy(), d["item_id"].to_numpy()]
        )
        gcode, guniq = pd.factorize(pair)
        pos = (
            pd.Series(np.ones(len(d)), index=gcode).groupby(level=0).cumcount()
            .to_numpy()
        )
        n_groups, length = len(guniq), int(pos.max()) + 1 if len(d) else 1
        shape = (n_groups, length)
        T = np.zeros(shape)
        Y = np.zeros(shape)
        M = np.zeros(shape, dtype=bool)
        R = np.zeros(shape, dtype="int64")
        T[gcode, pos] = t
        Y[gcode, pos] = y
        M[gcode, pos] = True
        R[gcode, pos] = np.arange(len(d))
        group_key = (
            d[self.group].to_numpy()[np.argsort(gcode, kind="stable")][
                np.searchsorted(np.sort(gcode), np.arange(n_groups))
            ]
            if self.group
            else None
        )
        return d, T, Y, M, R, group_key

    def _forward(self, packed, params, offset_map=None):
        """Vectorised recursion. Returns predictions in packed layout."""
        _, T, Y, M, _, group_key = packed
        s0, growth, lapse_keep, decay = self._unpack(params)
        if self.group and offset_map and group_key is not None:
            goff = np.asarray(
                [float(offset_map.get(k, 0.0)) for k in group_key], dtype="float64"
            )
        else:
            goff = np.zeros(T.shape[0])

        s = np.clip(s0 * np.exp(goff), MIN_STABILITY, MAX_STABILITY)
        preds = np.zeros_like(T)
        for j in range(T.shape[1]):
            r = (1.0 + T[:, j] / s) ** (-decay)
            preds[:, j] = r
            grown = s * (1.0 + growth * (1.0 - r))
            lapsed = np.maximum(MIN_STABILITY, s * lapse_keep)
            updated = np.where(Y[:, j] > 0.5, grown, lapsed)
            s = np.where(M[:, j], np.minimum(updated, MAX_STABILITY), s)
        return np.clip(preds, EPS, 1.0 - EPS)

    def _sequence_predict(self, df, params, offset_map=None):
        """Row-aligned predictions, for callers that have a frame rather than a pack."""
        packed = self._pack(df)
        preds = self._forward(packed, params, offset_map)
        _, _, _, M, R, _ = packed
        out = np.empty(int(M.sum()))
        out[R[M]] = preds[M]
        return out

    def fit(self, df: pd.DataFrame) -> "TwoComponentCurve":
        packed = self._pack(df)
        d, T, Y, M, R, group_key = packed
        w_rows = _weights(d)
        W = np.zeros_like(T)
        W[M] = w_rows[R[M]]

        def nll(offset_map):
            def inner(params):
                p = self._forward(packed, params, offset_map)
                q = np.clip(p, EPS, 1.0 - EPS)
                ll = Y * np.log(q) + (1.0 - Y) * np.log(1.0 - q)
                return float(-np.sum(np.where(M, W * ll, 0.0)))

            return inner

        res = minimize(nll(self.offsets), self.P0, method="Nelder-Mead",
                       options={"maxiter": 900, "xatol": 1e-3, "fatol": 1e-3})
        self.params = res.x

        if self.group and group_key is not None:
            keys = pd.unique(pd.Series(group_key))
            code = pd.Index(keys).get_indexer(group_key)
            self.offsets = {
                k: float(v)
                for k, v in zip(keys, _golden_offsets(
                    lambda u: self._group_nll(packed, W, u, code, len(keys)),
                    len(keys), self.ridge,
                ))
            }
            res = minimize(nll(self.offsets), self.params, method="Nelder-Mead",
                           options={"maxiter": 500, "xatol": 1e-3, "fatol": 1e-3})
            self.params = res.x
        self.fitted_ = True
        return self

    def _group_nll(self, packed, W, offsets_per_group, code, n_groups):
        """Per-group NLL given a candidate offset for every group at once."""
        _, T, Y, M, _, _ = packed
        s0, growth, lapse_keep, decay = self._unpack(self.params)
        s = np.clip(s0 * np.exp(offsets_per_group[code]), MIN_STABILITY, MAX_STABILITY)
        totals = np.zeros(n_groups)
        for j in range(T.shape[1]):
            r = np.clip((1.0 + T[:, j] / s) ** (-decay), EPS, 1.0 - EPS)
            ll = Y[:, j] * np.log(r) + (1.0 - Y[:, j]) * np.log(1.0 - r)
            contrib = np.where(M[:, j], -W[:, j] * ll, 0.0)
            totals += np.bincount(code, weights=contrib, minlength=n_groups)
            grown = s * (1.0 + growth * (1.0 - r))
            lapsed = np.maximum(MIN_STABILITY, s * lapse_keep)
            updated = np.where(Y[:, j] > 0.5, grown, lapsed)
            s = np.where(M[:, j], np.minimum(updated, MAX_STABILITY), s)
        return totals

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("two-component is not fitted")
        return self._sequence_predict(_ordered(df), self.params, self.offsets)

    def predict_aligned(self, df: pd.DataFrame) -> pd.Series:
        ordered = _ordered(df)
        return pd.Series(self.predict(df), index=ordered.index).reindex(df.index)

    @property
    def label(self) -> str:
        return f"{self.name}[{self.group or 'pooled'}]"


@dataclass
class LeitnerCurve:
    """Empirical box heuristic. The floor every fitted model has to clear.

    The box index is the run of consecutive successes since the last lapse,
    capped. Prediction is the trials-weighted training recall rate in the
    (box, interval band) cell, backing off to the box marginal and then to the
    overall base rate when a cell is unseen. It fits no curve at all, which is
    the point: if a fitted family cannot beat a lookup table, the family is not
    earning its parameters.
    """

    max_box: int = 6
    edges: tuple[float, ...] = (0, 1, 7, 30, 90, np.inf)
    name: str = "leitner"
    group: str | None = None
    table_: dict = field(default_factory=dict)
    box_marginal_: dict = field(default_factory=dict)
    base_: float = 0.5
    fitted_: bool = False

    def _cells(self, df):
        df = _ordered(df)
        box = np.zeros(len(df), dtype="int64")
        run: dict = {}
        for i, (learner, item, y) in enumerate(
            zip(df["learner_id"], df["item_id"], df["outcome"])
        ):
            k = (learner, item)
            box[i] = min(run.get(k, 0), self.max_box)
            run[k] = 0 if y < 0.5 else run.get(k, 0) + 1
        band = np.digitize(_elapsed(df), np.asarray(self.edges[1:-1]), right=False)
        return df, box, band

    def fit(self, df: pd.DataFrame) -> "LeitnerCurve":
        df, box, band = self._cells(df)
        y = df["outcome"].to_numpy(dtype="float64")
        w = _weights(df)
        self.base_ = float(np.sum(w * y) / np.sum(w))
        self.table_, self.box_marginal_ = {}, {}
        for b in range(self.max_box + 1):
            mb = box == b
            if mb.sum():
                self.box_marginal_[b] = float(
                    np.sum(w[mb] * y[mb]) / np.sum(w[mb])
                )
            for v in np.unique(band):
                m = mb & (band == v)
                if w[m].sum() >= 20:  # do not trust a cell built on a handful
                    self.table_[(b, int(v))] = float(
                        np.sum(w[m] * y[m]) / np.sum(w[m])
                    )
        self.fitted_ = True
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("leitner is not fitted")
        df, box, band = self._cells(df)
        out = np.empty(len(df))
        for i in range(len(df)):
            key = (int(box[i]), int(band[i]))
            out[i] = self.table_.get(
                key, self.box_marginal_.get(int(box[i]), self.base_)
            )
        return np.clip(out, EPS, 1.0 - EPS)

    def predict_aligned(self, df: pd.DataFrame) -> pd.Series:
        ordered = _ordered(df)
        return pd.Series(self.predict(df), index=ordered.index).reindex(df.index)

    @property
    def label(self) -> str:
        return f"{self.name}[pooled]"


def predict_in_context(model, target: pd.DataFrame, history: pd.DataFrame) -> np.ndarray:
    """Predict ``target`` rows with each card's earlier reviews replayed first.

    Every family here carries state along a (learner, item) sequence: summary
    counts for the regressions, the stability recursion for the two-component
    model, the box run for Leitner. ``model.predict(test)`` builds that state
    from the rows it is handed and nothing else, so on a temporal split every
    test card restarts as if it had never been reviewed, at the split boundary,
    while the same card in training carried its full history. That is a state
    reset, not a held-out evaluation, and it penalises every stateful family
    against a constant that needs no history.

    This replays each target card's sequence from ``history`` (which must
    contain the target rows), predicts every row of it causally, and returns
    only the target rows, in the ``_ordered(target)`` order that callers align
    labels with. Earlier rows are context only: nothing is fitted on them, and
    because every family is causal, rows after a target row cannot change its
    prediction.
    """
    def pairs(d: pd.DataFrame) -> pd.MultiIndex:
        return pd.MultiIndex.from_arrays(
            [d["learner_id"].to_numpy(), d["item_id"].to_numpy()]
        )

    if not target.index.isin(history.index).all():
        raise ValueError("history must contain every target row")
    ctx = history[pairs(history).isin(pairs(target))]
    p = model.predict_aligned(ctx)
    return p.loc[_ordered(target).index].to_numpy(dtype="float64")


MODEL_FAMILIES = {
    "exponential": ExponentialCurve,
    "power-law": PowerLawCurve,
    "two-component": TwoComponentCurve,
    "leitner": LeitnerCurve,
}

POOLING_REGIMES = (None, "learner_id", "item_id")


def build(family: str, group: str | None = None):
    """Construct one model. Leitner ignores pooling; it has no stability to shift."""
    cls = MODEL_FAMILIES[family]
    if family == "leitner":
        return cls()
    return cls(group=group)
