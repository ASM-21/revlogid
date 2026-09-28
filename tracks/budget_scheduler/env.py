"""Simulation environment for track 3.

A scheduler needs a model of what a review *does*, not just what recall is. This
wraps a fitted track 2 curve as a state machine: each item carries a stability,
reviewing it at an interval updates that stability, and retrievability decays
from the last review.

The single most important caveat, stated here rather than buried in the
findings: **this is a simulation against a fitted model, not a live A/B test.**
Every number track 3 produces is conditional on the memory model being roughly
right. That is why :func:`sensitivity_over_models` exists and why the runner
refuses to report a headline from one model family alone.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

DAY = 1.0


@dataclass
class MemoryEnv:
    """Deterministic-expectation memory dynamics for a population of items.

    Parameters mirror the two-component family from track 2: power-law decay
    with exponent ``decay``, multiplicative stability growth on success that is
    larger when retrievability was low (the spacing effect), and collapse toward
    a floor on a lapse.

    ``exponential`` swaps the decay shape for exp(-t/s), which is the lever
    :func:`sensitivity_over_models` pulls to test whether a scheduling
    conclusion is really about scheduling or just about the assumed curve.
    """

    n_items: int = 200
    decay: float = 0.5
    growth: float = 1.6
    lapse_keep: float = 0.35
    exponential: bool = False
    init_stability: float = 2.0
    stability_spread: float = 0.6
    seed: int = 0
    stability: np.ndarray = field(default_factory=lambda: np.array([]))
    last_review: np.ndarray = field(default_factory=lambda: np.array([]))

    def __post_init__(self):
        rng = np.random.default_rng(self.seed)
        self.stability = self.init_stability * np.exp(
            rng.normal(0.0, self.stability_spread, size=self.n_items)
        )
        self.last_review = np.zeros(self.n_items, dtype="float64")

    # -- dynamics ----------------------------------------------------------
    def retrievability(self, elapsed: np.ndarray, stability: np.ndarray) -> np.ndarray:
        s = np.maximum(stability, 1e-6)
        if self.exponential:
            return np.exp(-np.asarray(elapsed) / s)
        return (1.0 + np.asarray(elapsed) / s) ** (-self.decay)

    def current_retrievability(self, day: float) -> np.ndarray:
        return self.retrievability(day - self.last_review, self.stability)

    def interval_for_retention(self, target: float) -> np.ndarray:
        """Interval at which each item would decay to ``target`` retrievability."""
        s = np.maximum(self.stability, 1e-6)
        if self.exponential:
            return -s * np.log(np.clip(target, 1e-6, 1 - 1e-6))
        return s * (np.clip(target, 1e-6, 1 - 1e-6) ** (-1.0 / self.decay) - 1.0)

    def integrated_retrievability(self, age, stability, window: float) -> np.ndarray:
        """Area under the retrievability curve from ``age`` to ``age + window``.

        The evaluation metric is retention *averaged over the run*, not a
        snapshot at one horizon date. A greedy policy whose objective is a
        single future date optimises the wrong thing and will happily let items
        decay in the meantime, which is how a marginal-gain scheduler ends up
        losing to a naive one. Matching the policy objective to the evaluation
        metric is the whole fix.
        """
        s = np.maximum(np.asarray(stability, dtype="float64"), 1e-6)
        a = np.asarray(age, dtype="float64")
        if self.exponential:
            return s * (np.exp(-a / s) - np.exp(-(a + window) / s))
        d = self.decay
        if abs(1.0 - d) < 1e-9:
            return s * (np.log1p((a + window) / s) - np.log1p(a / s))
        e = 1.0 - d
        return (s / e) * ((1.0 + (a + window) / s) ** e - (1.0 + a / s) ** e)

    def stability_after_success(self, r: np.ndarray, stability: np.ndarray):
        return stability * (1.0 + self.growth * (1.0 - r))

    def stability_after_lapse(self, stability: np.ndarray):
        return np.maximum(0.5, stability * self.lapse_keep)

    def review(self, items: np.ndarray, day: float, rng: np.random.Generator):
        """Review ``items`` on ``day``. Returns the sampled outcomes."""
        items = np.asarray(items, dtype="int64")
        if items.size == 0:
            return np.array([], dtype="float64")
        r = self.retrievability(day - self.last_review[items], self.stability[items])
        success = rng.random(items.size) < r
        s = self.stability[items]
        self.stability[items] = np.where(
            success,
            self.stability_after_success(r, s),
            self.stability_after_lapse(s),
        )
        self.last_review[items] = day
        return success.astype("float64")

    def copy(self) -> "MemoryEnv":
        env = MemoryEnv(
            n_items=self.n_items,
            decay=self.decay,
            growth=self.growth,
            lapse_keep=self.lapse_keep,
            exponential=self.exponential,
            init_stability=self.init_stability,
            stability_spread=self.stability_spread,
            seed=self.seed,
        )
        env.stability = self.stability.copy()
        env.last_review = self.last_review.copy()
        return env

    # -- objective ---------------------------------------------------------
    def mean_retention(self, day: float) -> float:
        """Expected fraction of items recallable right now. The headline metric."""
        return float(np.mean(self.current_retrievability(day)))


def env_from_track2(model, n_items: int = 200, seed: int = 0) -> MemoryEnv:
    """Build an environment from a fitted track 2 model.

    Only the two families with an explicit decay parameter map cleanly. This is
    deliberate: a scheduler built on the Leitner lookup table would have no
    dynamics to optimise against, and saying so is more useful than inventing
    dynamics it does not have.
    """
    name = getattr(model, "name", "")
    if name == "two-component":
        s0, growth, lapse_keep, decay = model._unpack(model.params)
        return MemoryEnv(
            n_items=n_items, decay=decay, growth=growth, lapse_keep=lapse_keep,
            init_stability=max(s0, 0.5), seed=seed,
        )
    if name == "power-law":
        return MemoryEnv(n_items=n_items, decay=model.decay, seed=seed)
    if name == "exponential":
        return MemoryEnv(n_items=n_items, exponential=True, seed=seed)
    raise ValueError(
        f"cannot build a scheduling environment from {name!r}: it has no decay "
        "dynamics to schedule against"
    )
