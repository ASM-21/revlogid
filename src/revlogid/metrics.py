"""Scoring for recall predictions.

Every metric here takes ``trials`` and weights by it. The Duolingo outcome is a
proportion over ``session_seen`` exercises, so an unweighted log-loss silently
treats a 1-of-1 session and a 6-of-6 session as equally informative. Anki rows
all have ``trials == 1``, so weighting is a no-op there and the same code path
serves both sources.

Calibration is reported alongside log-loss deliberately. A model can win on
log-loss while being badly calibrated at long intervals, and long intervals are
exactly where a scheduler operates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

EPS = 1e-9


def _prep(
    y: np.ndarray, p: np.ndarray, trials: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = np.asarray(y, dtype="float64")
    p = np.clip(np.asarray(p, dtype="float64"), EPS, 1.0 - EPS)
    w = np.ones_like(y) if trials is None else np.asarray(trials, dtype="float64")
    if not (len(y) == len(p) == len(w)):
        raise ValueError("y, p and trials must be the same length")
    if len(y) == 0:
        raise ValueError("empty prediction set")
    return y, p, w


def log_loss(y, p, trials=None) -> float:
    """Trials-weighted mean negative log likelihood, in nats per exercise."""
    y, p, w = _prep(y, p, trials)
    ll = y * np.log(p) + (1.0 - y) * np.log(1.0 - p)
    return float(-np.sum(w * ll) / np.sum(w))


def brier(y, p, trials=None) -> float:
    y, p, w = _prep(y, p, trials)
    return float(np.sum(w * (p - y) ** 2) / np.sum(w))


def base_rate_log_loss(y, trials=None, rate: float | None = None) -> float:
    """Log-loss of predicting a constant recall rate.

    ``rate`` is the constant to predict. **Pass the training rate.** Leaving it
    ``None`` computes the rate from ``y`` itself, which is an oracle: it knows
    the test set's own base rate, which no deployed model does. Skill scores
    against the oracle version are systematically pessimistic, and on a real
    single-learner export that made every fitted model look worse than a
    constant when several in fact beat an honest constant.

    The oracle form is still useful as an upper bound on what a
    no-features model could ever achieve, so it is kept rather than removed.
    """
    y, _, w = _prep(y, np.full(len(y), 0.5), trials)
    if rate is None:
        rate = float(np.sum(w * y) / np.sum(w))
    return log_loss(y, np.full(len(y), float(rate)), w)


@dataclass
class Calibration:
    bin_mid: np.ndarray
    predicted: np.ndarray
    observed: np.ndarray
    weight: np.ndarray
    ece: float

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "bin_mid": self.bin_mid,
                "predicted": self.predicted,
                "observed": self.observed,
                "weight": self.weight,
            }
        )


def calibration(y, p, trials=None, n_bins: int = 10) -> Calibration:
    """Reliability curve plus expected calibration error, both trials-weighted."""
    y, p, w = _prep(y, p, trials)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    mids, pred, obs, wts = [], [], [], []
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            continue
        ww = w[m].sum()
        mids.append((edges[b] + edges[b + 1]) / 2)
        pred.append(float(np.sum(w[m] * p[m]) / ww))
        obs.append(float(np.sum(w[m] * y[m]) / ww))
        wts.append(float(ww))
    wts_a = np.asarray(wts)
    ece = float(
        np.sum(wts_a * np.abs(np.asarray(pred) - np.asarray(obs))) / wts_a.sum()
    )
    return Calibration(
        np.asarray(mids), np.asarray(pred), np.asarray(obs), wts_a, ece
    )


def by_interval(
    df: pd.DataFrame,
    p: np.ndarray,
    edges: tuple[float, ...] = (0, 1, 7, 30, 90, np.inf),
) -> pd.DataFrame:
    """Score inside elapsed-interval bands.

    Model families are near-indistinguishable at short intervals and separate in
    the tail, so a single pooled number hides the comparison that matters. This
    also reports the tail sample size, which is usually the real limit on what
    can be claimed.
    """
    out = []
    t = df["elapsed_days"].to_numpy(dtype="float64")
    y = df["outcome"].to_numpy(dtype="float64")
    w = df["trials"].to_numpy(dtype="float64")
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (t >= lo) & (t < hi) & ~np.isnan(t)
        if m.sum() < 2:
            continue
        out.append(
            {
                "interval_lo": lo,
                "interval_hi": hi,
                "n_rows": int(m.sum()),
                "n_exercises": float(w[m].sum()),
                "observed_recall": float(np.sum(w[m] * y[m]) / w[m].sum()),
                "log_loss": log_loss(y[m], p[m], w[m]),
                "brier": brier(y[m], p[m], w[m]),
                "ece": calibration(y[m], p[m], w[m]).ece,
            }
        )
    return pd.DataFrame(out)
