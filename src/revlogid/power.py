"""What could this track detect, if the effect were there?

Every track in this repo can return a null, and a null is only informative if
the design could have found something. Three of them already distinguish "no
effect" from "not enough data" at report time, using an effect size next to a
p-value. This module answers the prior question: **at this sample size, how big
would the effect have to be before we would reliably see it?**

The approach is simulation, not a closed form. Each track's estimator is
entangled with grouped resampling, absorbed intercepts and permutation nulls,
and no textbook power formula covers that combination. So the generator plants
an effect of known size, the real estimator runs on it, and the fraction of
replicates that detect it is the power. Sweeping the planted size gives a power
curve, and the smallest size clearing the target is the minimum detectable
effect.

This is expensive by construction: a power curve is replicates times effect
sizes full estimator runs. It is meant to be run once when a track's sample size
is decided, and its answer belongs in that track's caveats.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
import pandas as pd

TARGET_POWER = 0.8


@dataclass
class PowerCurve:
    """Detection rate as a function of planted effect size."""

    effect_sizes: list[float]
    power: list[float]
    n_reps: int
    alpha: float
    target_power: float
    false_positive_rate: float | None = None
    label: str = ""
    notes: list[str] = field(default_factory=list)

    @property
    def minimum_detectable_effect(self) -> float | None:
        """Smallest planted size reaching the target, by linear interpolation.

        ``None`` when no tested size reaches it, which is the answer that
        matters: the design cannot resolve anything in the range tried.
        """
        pairs = sorted(zip(self.effect_sizes, self.power))
        for i, (size, p) in enumerate(pairs):
            if p >= self.target_power:
                if i == 0:
                    return float(size)
                prev_size, prev_p = pairs[i - 1]
                if p == prev_p:
                    return float(size)
                frac = (self.target_power - prev_p) / (p - prev_p)
                return float(prev_size + frac * (size - prev_size))
        return None

    @property
    def calibrated(self) -> bool:
        """Does the test hold its nominal false positive rate at zero effect?

        A test that fires on null data does not have power, it has a bug. Any
        MDE from an uncalibrated test is meaningless, so this is checked first.
        """
        if self.false_positive_rate is None:
            return True
        return self.false_positive_rate <= max(3.0 * self.alpha, self.alpha + 0.1)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame({"effect_size": self.effect_sizes, "power": self.power})

    def statement(self) -> str:
        """One paragraph that belongs verbatim in a track's caveats."""
        if not self.calibrated:
            return (
                f"{self.label}: the test fires on {self.false_positive_rate:.0%} of "
                f"null replicates against a nominal {self.alpha:.0%}. It is not "
                "calibrated at this sample size, so neither its p-values nor any "
                "power figure derived from them should be used."
            )
        mde = self.minimum_detectable_effect
        base = (
            f"{self.label}: across {self.n_reps} replicates per point, "
            f"the smallest planted effect detected at {self.target_power:.0%} power "
        )
        if mde is None:
            return (
                base
                + f"is larger than every size tried (up to {max(self.effect_sizes):g}). "
                "A null from this design is uninformative: it could not have found "
                "an effect of any size in this range."
            )
        return (
            base
            + f"is about {mde:.2f} on the generator's scale. A null here rules out "
            "effects appreciably larger than that and says nothing about smaller "
            "ones."
        )


def power_curve(
    generate: Callable[[float, int], object],
    detect: Callable[[object], bool],
    effect_sizes: Sequence[float] = (0.0, 0.25, 0.5, 1.0, 2.0),
    n_reps: int = 10,
    alpha: float = 0.05,
    target_power: float = TARGET_POWER,
    label: str = "",
    seed: int = 0,
) -> PowerCurve:
    """Run the real estimator on planted data of increasing effect size.

    ``generate(effect_size, seed)`` must return whatever ``detect`` consumes, and
    ``detect`` must return True when the track would report the effect. Passing
    the track's actual entry point is the point: a power curve computed from a
    simplified stand-in measures the stand-in.

    Effect size 0.0 is included by default and is not part of the curve; it
    measures the false positive rate, which is checked before any MDE is
    reported.
    """
    sizes = sorted(set(float(e) for e in effect_sizes))
    rng = np.random.default_rng(seed)
    seeds = rng.integers(0, 2**31 - 1, size=(len(sizes), n_reps))

    powers, fpr = [], None
    for i, size in enumerate(sizes):
        hits = 0
        for j in range(n_reps):
            try:
                hits += bool(detect(generate(size, int(seeds[i, j]))))
            except Exception:
                # a replicate that fails to fit is not a detection, and the
                # failure count is visible through a power below 1.0
                continue
        rate = hits / n_reps
        if size == 0.0:
            fpr = rate
        powers.append(rate)

    curve = PowerCurve(
        effect_sizes=[s for s in sizes if s > 0.0],
        power=[p for s, p in zip(sizes, powers) if s > 0.0],
        n_reps=n_reps,
        alpha=alpha,
        target_power=target_power,
        false_positive_rate=fpr,
        label=label,
    )
    if fpr is not None:
        curve.notes.append(
            f"false positive rate at zero planted effect: {fpr:.2f} "
            f"(nominal {alpha:.2f})"
        )
    return curve


def sample_size_curve(
    generate: Callable[[int, int], object],
    detect: Callable[[object], bool],
    sizes: Sequence[int],
    n_reps: int = 10,
    label: str = "",
    seed: int = 0,
) -> pd.DataFrame:
    """Detection rate as a function of learner count, at a fixed planted effect.

    The complement of :func:`power_curve`: instead of asking how big an effect
    must be at a given sample size, it asks how many learners are needed for a
    given effect. That is the form the question takes when deciding a subsample.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for n in sizes:
        seeds = rng.integers(0, 2**31 - 1, size=n_reps)
        hits = 0
        for s in seeds:
            try:
                hits += bool(detect(generate(int(n), int(s))))
            except Exception:
                continue
        rows.append({"label": label, "n_learners": int(n), "power": hits / n_reps})
    return pd.DataFrame(rows)


def smallest_sufficient(curve: pd.DataFrame,
                        target_power: float = TARGET_POWER) -> int | None:
    """Fewest learners reaching the target power, or None if none tested do."""
    ok = curve[curve["power"] >= target_power]
    return int(ok["n_learners"].min()) if len(ok) else None
