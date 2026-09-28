"""Labelled synthetic review logs.

This exists so that track code can be built and tested before the real datasets
are on disk. Every ReviewSet it produces has ``synthetic=True`` and a name
starting with ``synthetic-``. No finding may be reported from it.

The generator is a two-component stability/retrievability model, which is the
family FSRS belongs to: recall probability decays with elapsed time relative to
a per-(learner, item) stability, and stability grows multiplicatively on a
successful review and collapses on a lapse. It is deliberately *not* any of the
models in :mod:`revlogid` track code, so fitting a track model to
this data measures the fitting machinery rather than confirming the model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import Capabilities, ReviewSet, add_elapsed_days, add_review_index, coerce

DECAY = -0.5  # power-law forgetting exponent, in the range fitted by FSRS work


def _retrievability(elapsed: float, stability: float) -> float:
    if stability <= 0:
        return 0.0
    return float((1.0 + elapsed / (9.0 * stability)) ** DECAY)


def generate(
    n_learners: int = 40,
    n_items: int = 60,
    days: int = 120,
    seed: int = 0,
    wall_clock: bool = False,
    item_text: bool = False,
    desirable_difficulty: float = 0.0,
) -> ReviewSet:
    """Generate a synthetic binary-outcome review log.

    ``wall_clock`` and ``item_text`` let a track exercise code paths that the
    real Anki logs cannot support, but a set generated with them on is still
    synthetic and still cannot carry a finding.

    ``desirable_difficulty`` plants the track 5 effect. Latency here is already a
    function of retrievability, which alone would not let track 5 detect
    anything: its predictor is latency *residualised* against learner and item
    means, so the signal has to live in the idiosyncratic part. This knob makes
    the stability gain on a successful review scale with that residual, so a
    slower-than-usual successful retrieval genuinely does leave a stronger
    memory. Without it, planting nothing and finding nothing would be the only
    thing the estimator could ever demonstrate.
    """
    rng = np.random.default_rng(seed)
    ability = rng.normal(0.0, 0.4, size=n_learners)
    difficulty = rng.normal(0.0, 0.5, size=n_items)

    rows = []
    for learner in range(n_learners):
        n_studied = int(rng.integers(max(3, n_items // 4), n_items + 1))
        items = rng.choice(n_items, size=n_studied, replace=False)
        for item in items:
            stability = float(np.exp(0.4 + ability[learner] - difficulty[item]))
            day = float(rng.integers(0, max(1, days // 4)))
            last_day = None
            for _ in range(int(rng.integers(3, 14))):
                if day >= days:
                    break
                # first review of an item is initial learning: no interval yet
                elapsed = 0.0 if last_day is None else day - last_day
                p = float(np.clip(_retrievability(elapsed, stability), 0.02, 0.98))
                success = bool(rng.random() < p)
                # idiosyncratic slowness, independent of p: this is what track 5
                # residualises down to, so it is what a planted effect rides on
                latency_noise = float(rng.normal(0.0, 0.4))
                if success:
                    # Grade tracks how close the retrieval came to failing and
                    # how slow it felt, which is what makes it a usable control
                    # for the near-failure confound in track 5. Drawing it
                    # independently of both would make the confound impossible to
                    # reproduce and the control impossible to evaluate.
                    strain = np.clip(
                        0.5 + 1.6 * (1.0 - p) + 0.5 * latency_noise, 0.02, 0.98
                    )
                    rating = int(rng.choice([2, 3, 4], p=_grade_weights(strain)))
                    gain = 1.6 * (1.0 - p)
                    # The scheduler below spaces the next review in proportion to
                    # stability, so a planted gain applied before scheduling is
                    # spent entirely on a longer interval and never shows up as
                    # better recall. Schedule from the unboosted value and apply
                    # the boost after, so the effect is observable at all.
                    scheduling_stability = stability * (1.0 + gain)
                    if desirable_difficulty:
                        gain *= float(np.exp(desirable_difficulty * latency_noise))
                    stability *= 1.0 + gain
                else:
                    rating = 1
                    stability = max(0.5, stability * 0.35)
                    scheduling_stability = stability
                rows.append(
                    {
                        "learner_id": learner,
                        "item_id": int(item),
                        "day_offset": int(day),
                        "outcome": float(success),
                        "outcome_kind": "binary",
                        "trials": 1,
                        "rating": rating,
                        # slower answers on harder retrievals, plus noise
                        "latency_ms": int(
                            np.clip(
                                np.exp(np.log(3000 * (1.6 - p)) + latency_noise),
                                300,
                                60_000,
                            )
                        ),
                        "group_id": f"deck-{int(item) % 4}",
                        "item_text": f"item{int(item):04d}" if item_text else pd.NA,
                    }
                )
                last_day = day
                day += max(1.0, scheduling_stability * rng.uniform(0.6, 1.4))

    df = pd.DataFrame(rows)
    df = df.drop_duplicates(["learner_id", "item_id", "day_offset"], keep="first")
    if wall_clock:
        base = pd.Timestamp("2024-01-01", tz="UTC")
        hour = np.asarray(
            rng.choice(range(6, 24), size=len(df), p=_diurnal_weights()), dtype="int64"
        )
        df["wall_clock_utc"] = (
            base
            + pd.to_timedelta(df["day_offset"].to_numpy(), unit="D")
            + pd.to_timedelta(hour, unit="h")
        )
    else:
        df["wall_clock_utc"] = pd.NaT

    df = add_review_index(df)
    df = add_elapsed_days(df)
    frame = coerce(df)
    span = int(frame["day_offset"].max() - frame["day_offset"].min()) + 1

    caps = Capabilities(
        name="synthetic-two-component",
        binary_outcome=True,
        graded_response=True,
        response_latency=True,
        wall_clock=wall_clock,
        item_text=item_text,
        item_grouping=True,
        observation_days=span,
        n_learners=int(frame["learner_id"].nunique()),
        n_items=int(frame["item_id"].nunique()),
        left_truncated=False,
        provenance=(
            f"revlogid.synth.generate(seed={seed}) - GENERATED, NOT OBSERVED"
        ),
    )
    rs = ReviewSet(
        frame=frame,
        capabilities=caps,
        license="N/A (generated)",
        synthetic=True,
        truth={
            "ability": {int(i): float(v) for i, v in enumerate(ability)},
            "difficulty": {int(i): float(v) for i, v in enumerate(difficulty)},
            "decay": DECAY,
            "desirable_difficulty": float(desirable_difficulty),
        },
    )
    rs.notes.append(
        "SYNTHETIC. Two-component stability/retrievability generator with "
        f"power-law decay exponent {DECAY}. Use for code paths and unit tests only; "
        "no finding may cite this set."
    )
    return rs


def _diurnal_weights() -> np.ndarray:
    hours = np.arange(6, 24)
    w = np.exp(-((hours - 20) ** 2) / 18.0) + 0.4 * np.exp(-((hours - 9) ** 2) / 8.0)
    return w / w.sum()


def generate_sessions(
    n_learners: int = 60,
    n_items: int = 80,
    days: int = 14,
    seed: int = 0,
    interference: float = 0.0,
    transfer: float = 0.0,
    n_courses: int = 1,
) -> ReviewSet:
    """Generate a synthetic *session-proportion* log shaped like the Duolingo traces.

    Different generative process from :func:`generate`, on purpose: outcomes are
    binomial over ``trials`` exercises, item text and wall clock are present,
    grades and latency are absent, and the window is left-truncated so the first
    observed row already carries prior history. That is the shape track 4 and
    track 6 have to cope with.

    Item difficulty is drawn from a distribution correlated with a synthetic
    "frequency rank", so a lexical baseline has real signal to find and beating
    it is not free.

    ``interference`` plants a track 6 effect: items sharing a stem depress each
    other's recall when they land in the same session. A recovery test against a
    planted effect is the strongest check available without real data, so this
    knob exists to prove the estimator can find something that is really there,
    not only to fail to find something that is not.

    ``transfer`` plants the other half of track 6: having already seen a
    same-stem item in a *different* course makes this one easier. It needs
    ``n_courses > 1`` to have anywhere to transfer from.

    ``n_courses`` gives some learners more than one ``group_id``, which is what
    the transfer half of track 6 counts before deciding whether to run.
    """
    rng = np.random.default_rng(seed)
    ability = rng.normal(0.0, 0.8, size=n_learners)
    # rank 0 is the most frequent item; frequent items are easier
    freq_rank = np.arange(n_items)
    difficulty = 0.9 * (freq_rank / max(n_items - 1, 1)) + rng.normal(0, 0.5, n_items)
    discrimination = np.exp(rng.normal(0.0, 0.25, size=n_items))
    base = pd.Timestamp("2013-03-01", tz="UTC")

    rows = []
    courses = ["en->es", "en->fr", "en->de"][:max(n_courses, 1)]
    for learner in range(n_learners):
        # a minority of learners study a second course, as in the real release
        mine = [courses[learner % len(courses)]]
        if len(courses) > 1 and learner % 4 == 0:
            mine.append(courses[(learner + 1) % len(courses)])
        studied = rng.choice(
            n_items,
            size=int(rng.integers(max(4, n_items // 6), n_items // 2 + 1)),
            replace=False,
            p=_zipf_weights(n_items),
        )
        session_stems: dict = {}
        course_stems: dict = {}
        for item in studied:
            # course must not be a function of the stem, or a stem can never
            # appear in two courses and the planted transfer effect is inert
            course = mine[(int(item) // len(_STEMS)) % len(mine)]
            # left truncation: the learner already has history on entry
            prior = float(rng.integers(1, 25))
            t = float(rng.uniform(0, days * 0.4))
            last = t - float(rng.uniform(0.2, 4.0))
            for _ in range(int(rng.integers(2, 7))):
                if t >= days:
                    break
                strength = ability[learner] - difficulty[item] + 0.08 * prior
                lag = max(t - last, 1.0 / 24.0)
                stem = int(item) % 8
                if interference:
                    # items sharing a stem seen on the same day compete
                    same_day = session_stems.setdefault((learner, int(t)), [])
                    strength -= interference * sum(1 for s_ in same_day if s_ == stem)
                    same_day.append(stem)
                if transfer and len(mine) > 1:
                    # the same stem already met in another course carries over
                    if any(
                        stem in stems
                        for other, stems in course_stems.items()
                        if other != course
                    ):
                        strength += transfer
                course_stems.setdefault(course, set()).add(stem)
                p = 1.0 / (
                    1.0
                    + np.exp(-discrimination[item] * (strength - 0.25 * np.log1p(lag)))
                )
                trials = int(rng.integers(1, 8))
                correct = int(rng.binomial(trials, np.clip(p, 0.02, 0.98)))
                rows.append(
                    {
                        "learner_id": learner,
                        "item_id": int(item),
                        "day_offset": int(t),
                        "elapsed_days": float(lag),
                        "outcome": correct / trials,
                        "outcome_kind": "session_proportion",
                        "trials": trials,
                        "rating": pd.NA,
                        "latency_ms": pd.NA,
                        "wall_clock_utc": pd.NaT,  # filled in below, per session
                        "group_id": course,
                        "item_text": _lexeme_string(int(item)),
                    }
                )
                prior += trials
                last = t
                t += float(rng.uniform(0.2, 3.5))

    df = pd.DataFrame(rows)
    # Reviews on the same day by the same learner belong to one sitting. Giving
    # each row an independent random hour would scatter them into singleton
    # sessions and quietly destroy any within-session structure a track is
    # looking for, which is exactly the bug this ordering avoids.
    df["_day"] = df["day_offset"].astype("int64")
    session_hour = (
        df.groupby(["learner_id", "_day"]).ngroup().to_numpy() % 17 + 6
    )
    within = df.groupby(["learner_id", "_day"]).cumcount().to_numpy()
    df["wall_clock_utc"] = (
        base
        + pd.to_timedelta(df["_day"].to_numpy(), unit="D")
        + pd.to_timedelta(session_hour, unit="h")
        + pd.to_timedelta(within * 2, unit="m")
    )
    df = add_review_index(df.drop(columns=["_day"]))
    df["day_offset"] = df.groupby("learner_id")["day_offset"].transform(
        lambda s: s - s.min()
    )
    frame = coerce(df)
    span = int(frame["day_offset"].max() - frame["day_offset"].min()) + 1
    caps = Capabilities(
        name="synthetic-sessions",
        binary_outcome=False,
        graded_response=False,
        response_latency=False,
        wall_clock=True,
        item_text=True,
        item_grouping=True,
        observation_days=span,
        n_learners=int(frame["learner_id"].nunique()),
        n_items=int(frame["item_id"].nunique()),
        left_truncated=True,
        provenance=(
            f"revlogid.synth.generate_sessions(seed={seed}) - GENERATED"
        ),
    )
    rs = ReviewSet(
        frame=frame,
        capabilities=caps,
        license="N/A (generated)",
        synthetic=True,
        truth={
            "difficulty": {int(i): float(v) for i, v in enumerate(difficulty)},
            "discrimination": {int(i): float(v) for i, v in enumerate(discrimination)},
            "ability": {int(i): float(v) for i, v in enumerate(ability)},
            "freq_rank": {int(i): int(v) for i, v in enumerate(freq_rank)},
            "interference": float(interference),
            "transfer": float(transfer),
        },
    )
    rs.notes.append(
        "SYNTHETIC. 2PL-style item response with a frequency-correlated difficulty, "
        "binomial session outcomes. Use for code paths and unit tests only."
    )
    return rs


#: eight stem families, so items within a family look alike and items across
#: families do not. Mirrors the surface/lemma<tags> shape of the real lexemes.
_STEMS = ("hablar", "hablas", "comer", "comes", "vivir", "vives", "tener", "tienes")
_POS = ("<vblex>", "<n><sg>", "<adj>", "<vblex><pri><p3><sg>")


def _lexeme_string(item: int) -> str:
    stem = _STEMS[item % len(_STEMS)]
    lemma = _STEMS[(item % len(_STEMS)) - (item % 2)]
    return f"{stem}{item // len(_STEMS)}/{lemma}{_POS[item % len(_POS)]}"


def _grade_weights(strain: float) -> np.ndarray:
    """Weights over hard / good / easy for a successful review under ``strain``."""
    w = np.array([strain**2, 0.9, (1.0 - strain) ** 2], dtype="float64")
    return w / w.sum()


def _zipf_weights(n: int) -> np.ndarray:
    w = 1.0 / (np.arange(n) + 2.0)
    return w / w.sum()
