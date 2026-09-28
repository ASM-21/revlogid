"""Multi-day stochastic simulation and the comparisons track 3 reports."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .env import MemoryEnv
from .policies import (
    POLICIES,
    fsrs_target_retention,
    greedy_marginal,
    review_all_due,
    sm2,
)


def simulate(
    env: MemoryEnv,
    policy: str,
    budget: int,
    days: int = 90,
    seed: int = 0,
    target: float = 0.9,
    horizon: float = 30.0,
) -> dict:
    """Run one policy for ``days`` at ``budget`` reviews per day.

    Returns mean retention at the end, the time-averaged retention over the run
    (which is what a learner experiences, not just the final snapshot), and the
    number of reviews actually spent. A policy that leaves budget unused is not
    thereby better; the reviews column is there so that is visible.
    """
    env = env.copy()
    rng = np.random.default_rng(seed)
    state: dict = {}
    if policy == "sm2":
        state["due_at"] = np.zeros(env.n_items)
        state["interval"] = np.ones(env.n_items)

    spent = 0
    trace = []
    for day in range(days):
        d = float(day)
        if policy == "review_all_due":
            items = review_all_due(env, d, budget)
        elif policy == "sm2":
            items = sm2(env, d, budget, state)
        elif policy == "fsrs_target_retention":
            items = fsrs_target_retention(env, d, budget, target=target)
        elif policy == "greedy_marginal":
            items = greedy_marginal(env, d, budget, horizon=horizon)
        else:
            raise ValueError(f"unknown policy {policy!r}")

        outcomes = env.review(items, d, rng)
        if policy == "sm2":
            iv = state["interval"]
            iv[items] = np.where(outcomes > 0.5, np.minimum(iv[items] * 2.0, 365.0), 1.0)
            state["due_at"][items] = d + iv[items]
        spent += len(items)
        trace.append(env.mean_retention(d))

    return {
        "policy": policy,
        "budget": budget,
        "final_retention": env.mean_retention(float(days)),
        "mean_retention": float(np.mean(trace)),
        "reviews_spent": spent,
        "reviews_available": budget * days,
        "utilisation": spent / max(budget * days, 1),
    }


def compare_policies(
    env: MemoryEnv,
    budgets: tuple[int, ...] = (5, 10, 20, 40),
    days: int = 90,
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
    policies: tuple[str, ...] = POLICIES,
    horizon: float = 30.0,
    target: float = 0.9,
) -> pd.DataFrame:
    """Every policy at every budget, replicated across seeds."""
    rows = []
    for budget in budgets:
        for policy in policies:
            for seed in seeds:
                r = simulate(env, policy, budget, days=days, seed=seed,
                             horizon=horizon, target=target)
                r["seed"] = seed
                rows.append(r)
    return pd.DataFrame(rows)


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    return (
        runs.groupby(["budget", "policy"], as_index=False)
        .agg(
            mean_retention=("mean_retention", "mean"),
            sd=("mean_retention", "std"),
            final_retention=("final_retention", "mean"),
            utilisation=("utilisation", "mean"),
            n_seeds=("seed", "count"),
        )
        .sort_values(["budget", "mean_retention"], ascending=[True, False])
        .reset_index(drop=True)
    )


def headline_vs_fsrs(runs: pd.DataFrame, budget: int | None = None) -> dict:
    """The number that matters: greedy against the FSRS-style baseline.

    Paired by seed, because both policies run on the same sampled outcomes and
    the seed-to-seed swing is larger than the gap between policies.
    """
    if budget is None:
        budget = int(runs["budget"].median())
    sub = runs[runs["budget"] == budget]
    a = sub[sub["policy"] == "greedy_marginal"].set_index("seed")["mean_retention"]
    b = sub[sub["policy"] == "fsrs_target_retention"].set_index("seed")[
        "mean_retention"
    ]
    common = a.index.intersection(b.index)
    d = (a.loc[common] - b.loc[common]).to_numpy(dtype="float64")
    base = float(b.loc[common].mean())
    return {
        "budget": budget,
        "greedy_retention": float(a.loc[common].mean()),
        "fsrs_retention": base,
        "abs_gain": float(d.mean()),
        "pct_gain": 100.0 * float(d.mean()) / base if base else float("nan"),
        "sd_of_paired_difference": float(d.std(ddof=1)) if len(d) > 1 else float("nan"),
        "same_sign_every_seed": bool(np.all(d > 0) or np.all(d < 0)),
        "n_seeds": int(len(d)),
    }


def sanity_vs_known_results(runs: pd.DataFrame, budget: int | None = None) -> dict:
    """SM-2 and review-everything-due are meant to lose. If they do not, the
    harness is broken, and that is what this check is for. These are not
    findings."""
    if budget is None:
        budget = int(runs["budget"].median())
    sub = runs[runs["budget"] == budget].groupby("policy")["mean_retention"].mean()
    return {
        "budget": budget,
        "greedy_beats_sm2": bool(sub.get("greedy_marginal", 0) > sub.get("sm2", 1)),
        "greedy_beats_review_all_due": bool(
            sub.get("greedy_marginal", 0) > sub.get("review_all_due", 1)
        ),
        "retention_by_policy": {k: float(v) for k, v in sub.items()},
    }


def sensitivity_over_models(
    budgets: tuple[int, ...] = (10, 20),
    days: int = 90,
    seeds: tuple[int, ...] = (0, 1, 2),
    n_items: int = 200,
) -> pd.DataFrame:
    """Rerun the headline under different assumed memory dynamics.

    This is the check that decides what track 3 is actually about. If the sign
    of the greedy-versus-FSRS gap depends on which curve family the environment
    assumes, then the result is a statement about the memory model, not about
    scheduling, and the findings have to say so.
    """
    variants = {
        "power-law-d0.5": MemoryEnv(n_items=n_items, decay=0.5, seed=7),
        "power-law-d0.2": MemoryEnv(n_items=n_items, decay=0.2, seed=7),
        "exponential": MemoryEnv(n_items=n_items, exponential=True, seed=7),
        "low-growth": MemoryEnv(n_items=n_items, decay=0.5, growth=0.6, seed=7),
    }
    rows = []
    for name, env in variants.items():
        runs = compare_policies(
            env,
            budgets=budgets,
            days=days,
            seeds=seeds,
            policies=("fsrs_target_retention", "greedy_marginal"),
        )
        for budget in budgets:
            h = headline_vs_fsrs(runs, budget=budget)
            h["environment"] = name
            rows.append(h)
    out = pd.DataFrame(rows)
    return out[
        ["environment", "budget", "greedy_retention", "fsrs_retention", "abs_gain",
         "pct_gain", "sd_of_paired_difference", "same_sign_every_seed", "n_seeds"]
    ]


def sign_is_stable(sensitivity: pd.DataFrame) -> bool:
    """True when the conclusion survives every assumed memory model."""
    signs = np.sign(sensitivity["abs_gain"].to_numpy())
    return bool(np.all(signs > 0) or np.all(signs < 0))


def horizon_sweep(
    env: MemoryEnv,
    budget: int = 20,
    days: int = 90,
    seeds: tuple[int, ...] = (0, 1, 2),
    horizons: tuple[float, ...] = (7.0, 14.0, 30.0, 60.0, 120.0),
) -> pd.DataFrame:
    """How much of the greedy policy's performance is the horizon choice.

    A myopic marginal-gain policy has one free parameter and it matters. Quoting
    a single greedy-versus-FSRS number without showing this sweep hides the fact
    that the comparison can be tuned.
    """
    rows = []
    for h in horizons:
        runs = compare_policies(
            env, budgets=(budget,), days=days, seeds=seeds,
            policies=("fsrs_target_retention", "greedy_marginal"), horizon=h,
        )
        r = headline_vs_fsrs(runs, budget=budget)
        r["greedy_horizon"] = h
        rows.append(r)
    return pd.DataFrame(rows)[
        ["greedy_horizon", "budget", "greedy_retention", "fsrs_retention",
         "abs_gain", "pct_gain", "same_sign_every_seed"]
    ]


def target_sweep(
    env: MemoryEnv,
    budget: int = 20,
    days: int = 90,
    seeds: tuple[int, ...] = (0, 1, 2),
    targets: tuple[float, ...] = (0.75, 0.85, 0.9, 0.95),
) -> pd.DataFrame:
    """The FSRS baseline also has a knob. Tune both or neither."""
    rows = []
    for t in targets:
        runs = compare_policies(
            env, budgets=(budget,), days=days, seeds=seeds,
            policies=("fsrs_target_retention",), target=t,
        )
        rows.append(
            {
                "target_retention": t,
                "mean_retention": float(runs["mean_retention"].mean()),
                "utilisation": float(runs["utilisation"].mean()),
            }
        )
    return pd.DataFrame(rows)
