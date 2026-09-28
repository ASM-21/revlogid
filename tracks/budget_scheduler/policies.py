"""Scheduling policies and the exact-versus-greedy gap for track 3.

Policies, in increasing order of how hard they are to beat:

``review_all_due``
    Everything whose retrievability has fallen below a threshold, oldest first,
    truncated at the budget. What a naive app does.
``sm2``
    Fixed multiplicative intervals, doubling on success and resetting on lapse.
    Beating this is a published result and is included only as a check that the
    harness reproduces known behaviour.
``fsrs_target_retention``
    Schedule each item to come due when its predicted retrievability hits a
    target, then under a binding budget review the items furthest past due.
    This is the real baseline: it is what a modern scheduler does.
``greedy_marginal``
    Pick the items with the largest marginal gain in horizon-end retention per
    review. Shippable.

The exact optimum is not available for the full multi-review problem, so this
module does not pretend otherwise. :func:`optimality_gap` solves a scoped
relaxation exactly with a MILP and measures the greedy heuristic against it on
that relaxation, which is an honest bound on how much the heuristic gives up.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import LinearConstraint, milp

from .env import MemoryEnv


def review_all_due(env: MemoryEnv, day: float, budget: int,
                   threshold: float = 0.9) -> np.ndarray:
    r = env.current_retrievability(day)
    due = np.flatnonzero(r < threshold)
    return due[np.argsort(r[due])][:budget]


def sm2(env: MemoryEnv, day: float, budget: int, state: dict) -> np.ndarray:
    """Fixed-interval scheduling with no model of the learner."""
    due_at = state.setdefault("due_at", np.zeros(env.n_items))
    due = np.flatnonzero(due_at <= day)
    order = due[np.argsort(due_at[due])][:budget]
    return order


def fsrs_target_retention(env: MemoryEnv, day: float, budget: int,
                          target: float = 0.9) -> np.ndarray:
    """Due when predicted retrievability hits ``target``; most overdue first."""
    interval = env.interval_for_retention(target)
    overdue = (day - env.last_review) - interval
    due = np.flatnonzero(overdue >= 0.0)
    return due[np.argsort(-overdue[due])][:budget]


def greedy_marginal(env: MemoryEnv, day: float, budget: int,
                    horizon: float = 30.0) -> np.ndarray:
    """Largest expected gain in *integrated* retention over the next ``horizon``.

    The gain is the area under the retrievability curve with the review minus
    the area without it. Scoring the gain at a single future date instead is the
    obvious formulation and it is wrong: it ignores everything that happens in
    between, so the policy defers items that are about to be forgotten and ends
    up behind a naive due-first scheduler. The evaluation metric is retention
    averaged over the run, and the objective has to match it.
    """
    if budget <= 0:
        return np.array([], dtype="int64")
    age = day - env.last_review
    r_now = env.current_retrievability(day)
    without = env.integrated_retrievability(age, env.stability, horizon)
    s_success = env.stability_after_success(r_now, env.stability)
    s_lapse = env.stability_after_lapse(env.stability)
    with_review = r_now * env.integrated_retrievability(0.0, s_success, horizon) + (
        1.0 - r_now
    ) * env.integrated_retrievability(0.0, s_lapse, horizon)
    gain = with_review - without
    picked = np.argsort(-gain)[:budget]
    return picked[gain[picked] > 0.0]


POLICIES = ("review_all_due", "sm2", "fsrs_target_retention", "greedy_marginal")


# --------------------------------------------------------------------------
# exact relaxation
# --------------------------------------------------------------------------


def relaxation_values(env: MemoryEnv, days: np.ndarray, horizon: float) -> np.ndarray:
    """value[i, t]: item i's retrievability at the horizon if reviewed on day t.

    Scoped to at most one review per item over the window, which is what makes
    the problem exactly solvable. State the restriction wherever this number is
    quoted: it is a lower bound on what a multi-review optimum could achieve.
    """
    r_at_t = env.retrievability(
        days[None, :] - env.last_review[:, None], env.stability[:, None]
    )
    s_succ = env.stability_after_success(r_at_t, env.stability[:, None])
    s_lapse = env.stability_after_lapse(env.stability)[:, None] * np.ones_like(r_at_t)
    remaining = horizon - days[None, :]
    val = r_at_t * env.retrievability(remaining, s_succ) + (
        1.0 - r_at_t
    ) * env.retrievability(remaining, s_lapse)
    return val


def milp_schedule(env: MemoryEnv, days: np.ndarray, budget: int,
                  horizon: float) -> tuple[float, np.ndarray]:
    """Exact optimum of the one-review-per-item relaxation, via HiGHS.

    Variables x[i, t] in {0, 1}. Constraints: at most ``budget`` reviews on any
    day, at most one review per item over the window. Objective: total
    horizon-end retrievability, counting an unreviewed item at its decayed
    value.
    """
    n_items, n_days = env.n_items, len(days)
    value = relaxation_values(env, days, horizon)
    baseline = env.retrievability(horizon - env.last_review, env.stability)
    gain = (value - baseline[:, None]).ravel()

    rows, cols, data = [], [], []
    for t in range(n_days):  # daily budget
        for i in range(n_items):
            rows.append(t)
            cols.append(i * n_days + t)
            data.append(1.0)
    for i in range(n_items):  # one review per item
        for t in range(n_days):
            rows.append(n_days + i)
            cols.append(i * n_days + t)
            data.append(1.0)

    import scipy.sparse as sp

    a = sp.coo_matrix(
        (data, (rows, cols)), shape=(n_days + n_items, n_items * n_days)
    ).tocsr()
    lb = np.concatenate([np.zeros(n_days), np.zeros(n_items)])
    ub = np.concatenate([np.full(n_days, budget), np.ones(n_items)])

    res = milp(
        c=-gain,
        constraints=LinearConstraint(a, lb, ub),
        integrality=np.ones(n_items * n_days),
        bounds=(0, 1),
    )
    if not res.success:
        raise RuntimeError(f"MILP failed: {res.message}")
    x = np.asarray(res.x).reshape(n_items, n_days)
    total = float(baseline.sum() + np.sum(gain.reshape(n_items, n_days) * x))
    return total / n_items, x


def greedy_schedule(env: MemoryEnv, days: np.ndarray, budget: int,
                    horizon: float) -> tuple[float, np.ndarray]:
    """Greedy on the same relaxation, so the gap is apples to apples."""
    n_items, n_days = env.n_items, len(days)
    value = relaxation_values(env, days, horizon)
    baseline = env.retrievability(horizon - env.last_review, env.stability)
    gain = value - baseline[:, None]

    x = np.zeros((n_items, n_days))
    remaining = np.full(n_days, budget)
    used = np.zeros(n_items, dtype=bool)
    order = np.argsort(-gain, axis=None)
    for flat in order:
        i, t = divmod(int(flat), n_days)
        if used[i] or remaining[t] <= 0 or gain[i, t] <= 0:
            continue
        x[i, t] = 1.0
        used[i] = True
        remaining[t] -= 1
    total = float(baseline.sum() + np.sum(gain * x))
    return total / n_items, x


def optimality_gap(env: MemoryEnv, budget: int, days: int = 14,
                   horizon: float | None = None) -> dict:
    """How much the shippable heuristic gives up against the exact optimum."""
    grid = np.arange(days, dtype="float64")
    horizon = float(horizon if horizon is not None else days + 30.0)
    exact, _ = milp_schedule(env.copy(), grid, budget, horizon)
    greedy, _ = greedy_schedule(env.copy(), grid, budget, horizon)
    return {
        "budget": budget,
        "milp_retention": exact,
        "greedy_retention": greedy,
        "gap": exact - greedy,
        "gap_pct": 100.0 * (exact - greedy) / exact if exact else float("nan"),
        "note": "one-review-per-item relaxation; a lower bound on the true optimum",
    }
