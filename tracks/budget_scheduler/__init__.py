"""Track 3: does a retention-maximising schedule beat FSRS under a fixed budget."""

from .env import MemoryEnv, env_from_track2
from .policies import POLICIES, greedy_schedule, milp_schedule, optimality_gap
from .simulate import (
    compare_policies,
    headline_vs_fsrs,
    sanity_vs_known_results,
    sensitivity_over_models,
    horizon_sweep,
    sign_is_stable,
    simulate,
    target_sweep,
    summarise,
)

__all__ = [
    "MemoryEnv", "env_from_track2", "POLICIES", "optimality_gap",
    "milp_schedule", "greedy_schedule", "simulate", "compare_policies",
    "summarise", "headline_vs_fsrs", "sanity_vs_known_results",
    "sensitivity_over_models", "sign_is_stable", "horizon_sweep", "target_sweep",
]
