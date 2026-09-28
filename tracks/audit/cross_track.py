"""Track 9 applied to the other tracks.

Each function here attacks one track's headline by a route that shares as little
machinery as possible with the original: a different seed, a different subsample,
a different pooling regime, or a different modelling assumption.

Every one of them can return "fails". That is the point. A falsification track
that always confirms is not doing anything.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from revlogid.schema import ReviewSet

from .checks import (
    AuditResult,
    aggregation_ratio,
    assumption_sweep,
    audit_table,
    grade,
    replication_audit,
    sample_size_sweep,
    seed_sweep,
    summary_line,
)


def audit_track2_decomposition(rs: ReviewSet, seeds=(0, 1, 2),
                               n_splits: int = 3) -> list[AuditResult]:
    """Re-derive track 2's two designed contrasts under different split seeds."""
    from tracks.forgetting_curves import compare, decomposition, summarise

    def contrast(key):
        def fn(seed):
            s = summarise(compare(rs, n_splits=n_splits, seed=seed))
            return decomposition(s)[key]

        return fn

    out = []
    for key, label in (
        ("shape_effect", "track2: power law beats exponential (decay shape)"),
        ("strength_effect", "track2: recursive state beats feature strength"),
        ("heuristic_gap", "track2: fitted families beat the Leitner lookup table"),
    ):
        out.append(grade(label, seed_sweep(contrast(key), seeds)))
    return out


def audit_track3_assumption_dependence(budget: int = 20, days: int = 60,
                                       n_items: int = 100) -> list[AuditResult]:
    """Track 3's conclusion versus the memory model it assumed."""
    from tracks.budget_scheduler import sensitivity_over_models

    sens = sensitivity_over_models(budgets=(budget,), days=days, seeds=(0, 1),
                                   n_items=n_items)
    sweep = assumption_sweep(sens, "abs_gain", "environment")
    res = grade("track3: greedy beats the FSRS-style baseline", sweep)
    if sweep["conclusion_is_about_the_assumption"]:
        res.detail += (
            "; the sign depends on the assumed curve family, so this is a claim "
            "about the memory model rather than about scheduling"
        )
    return [res]


def audit_track4_regime_dependence(rs: ReviewSet, seeds=(0, 1, 2),
                                   n_splits: int = 3) -> list[AuditResult]:
    """Track 4's headline is regime-dependent by construction; verify it."""
    from tracks.item_difficulty import compare, summarise
    from tracks.item_difficulty.compare import headline

    def gap(regime):
        def fn(seed):
            s = summarise(
                compare(rs, models=("item-rate", "lexical", "irt-1pl"),
                        n_splits=n_splits, seed=seed, regime=regime)
            )
            return headline(s)["gap_nats"]

        return fn

    out = []
    for regime in ("cold-learner", "known-learner"):
        out.append(
            grade(f"track4: IRT beats the best heuristic ({regime})",
                  seed_sweep(gap(regime), seeds))
        )
    both = pd.DataFrame(
        {
            "regime": ["cold-learner", "known-learner"],
            "gap": [gap("cold-learner")(0), gap("known-learner")(0)],
        }
    )
    sweep = assumption_sweep(both, "gap", "regime")
    res = grade("track4: IRT beats heuristics, regardless of regime", sweep)
    if sweep["verdict"] == "reversed":
        res.detail += (
            "; the two regimes disagree, so no single regime-free number exists "
            "and any quote must name its regime"
        )
    out.append(res)
    return out


def audit_track5_clustering(rs: ReviewSet, n_boot: int = 40) -> list[AuditResult]:
    """Does track 5's interval survive being computed the naive way, and vice versa."""
    from tracks.desirable_difficulty import (
        EffectModel,
        build_pairs,
        cluster_bootstrap,
        residualise_latency,
    )

    pairs = residualise_latency(build_pairs(rs.frame))
    clustered = cluster_bootstrap(pairs, n_boot=n_boot, seed=0)
    rng = np.random.default_rng(0)
    naive = [
        EffectModel("latency_resid", absorb=True, maxiter=150)
        .fit(pairs.iloc[rng.integers(0, len(pairs), len(pairs))].reset_index(drop=True))
        .effect
        for _ in range(n_boot)
    ]
    naive_lo, naive_hi = np.percentile(naive, [2.5, 97.5])
    clustered_width = clustered["ci_high"] - clustered["ci_low"]
    naive_width = float(naive_hi - naive_lo)
    ratio = clustered_width / naive_width if naive_width else float("inf")
    verdict = "holds" if ratio > 1.05 else "qualified"
    if ratio > 1.05:
        reading = (
            "a row bootstrap treats one learner's many reviews as independent "
            "draws and understates the interval, so the clustered version is the "
            "one to quote"
        )
    else:
        reading = (
            "the clustered interval is NOT wider here, which usually means too "
            "few learners for the cluster bootstrap to resolve; do not read this "
            "as evidence that clustering does not matter, read it as too few "
            "clusters to test it"
        )
    return [
        AuditResult(
            claim="track5: the reported interval accounts for clustering in learners",
            verdict=verdict,
            original=clustered_width,
            rederived=naive_width,
            detail=(
                f"the learner-clustered interval is {ratio:.2f}x the width of a "
                f"row-level bootstrap ({clustered['n_learners']} learners). "
                + reading
            ),
            evidence={"clustered": clustered, "naive_ci": [naive_lo, naive_hi]},
        )
    ]


def audit_track7_threshold(rs: ReviewSet, thresholds=(10, 20, 30)) -> list[AuditResult]:
    """Track 7's answer versus the arbitrary definition of dropout."""
    from revlogid.schema import CapabilityError
    from tracks.attrition import run as attrition_run

    try:
        out = attrition_run(rs, thresholds=thresholds)
    except CapabilityError as exc:
        # a track that cannot run on this source is not a passing audit
        return [
            AuditResult(
                claim="track7: hazard ratios",
                verdict="qualified",
                original=None,
                rederived=None,
                detail=f"not re-derivable on this source: {str(exc).splitlines()[-1]}",
            )
        ]
    stability = out["stability"]
    table = out["table"]
    hr_cols = [c for c in table.columns if c.startswith("hr_")]
    results = []
    for c in hr_cols:
        usable = table[table.get("usable", False) == True]  # noqa: E712
        if c not in usable:
            continue
        logs = np.log(usable[c].to_numpy(dtype="float64"))
        results.append(
            grade(f"track7: hazard direction for {c[3:]}",
                  {**_verdict_from(logs), "negligible_band": 0.05})
        )
    if not results:
        results.append(
            AuditResult(
                claim="track7: hazard ratios",
                verdict="qualified",
                original=None,
                rederived=None,
                detail=stability.get("verdict", "not assessable"),
            )
        )
    return results


def _verdict_from(values: np.ndarray, negligible: float = 0.05) -> dict:
    from .checks import three_way_verdict

    return three_way_verdict(values, negligible)


def audit_track6_analyst_choices(rs: ReviewSet, windows=(1, 3, 6),
                                 n_perm: int = 12) -> list[AuditResult]:
    """Track 6's neighbour window is an analyst choice. Re-derive across it.

    A signal that survives the permutation null at one window and not at another
    is a signal about the window, not about interference.
    """
    from revlogid.schema import CapabilityError
    from tracks.interference import run as interference_run

    try:
        by_window = []
        for window in windows:
            out = interference_run(rs, channels=("orthographic",), window=window,
                                   n_perm=n_perm, seed=0)
            row = out["interference"].iloc[0]
            if not row.get("assessable"):
                continue
            by_window.append(
                {"window": window, "observed": float(row["observed"]),
                 "beyond": bool(row["beyond_scheduling"])}
            )
        if len(by_window) < 2:
            raise CapabilityError("too few assessable windows to compare")
    except CapabilityError as exc:
        return [
            AuditResult(
                claim="track6: interference signal",
                verdict="qualified",
                original=None,
                rederived=None,
                detail=f"not re-derivable on this source: {str(exc).splitlines()[-1]}",
            )
        ]

    frame = pd.DataFrame(by_window)
    sweep = assumption_sweep(frame, "observed", "window")
    res = grade("track6: interference coefficient holds across neighbour windows",
                sweep)
    if frame["beyond"].nunique() > 1:
        res.verdict = "fails"
        res.detail = (
            "the significance verdict changes with the neighbour window "
            f"({frame.to_dict('records')}); the window was an analyst choice and "
            "the result is a statement about it"
        )
    return [res]


def audit_track8_timezone_assumption(rs: ReviewSet,
                                     offsets=(-8.0, 0.0, 5.5)) -> list[AuditResult]:
    """Track 8's clock half rests on an assumed UTC offset. Vary it.

    A learner's local hour is not in the data. If the timing effect moves across
    plausible offsets, the finding is about the assumption, which is the case the
    track's guard exists to keep visible rather than to resolve.
    """
    from revlogid.schema import CapabilityError
    from tracks.timing import run_clock_half

    rows = []
    for offset in offsets:
        try:
            out = run_clock_half(rs, utc_offset_hours=offset)
        except (CapabilityError, ValueError) as exc:
            return [
                AuditResult(
                    claim="track8: timing effect beyond interval",
                    verdict="qualified",
                    original=None,
                    rederived=None,
                    detail=f"clock half not runnable here: {str(exc).splitlines()[0]}",
                )
            ]
        rows.append(
            {
                "offset": offset,
                "gain": float(out["nll_per_exercise_gain"]),
                "significant": bool(out["significant_at_01"]),
            }
        )
    frame = pd.DataFrame(rows)
    sweep = assumption_sweep(frame, "gain", "offset", negligible=1e-5)
    res = grade("track8: clock-timing gain survives the timezone assumption", sweep)
    if frame["significant"].nunique() > 1:
        res.verdict = "fails"
        res.detail = (
            "significance flips across assumed UTC offsets "
            f"({frame.to_dict('records')}); local hour is not in the data, so this "
            "is a result about the assumption"
        )
    return [res]


def audit_track8_session_half(rs: ReviewSet,
                              fractions=(0.15, 0.25, 0.4)) -> list[AuditResult]:
    """The session half has a holdout fraction. Re-derive across it."""
    from tracks.timing import run_session_half

    rows = []
    for frac in fractions:
        out = run_session_half(rs, holdout_frac=frac)
        rows.append({"holdout": frac, "gain": float(out["nll_per_exercise_gain"])})
    sweep = assumption_sweep(pd.DataFrame(rows), "gain", "holdout", negligible=1e-5)
    return [grade("track8: session-position gain holds across holdout fractions",
                  sweep)]


def audit_aggregation_level(rs: ReviewSet) -> list[AuditResult]:
    """The error family that has cost the most in previous repos.

    Correlate elapsed interval with recall at the row level and at the
    learner-mean level, and report the overstatement factor.
    """
    df = rs.frame.dropna(subset=["elapsed_days"]).copy()
    df["log_elapsed"] = np.log1p(df["elapsed_days"].astype("float64"))
    res = aggregation_ratio(df, "log_elapsed", "outcome", "learner_id")
    if not res.get("assessable"):
        return [
            AuditResult(
                claim="interval-recall association, aggregation level",
                verdict="qualified",
                original=None,
                rederived=None,
                detail=res.get("reason", "not assessable"),
            )
        ]
    return [
        AuditResult(
            claim="interval-recall association is quoted at the row level",
            verdict="holds" if not res["conflated"] else "fails",
            original=res["aggregated_r"],
            rederived=res["row_level_r"],
            detail=(
                f"learner-mean correlation {res['aggregated_r']:+.3f} vs row-level "
                f"{res['row_level_r']:+.3f}, an overstatement factor of "
                f"{res['overstatement_factor']:.2f}x. {res['note']}"
            ),
            evidence=res,
        )
    ]


def run_full_audit(
    curve_rs: ReviewSet,
    session_rs: ReviewSet,
    quick: bool = False,
) -> tuple[pd.DataFrame, str]:
    """Every cross-track check. ``quick`` trims seeds for a CI-sized run."""
    seeds = (0, 1) if quick else (0, 1, 2)
    n_splits = 2 if quick else 3
    results: list[AuditResult] = []
    results += audit_aggregation_level(curve_rs)
    results += audit_track2_decomposition(curve_rs, seeds=seeds, n_splits=n_splits)
    results += audit_track3_assumption_dependence(
        days=40 if quick else 60, n_items=60 if quick else 100
    )
    results += audit_track4_regime_dependence(session_rs, seeds=seeds,
                                              n_splits=n_splits)
    results += audit_track5_clustering(curve_rs, n_boot=20 if quick else 60)
    results += audit_track6_analyst_choices(
        session_rs, windows=(1, 3) if quick else (1, 3, 6), n_perm=8 if quick else 20
    )
    results += audit_track7_threshold(curve_rs)
    results += audit_track8_session_half(curve_rs)
    results += audit_track8_timezone_assumption(session_rs)
    return audit_table(results), summary_line(results)
