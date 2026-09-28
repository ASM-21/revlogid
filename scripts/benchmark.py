"""Measure how each track scales, and turn that into a subsample recommendation.

Real review-log datasets are large enough that "does it finish" is a design
constraint, not an afterthought. A track that takes six hours per fold does not
get run, so it does not produce a finding. This script measures throughput on
generated data of increasing size, fits a scaling exponent, and extrapolates to
a target row count so you can pick subsample sizes before committing a session
to the real data rather than after.

    python scripts/benchmark.py --target-rows 5000000
    python scripts/benchmark.py --quick

What it does *not* do is tell you the tracks are fast enough. Where a track will
not finish at full size, the recommendation is a subsample, and a subsample is a
statement about power that belongs in that track's caveats.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

# a fit that takes longer than this per fold makes a five-fold harness painful
BUDGET_SECONDS = 120.0


def _timed(fn) -> tuple[float, object]:
    start = time.perf_counter()
    out = fn()
    return time.perf_counter() - start, out


def bench_curves(sizes: list[int]) -> list[dict]:
    from revlogid import synth
    from tracks.forgetting_curves.models import build, retention_rows

    rows = []
    for n in sizes:
        rs = synth.generate(n_learners=n, n_items=30, days=400, seed=1)
        df = retention_rows(rs.frame)
        for family, group in (
            ("exponential", None),
            ("power-law", None),
            ("two-component", None),
            ("two-component", "learner_id"),
            ("leitner", None),
        ):
            seconds, _ = _timed(lambda f=family, g=group: build(f, g).fit(df))
            rows.append(
                {
                    "track": "2 forgetting-curves",
                    "unit": f"{family}[{group or 'pooled'}] fit",
                    "rows": len(df),
                    "learners": n,
                    "seconds": seconds,
                }
            )
    return rows


def bench_item_difficulty(sizes: list[int]) -> list[dict]:
    from revlogid import synth
    from tracks.item_difficulty.models import build

    rows = []
    for n in sizes:
        rs = synth.generate_sessions(n_learners=n, n_items=60, seed=1)
        df = rs.frame
        for name in ("item-rate", "lexical", "irt-1pl", "irt-2pl", "bkt"):
            seconds, _ = _timed(lambda m=name: build(m).fit(df))
            rows.append(
                {
                    "track": "4 item-difficulty",
                    "unit": f"{name} fit",
                    "rows": len(df),
                    "learners": n,
                    "seconds": seconds,
                }
            )
    return rows


def bench_desirable_difficulty(sizes: list[int]) -> list[dict]:
    from revlogid import synth
    from tracks.desirable_difficulty.analysis import (
        EffectModel,
        build_pairs,
        residualise_latency,
    )

    rows = []
    for n in sizes:
        rs = synth.generate(n_learners=n, n_items=30, days=400, seed=1)
        pairs = residualise_latency(build_pairs(rs.frame))
        seconds, _ = _timed(
            lambda: EffectModel("latency_resid", absorb=True, maxiter=150).fit(pairs)
        )
        rows.append(
            {
                "track": "5 desirable-difficulty",
                "unit": "absorbed logit fit (x200 for the bootstrap)",
                "rows": len(pairs),
                "learners": n,
                "seconds": seconds,
            }
        )
    return rows


def bench_interference(sizes: list[int]) -> list[dict]:
    from revlogid import synth
    from tracks.interference.analysis import (
        AbsorbedLogit,
        build_sessions,
        neighbour_features,
    )
    from tracks.interference.similarity import SimilarityTable

    rows = []
    for n in sizes:
        rs = synth.generate_sessions(n_learners=n, n_items=60, seed=1)
        table = SimilarityTable.from_frame(rs.frame)
        sessions = build_sessions(rs.frame)
        seconds, feats = _timed(
            lambda: neighbour_features(sessions, table, channel="orthographic")
        )
        rows.append(
            {
                "track": "6 interference",
                "unit": "neighbour features",
                "rows": len(sessions),
                "learners": n,
                "seconds": seconds,
            }
        )
        seconds, _ = _timed(
            lambda: AbsorbedLogit("orthographic_max", maxiter=150).fit(feats)
        )
        rows.append(
            {
                "track": "6 interference",
                "unit": "absorbed logit fit (x30 for the permutation null)",
                "rows": len(sessions),
                "learners": n,
                "seconds": seconds,
            }
        )
    return rows


def bench_attrition(sizes: list[int]) -> list[dict]:
    from revlogid import synth
    from tracks.attrition.analysis import build_subjects, cox_ph

    rows = []
    for n in sizes:
        rs = synth.generate(n_learners=n, n_items=25, days=700, seed=4)
        seconds, subjects = _timed(lambda: build_subjects(rs.frame, 30))
        rows.append(
            {
                "track": "7 attrition",
                "unit": "subject table",
                "rows": len(rs.frame),
                "learners": n,
                "seconds": seconds,
            }
        )
        if subjects["event"].sum() >= 5:
            seconds, _ = _timed(lambda: cox_ph(subjects))
            rows.append(
                {
                    "track": "7 attrition",
                    "unit": "cox fit",
                    "rows": len(rs.frame),
                    "learners": n,
                    "seconds": seconds,
                }
            )
    return rows


def scaling(results: pd.DataFrame, target_rows: int) -> pd.DataFrame:
    """Fit seconds ~ rows**k per unit and extrapolate to ``target_rows``.

    Two points is enough for an exponent and not enough for confidence, so the
    exponent is reported rather than hidden inside the estimate. An exponent
    near 1 is linear and safe to extrapolate; near 2 it is quadratic and the
    extrapolation is optimistic at best.
    """
    out = []
    for (track, unit), g in results.groupby(["track", "unit"]):
        g = g.sort_values("rows")
        if len(g) < 2 or g["seconds"].min() <= 0:
            continue
        x = np.log(g["rows"].to_numpy(dtype="float64"))
        y = np.log(np.maximum(g["seconds"].to_numpy(dtype="float64"), 1e-6))
        k, c = np.polyfit(x, y, 1)
        predicted = float(np.exp(c) * target_rows**k)
        feasible = predicted <= BUDGET_SECONDS
        max_rows = (
            float((BUDGET_SECONDS / np.exp(c)) ** (1.0 / k)) if k > 0 else float("inf")
        )
        out.append(
            {
                "track": track,
                "unit": unit,
                "exponent": float(k),
                "seconds_at_target": predicted,
                "feasible_at_target": feasible,
                "rows_within_budget": min(max_rows, 1e12),
            }
        )
    return pd.DataFrame(out).sort_values("seconds_at_target", ascending=False)


def recommendations(est: pd.DataFrame, target_rows: int) -> list[str]:
    lines = []
    tight = est[~est["feasible_at_target"]]
    if tight.empty:
        lines.append(
            f"Every measured unit fits inside {BUDGET_SECONDS:.0f}s at "
            f"{target_rows:,} rows. Run at full size."
        )
        return lines
    lines.append(
        f"At {target_rows:,} rows these exceed the {BUDGET_SECONDS:.0f}s per-fit "
        "budget. Subsample whole learners, never rows: thinning rows breaks the "
        "sequences the state models and the session features depend on."
    )
    for _, r in tight.iterrows():
        lines.append(
            f"  - {r['track']} / {r['unit']}: about {r['seconds_at_target']:,.0f}s "
            f"at target (exponent {r['exponent']:.2f}); stay under roughly "
            f"{r['rows_within_budget']:,.0f} rows"
        )
    lines.append(
        "A subsample is a statement about power, so whatever you pick belongs in "
        "that track's caveats, not just in a command line."
    )
    return lines


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target-rows", type=int, default=1_000_000)
    ap.add_argument("--quick", action="store_true",
                    help="two small sizes; enough for an exponent, not for confidence")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    sizes = [15, 40] if args.quick else [20, 60, 140]
    rows: list[dict] = []
    for name, fn in (
        ("2 forgetting-curves", bench_curves),
        ("4 item-difficulty", bench_item_difficulty),
        ("5 desirable-difficulty", bench_desirable_difficulty),
        ("6 interference", bench_interference),
        ("7 attrition", bench_attrition),
    ):
        print(f"benchmarking {name} ...", flush=True)
        rows += fn(sizes)

    results = pd.DataFrame(rows)
    est = scaling(results, args.target_rows)

    pd.set_option("display.width", 200)
    print("\n=== measured ===")
    print(results.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\n=== extrapolated to {args.target_rows:,} rows ===")
    print(est.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    print("\n=== recommendation ===")
    for line in recommendations(est, args.target_rows):
        print(line)

    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        results.to_csv(args.out / "benchmark_measured.csv", index=False)
        est.to_csv(args.out / "benchmark_scaling.csv", index=False)
        print(f"\nwrote {args.out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
