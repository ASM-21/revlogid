"""Compute what each track could detect, and write it where the caveats go.

    python scripts/power_report.py --quick
    python scripts/power_report.py --reps 20 --out results/power

Only tracks whose generator has a planted knob can be measured this way, which
is currently track 5 (desirable difficulty) and track 6 (interference). That is
a limitation worth stating rather than hiding: a track without a planted effect
has no power curve here, and its nulls are correspondingly harder to interpret.

Every curve includes a zero-effect point. It is not part of the curve; it
measures the false positive rate, and an uncalibrated test gets its power figure
suppressed rather than reported, because power computed from p-values that do
not hold their nominal rate is meaningless.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from revlogid import power, synth  # noqa: E402


def track5_curve(n_learners: int, reps: int, sizes) -> power.PowerCurve:
    from tracks.desirable_difficulty.analysis import (
        build_pairs,
        cluster_bootstrap,
        residualise_latency,
    )

    def generate(effect: float, seed: int):
        rs = synth.generate(
            n_learners=n_learners, n_items=30, days=400, seed=seed,
            desirable_difficulty=effect,
        )
        return residualise_latency(build_pairs(rs.frame))

    def detect(pairs) -> bool:
        return bool(
            cluster_bootstrap(pairs, n_boot=30, seed=0, control_for_grade=True)[
                "excludes_zero"
            ]
        )

    return power.power_curve(
        generate, detect, effect_sizes=sizes, n_reps=reps,
        label=f"track 5 desirable difficulty, {n_learners} learners",
    )


def track6_curve(n_learners: int, reps: int, sizes) -> power.PowerCurve:
    from tracks.interference import run as interference_run

    def generate(effect: float, seed: int):
        return synth.generate_sessions(
            n_learners=n_learners, n_items=40, seed=seed,
            interference=effect, n_courses=3,
        )

    def detect(rs) -> bool:
        out = interference_run(rs, channels=("orthographic",), n_perm=20, seed=0)
        row = out["interference"].iloc[0]
        return bool(row.get("assessable") and row.get("beyond_scheduling"))

    return power.power_curve(
        generate, detect, effect_sizes=sizes, n_reps=reps,
        label=f"track 6 interference, {n_learners} learners",
    )


def track6_learner_curve(reps: int, sizes) -> pd.DataFrame:
    from tracks.interference import run as interference_run

    def generate(n: int, seed: int):
        return synth.generate_sessions(
            n_learners=n, n_items=40, seed=seed, interference=1.0, n_courses=3
        )

    def detect(rs) -> bool:
        out = interference_run(rs, channels=("orthographic",), n_perm=20, seed=0)
        row = out["interference"].iloc[0]
        return bool(row.get("assessable") and row.get("beyond_scheduling"))

    return power.sample_size_curve(
        generate, detect, sizes, n_reps=reps,
        label="track 6 interference at a planted effect of 1.0",
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--learners", type=int, default=50)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    sizes = (0.0, 1.0, 2.0) if args.quick else (0.0, 0.5, 1.0, 2.0, 3.0)
    learner_sizes = (25, 50) if args.quick else (25, 50, 100)

    curves = [
        track6_curve(args.learners, args.reps, sizes),
        track5_curve(args.learners, args.reps, sizes),
    ]

    rows = []
    print()
    for c in curves:
        print(f"=== {c.label} ===")
        print(c.to_frame().to_string(index=False, float_format=lambda v: f"{v:.2f}"))
        for note in c.notes:
            print(f"  {note}")
        print(f"  {c.statement()}")
        print()
        for size, p in zip(c.effect_sizes, c.power):
            rows.append(
                {
                    "label": c.label,
                    "effect_size": size,
                    "power": p,
                    "n_reps": c.n_reps,
                    "false_positive_rate": c.false_positive_rate,
                    "calibrated": c.calibrated,
                    "mde": c.minimum_detectable_effect,
                }
            )

    print("=== learners needed for track 6 at a planted effect of 1.0 ===")
    learner_curve = track6_learner_curve(args.reps, learner_sizes)
    print(learner_curve.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    enough = power.smallest_sufficient(learner_curve)
    print(
        "  smallest sufficient learner count tried: "
        + (str(enough) if enough else "none of the sizes tried reached 80% power")
    )

    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(args.out / "power_curves.csv", index=False)
        learner_curve.to_csv(args.out / "power_by_learner_count.csv", index=False)
        (args.out / "power.md").write_text(
            "\n\n".join(["## Power", "", *[c.statement() for c in curves]]) + "\n"
        )
        print(f"\nwrote {args.out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
