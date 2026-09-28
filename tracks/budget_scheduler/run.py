"""Track 3 entry point.

    python -m tracks.budget_scheduler.run --out results/budget_scheduler

Unlike tracks 2 and 4 this one has no dataset argument, because it is a
simulation. That is the headline caveat and the runner puts it in the first line
of the findings file rather than in a footnote.

``--anki-root`` optionally fits the track 2 memory model on real data and uses
it as the environment, which replaces the hand-set dynamics with fitted ones.
Without it the environment parameters are stated defaults, and the findings say
so.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from revlogid import provenance

from .env import MemoryEnv, env_from_track2
from .policies import optimality_gap
from .simulate import (
    compare_policies,
    headline_vs_fsrs,
    horizon_sweep,
    sanity_vs_known_results,
    sensitivity_over_models,
    sign_is_stable,
    summarise,
    target_sweep,
)

BUDGETS = (5, 10, 20, 40)


def _figures(runs: pd.DataFrame, sens: pd.DataFrame, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = summarise(runs)
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    for policy in sorted(s["policy"].unique()):
        sub = s[s["policy"] == policy].sort_values("budget")
        ax.errorbar(sub["budget"], sub["mean_retention"], yerr=sub["sd"],
                    marker="o", ms=4, capsize=2, lw=1.4, label=policy)
    ax.set_xlabel("daily review budget")
    ax.set_ylabel("retention, averaged over the run")
    ax.set_title("Retention under a fixed daily budget")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "budget_curve.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    x = np.arange(len(sens))
    colors = ["#c44e52" if g < 0 else "#55a868" for g in sens["abs_gain"]]
    ax.bar(x, sens["pct_gain"], color=colors)
    ax.axhline(0, color="0.3", lw=1)
    ax.set_xticks(x, [f"{e}\nb={b}" for e, b in zip(sens["environment"],
                                                    sens["budget"])], fontsize=7)
    ax.set_ylabel("greedy vs FSRS, % retention")
    ax.set_title("Does the conclusion depend on the assumed memory model?")
    fig.tight_layout()
    fig.savefig(out / "model_sensitivity.png", dpi=150)
    plt.close(fig)


def _findings(env_desc: str, s: pd.DataFrame, head: dict, sanity: dict,
              sens: pd.DataFrame, hsweep: pd.DataFrame, gap: dict,
              cmd: str) -> str:
    stable = sign_is_stable(sens)
    decisive = abs(head["abs_gain"]) > head["sd_of_paired_difference"]
    verdict = "beats" if head["abs_gain"] > 0 else "does not beat"
    return "\n".join(
        [
            "## Track 3: budget-constrained scheduling",
            "",
            "**This is a simulation against a fitted memory model, not a live "
            "A/B result.** Every number below is conditional on the assumed "
            "memory dynamics being roughly right, which is why the sensitivity "
            "table is part of the finding rather than an appendix.",
            "",
            f"Environment: {env_desc}",
            "",
            f"**Headline.** At a budget of {head['budget']} reviews per day, the "
            f"greedy marginal-gain policy {verdict} the FSRS-style "
            f"target-retention policy: {head['greedy_retention']:.4f} vs "
            f"{head['fsrs_retention']:.4f} mean retention, a difference of "
            f"{head['abs_gain']:+.4f} ({head['pct_gain']:+.2f}%), paired sd "
            f"{head['sd_of_paired_difference']:.4f} across {head['n_seeds']} "
            f"seeds. Same sign in every seed: {head['same_sign_every_seed']}. "
            + ("Outside one paired sd." if decisive else
               "Inside one paired sd, so not decisive."),
            "",
            "**Sanity check against known results.** SM-2 and "
            "review-everything-due are expected to lose; they are here to show "
            "the harness reproduces published behaviour, and are not findings. "
            f"Greedy beats SM-2: {sanity['greedy_beats_sm2']}. Greedy beats "
            f"review-all-due: {sanity['greedy_beats_review_all_due']}.",
            "",
            "**Does the conclusion survive a different memory model?** "
            + (
                "Yes: the sign of the greedy-versus-FSRS gap is the same under "
                "every assumed curve family tested."
                if stable
                else "**No.** The sign flips between assumed curve families, "
                "so this result is a statement about the memory model, not "
                "about scheduling. That instability is the finding."
            ),
            "",
            sens.to_markdown(index=False, floatfmt=".4f"),
            "",
            "**The greedy policy has a knob.** Its planning horizon changes the "
            "comparison, so quoting one number without this sweep hides that "
            "the result is tunable. The FSRS baseline's target retention is "
            "swept for the same reason: tune both or neither.",
            "",
            hsweep.to_markdown(index=False, floatfmt=".4f"),
            "",
            "**Optimality gap.** On a one-review-per-item relaxation solved "
            f"exactly with a MILP, the greedy heuristic gives up "
            f"{gap['gap_pct']:.3f}% of the optimum "
            f"({gap['greedy_retention']:.4f} vs {gap['milp_retention']:.4f}). "
            "The relaxation is a lower bound on the true multi-review optimum, "
            "which is not exactly solvable at this size; the gap is reported on "
            "the relaxation only.",
            "",
            "**What would falsify this.** A sign flip under a different fitted "
            "memory model, a different budget, or a longer run. A greedy "
            "horizon tuned on the same runs it is evaluated on would also "
            "invalidate the comparison, which is why the sweep is reported "
            "rather than the best row of it.",
            "",
            "**Full policy table**",
            "",
            s.to_markdown(index=False, floatfmt=".4f"),
            "",
            f"**Reproduce.** `{cmd}`",
            "",
        ]
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--anki-root", type=Path, default=None,
                    help="fit the track 2 model on real data and use it as the env")
    ap.add_argument("--users", type=int, default=200)
    ap.add_argument("--family", default="two-component",
                    choices=["two-component", "power-law", "exponential"])
    ap.add_argument("--items", type=int, default=200)
    ap.add_argument("--days", type=int, default=90)
    ap.add_argument("--budget", type=int, default=20)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", type=Path, default=Path("results/budget_scheduler"))
    args = ap.parse_args()

    if args.anki_root:
        from revlogid.adapters import anki_revlogs
        from tracks.forgetting_curves.models import build as build_curve
        from tracks.forgetting_curves.models import retention_rows

        rs = anki_revlogs.load(args.anki_root, users=args.users)
        model = build_curve(args.family).fit(retention_rows(rs.frame))
        env = env_from_track2(model, n_items=args.items, seed=0)
        env_desc = (
            f"track 2 `{args.family}` fitted on {rs.header()}, "
            f"{args.items} simulated items"
        )
    else:
        env = MemoryEnv(n_items=args.items, seed=0)
        env_desc = (
            f"stated defaults (power law, decay {env.decay}, growth {env.growth}, "
            f"lapse retention {env.lapse_keep}), {args.items} items. No real data "
            "was used; pass --anki-root to fit the dynamics instead."
        )

    seeds = tuple(range(args.seeds))
    runs = compare_policies(env, budgets=BUDGETS, days=args.days, seeds=seeds)
    s = summarise(runs)
    head = headline_vs_fsrs(runs, budget=args.budget)
    sanity = sanity_vs_known_results(runs, budget=args.budget)
    sens = sensitivity_over_models(budgets=(args.budget,), days=args.days,
                                   seeds=seeds[:3], n_items=args.items)
    hsweep = horizon_sweep(env, budget=args.budget, days=args.days, seeds=seeds[:3])
    tsweep = target_sweep(env, budget=args.budget, days=args.days, seeds=seeds[:3])
    gap = optimality_gap(env, budget=max(args.budget // 2, 1), days=10)

    args.out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(args.out / "runs.csv", index=False)
    s.to_csv(args.out / "summary.csv", index=False)
    sens.to_csv(args.out / "model_sensitivity.csv", index=False)
    hsweep.to_csv(args.out / "horizon_sweep.csv", index=False)
    tsweep.to_csv(args.out / "target_sweep.csv", index=False)
    pd.DataFrame([gap]).to_csv(args.out / "optimality_gap.csv", index=False)
    _figures(runs, sens, args.out)

    cmd = (
        "python -m tracks.budget_scheduler.run "
        + (f"--anki-root {args.anki_root} " if args.anki_root else "")
        + f"--days {args.days} --budget {args.budget} --seeds {args.seeds}"
    )
    prov = provenance.Provenance.capture(cmd)
    prov.write(args.out)
    (args.out / "findings.md").write_text(
        _findings(env_desc, s, head, sanity, sens, hsweep, gap, cmd)
        + prov.to_markdown()
    )

    print(s.to_string(index=False))
    print()
    print(head)
    print(f"sign stable across memory models: {sign_is_stable(sens)}")
    print(f"\nwrote {args.out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
