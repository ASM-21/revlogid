"""Track 2c entry point: the headline re-run on clock-resolved intervals.

    python -m tracks.forgetting_curves.clock_run --anki-export data/anki_export_josh.csv

Needs a source with a wall clock. The published ``anki-revlogs-10k`` dataset has
none, so this runner takes a raw export only, and refuses rather than falling
back to day resolution. ``--synthetic`` is a plumbing check and its fragment is
marked as not a finding.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from revlogid import provenance, synth
from revlogid.adapters import anki_export

from .clock import run

REPRODUCE = (
    "python -m tracks.forgetting_curves.clock_run --anki-export {path} "
    "--boot {boot} --seed {seed}"
)


def _fmt(v) -> str:
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, np.integer):
        v = int(v)
    if isinstance(v, float):
        if math.isinf(v):
            return "inf"
        if math.isnan(v):
            return ""
        return f"{v:.4f}"
    if isinstance(v, int):
        return f"{v:,}"
    return str(v)


def md_table(df: pd.DataFrame) -> str:
    """A GitHub markdown table, without the optional ``tabulate`` dependency."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(_fmt(v) for v in row) + " |")
    return "\n".join(lines)


def fragment(r: dict, header: str, synthetic: bool) -> str:
    day, clk, rc = r["day"], r["clock"], r["reclassification"]
    bc, bd = r["bootstrap_clock"], r["bootstrap_day"]
    lo, hi = r["composition_range_day"]
    mlo, mhi = r["masking_range_day"]
    tlo, thi = r["composition_range_clock_thresholds"]
    banner = "> **SYNTHETIC DATA. Not a finding.**\n\n" if synthetic else ""
    compare = pd.DataFrame(
        [
            {"resolution": "day index (UTC midnight)", **{k: day[k] for k in (
                "retention_rows", "pooled_rise", "within_rise",
                "composition_share", "masking_ratio", "peak_lo", "peak_hi",
                "vacuous_sweeps")}},
            {"resolution": "wall clock", **{k: clk[k] for k in (
                "retention_rows", "pooled_rise", "within_rise",
                "composition_share", "masking_ratio", "peak_lo", "peak_hi",
                "vacuous_sweeps")}},
        ]
    )
    sweep = r["boundary_sweep"][
        ["utc_offset_hours", "retention_rows", "pooled_rise", "within_rise",
         "composition_share", "masking_ratio"]
    ]
    lines = [
        banner + "## Track 2c: the headline on clock-resolved intervals",
        "",
        f"Dataset: `{header}`",
        "",
        "Every adapter derives `elapsed_days` from an integer day index, so an "
        "interval under a day is 0 and one that straddles the day boundary is 1. "
        "That made three of the nine adversarial re-runs in "
        "`tracks/forgetting_curves/challenge.py` vacuous. This re-run measures "
        "intervals on the wall clock instead and leaves the day-resolution "
        "headline in place beside it, because those are the numbers the v1.0.0 "
        "release cites.",
        "",
        f"**Headline.** {r['verdict'][0].upper() + r['verdict'][1:]}",
        "",
        f"**Rows the day index misfiled.** At the "
        f"{rc['threshold_days'] * 24:g}-hour re-drill cut, "
        f"{rc['redrills_counted_as_tests']:,} re-drills (median gap "
        f"{rc['redrills_counted_as_tests_median_hours'] * 60:.0f} minutes, recall "
        f"{rc['redrills_counted_as_tests_recall']:.3f}) straddled UTC midnight and "
        "were counted as one-day retention tests, and "
        f"{rc['tests_discarded_as_redrills']:,} genuine next-day reviews (median "
        f"gap {rc['tests_discarded_as_redrills_median_hours']:.1f} hours, recall "
        f"{rc['tests_discarded_as_redrills_recall']:.3f}) fell inside one UTC day "
        "and were discarded as re-drills. Retention rows go from "
        f"{rc['retention_rows_day']:,} to {rc['retention_rows_clock']:,}.",
        "",
        md_table(compare),
        "",
        "**Read the rise with care.** On the clock a 12-24 hour band exists "
        "where at day resolution it could not, and it recalls below the 1-3 day "
        "band. The rise is measured from the shortest populated band, so part "
        "of the larger clock-resolved rise is that new band, not a change in the "
        "longer ones.",
        "",
        "**How much of the day-resolution result is the day-boundary "
        "convention.** The same day-resolution pipeline with the boundary moved "
        "through a full day:",
        "",
        md_table(sweep),
        "",
        f"The composition share ranges over {lo:.0%}-{hi:.0%} and the masking "
        f"ratio over {mlo:.2f}-{mhi:.2f} with nothing changed but where midnight "
        "is drawn. A clock-resolved figure has no boundary to move.",
        "",
        "**Is the composition share well determined even on the clock?** Not "
        "very. Card-clustered bootstrap "
        f"({bc['n_boot']:,} resamples of {bc['n_cards']:,} cards, seed "
        f"{bc['seed']}) at each re-drill cut:",
        "",
        md_table(r["composition_by_threshold"]),
        "",
        f"At the default cut the share is {bc['composition_share']:.0%} with a "
        f"95% interval of {bc['composition_share_ci'][0]:.0%}-"
        f"{bc['composition_share_ci'][1]:.0%}; across cuts it ranges over "
        f"{tlo:.0%}-{thi:.0%}. At day resolution the interval is "
        f"{bd['composition_share_ci'][0]:.0%}-{bd['composition_share_ci'][1]:.0%}. "
        "The pooled shape is non-monotone in "
        f"{bc['pooled_non_monotone_share']:.1%} of clock resamples and the "
        f"within-card rise is positive in {bc['within_rise_positive_share']:.1%}. "
        "The rise is non-negative by construction (the peak is re-located in "
        "every resample), so the positive share is the test, not the interval's "
        "lower end.",
        "",
        "**Scope.** One learner. The bootstrap resamples cards within that "
        "learner and says nothing about other learners. Observational: no "
        "interval was randomly assigned.",
        "",
        "**What would falsify it.** The clock-resolved shape turning monotone "
        "under any re-drill cut, binning or pooling choice; the within-card rise "
        "being zero in more than 2.5% of card resamples at the default cut; or "
        "a second export on which the composition share falls outside the "
        "range reported here.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--anki-export", type=Path, default=None,
                    help="a raw Anki export; it keeps the wall clock")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("results/clock-resolution"))
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()

    if args.synthetic:
        rs = synth.generate(n_learners=1, n_items=400, days=300, seed=7,
                            wall_clock=True)
        cmd = "python -m tracks.forgetting_curves.clock_run --synthetic"
    elif args.anki_export:
        rs = anki_export.load(args.anki_export, license="MIT (py-fsrs test fixture)")
        cmd = REPRODUCE.format(path=args.anki_export, boot=args.boot, seed=args.seed)
    else:
        ap.error(
            "pass --anki-export (a raw export keeps the wall clock; the published "
            "10k dataset does not), or --synthetic. There is no automatic "
            "fallback to day resolution."
        )

    print(rs.header())
    r = run(rs, n_boot=args.boot, seed=args.seed)
    print(r["verdict"])

    args.out.mkdir(parents=True, exist_ok=True)
    r["boundary_sweep"].to_csv(args.out / "boundary_sweep.csv", index=False)
    r["composition_by_threshold"].to_csv(
        args.out / "composition_by_threshold.csv", index=False)
    r["clock_table"].to_csv(args.out / "challenge_clock.csv", index=False)
    prov = provenance.Provenance.capture(cmd, [rs])
    prov.write(args.out)
    text = fragment(r, rs.header(), synthetic=rs.synthetic)
    (args.out / "findings.md").write_text(text + prov.to_markdown())
    print(f"wrote {args.out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
