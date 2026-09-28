"""Track 8 entry point. See `python -m tracks.timing.run --help`.

Runs the session half on whichever sources are available and the clock half only
where a wall clock exists and a UTC offset has been stated.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from revlogid import provenance, synth
from revlogid.adapters import anki_export, anki_revlogs, duolingo_hlr
from revlogid.schema import CapabilityError

from .analysis import is_underpowered, run_clock_half, run_session_half


def _block(result: dict) -> list[str]:
    power = (
        "The test is underpowered rather than null: the likelihood gain is not "
        "negligible but the sample cannot resolve it."
        if is_underpowered(result)
        else (
            "Significant at the 1% level."
            if result["significant_at_01"]
            else "Not significant, and the per-exercise likelihood gain is "
            "negligible, so this is a null rather than an underpowered test."
        )
    )
    lines = [
        f"### {result['half']} features on `{result['source']}`",
        "",
        f"Likelihood ratio {result['lr_statistic']:.3f} on {result['df']} df, "
        f"p = {result['p_value']:.4g}. Per-exercise log-likelihood gain "
        f"{result['nll_per_exercise_gain']:.6f}. {power}",
        "",
        result["effects"].to_markdown(index=False, floatfmt=".4f"),
        "",
    ]
    if "timezone_caveat" in result:
        lines += [f"**Timezone.** {result['timezone_caveat']}.", ""]
    return lines


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--anki-root", type=Path, default=None)
    ap.add_argument("--anki-export", type=Path, default=None,
                    help="a raw Anki export; unlike the 10k dataset it has a clock")
    ap.add_argument("--duolingo", type=Path, default=None)
    ap.add_argument("--users", type=int, default=None)
    ap.add_argument("--nrows", type=int, default=None)
    ap.add_argument("--language", default=None,
                    help="restrict to one course before assuming a UTC offset")
    ap.add_argument("--utc-offset", type=float, default=-4.0,
                    help="required for the clock half; states the assumption")
    ap.add_argument("--out", type=Path, default=Path("results/timing"))
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()

    sources = []
    if args.synthetic:
        sources.append(("anki-like", synth.generate(n_learners=40, n_items=30,
                                                    days=400, seed=4)))
        sources.append(("duolingo-like", synth.generate_sessions(
            n_learners=60, n_items=60, seed=1)))
        if args.utc_offset is None:
            args.utc_offset = 0.0
    else:
        if args.anki_root:
            sources.append(("anki", anki_revlogs.load(args.anki_root,
                                                      users=args.users)))
        if args.anki_export:
            sources.append(
                ("anki-export",
                 anki_export.load(args.anki_export,
                                  license="MIT (py-fsrs test fixture)"))
            )
        if args.duolingo:
            sources.append(("duolingo", duolingo_hlr.load(
                args.duolingo, nrows=args.nrows, learning_language=args.language)))
        if not sources:
            ap.error(
                "pass --anki-root, --anki-export and/or --duolingo (see "
                "docs/DATA.md), or --synthetic. There is no automatic fallback."
            )

    synthetic = any(rs.synthetic for _, rs in sources)
    body, rows = [], []
    for label, rs in sources:
        print(rs.header())
        session = run_session_half(rs)
        body += _block(session)
        rows.append({k: v for k, v in session.items() if k != "effects"})
        try:
            clock = run_clock_half(rs, utc_offset_hours=args.utc_offset)
            body += _block(clock)
            rows.append({k: v for k, v in clock.items() if k != "effects"})
        except (CapabilityError, ValueError) as exc:
            body += [
                f"### clock features on `{rs.capabilities.name}`",
                "",
                f"Not run: {str(exc).splitlines()[0]}",
                "",
            ]

    banner = "> **SYNTHETIC DATA. Not a finding.**\n\n" if synthetic else ""
    single_learner_caveat = (
        "**Single-learner caveat.** Where a source has one learner, every effect "
        "below is within-person and scoped to that person. It is not a "
        "population estimate, and a session-length effect in particular can run "
        "the other way round: a hard day produces a long session as easily as a "
        "long session produces a hard day.\n"
        if any(rs.capabilities.n_learners == 1 for _, rs in sources)
        else ""
    )
    text = "\n".join(
        [
            banner + "## Track 8: timing and spacing effects",
            "",
            "The track is split by what each source can answer. Session position "
            "and length run on both. Time of day and weekday need a wall clock, "
            "which the published `anki-revlogs-10k` dataset does not have: its "
            "builder derives `day_offset` from `review_time` and then drops "
            "`review_time`. A *raw* Anki export keeps it, so the same "
            "application supports the question the published dataset cannot.",
            "",
            single_learner_caveat,
            "A null result is the expected outcome here and is reported as one. "
            "The distinction that matters is between a null and an underpowered "
            "test, which is why the per-exercise likelihood gain is quoted "
            "alongside the p-value rather than the p-value alone.",
            "",
        ]
        + body
        + [
            "**What would falsify this.** A significant timing effect that "
            "disappears once elapsed interval and review history are controlled, "
            "which would mean the timing feature was proxying for scheduling. For "
            "the clock half, a result that changes materially under a different "
            "assumed UTC offset is a result about the assumption.",
            "",
        ]
    )

    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out / "nested_tests.csv", index=False)
    cmd = "python -m tracks.timing.run " + (
        "--synthetic" if args.synthetic else
        " ".join(
            filter(None, [
                f"--anki-root {args.anki_root}" if args.anki_root else "",
                f"--duolingo {args.duolingo}" if args.duolingo else "",
            ])
        )
    ) + (f" --anki-export {args.anki_export}" if args.anki_export else "") \
      + f" --utc-offset {args.utc_offset}"
    prov = provenance.Provenance.capture(cmd, [rs for _, rs in sources])
    prov.write(args.out)
    (args.out / "findings.md").write_text(text + prov.to_markdown())
    print(pd.DataFrame(rows)[["half", "source", "p_value",
                              "nll_per_exercise_gain"]].to_string(index=False))
    print(f"\nwrote {args.out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
