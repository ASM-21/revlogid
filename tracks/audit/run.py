"""Track 9 entry point.

    python -m tracks.audit.run --anki-root data/anki-revlogs-10k \\
        --duolingo data/learning_traces.13m.csv.gz --out results/audit

Runs every cross-track re-derivation and writes a holds / qualified / fails
table. A "fails" row is a successful audit, not a broken one.

``--synthetic`` exercises the audit machinery end to end without real data. The
verdicts it produces are about generated data and are stamped as such.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from revlogid import provenance, synth

from .cross_track import run_full_audit


def _findings(table: pd.DataFrame, line: str, synthetic: bool, cmd: str) -> str:
    fails = table[table["verdict"] == "fails"]
    qualified = table[table["verdict"] == "qualified"]
    banner = (
        "> **SYNTHETIC DATA. Not a finding.** These verdicts describe generated "
        "data and say nothing about human memory.\n\n"
        if synthetic
        else ""
    )
    out = [
        banner + "## Track 9: falsification and cross-track audit",
        "",
        f"**{line}.** A failed re-derivation is the point of this track, not a "
        "defect in it. Every claim below was attacked by a route sharing as "
        "little machinery as possible with the one that produced it: a different "
        "seed, a different subsample, a different pooling regime, or a different "
        "modelling assumption.",
        "",
        table.to_markdown(index=False, floatfmt=".4f"),
        "",
    ]
    if len(fails):
        out += [
            "### Withdrawn",
            "",
            "These do not survive re-derivation. The point estimates should be "
            "removed everywhere they appear, not annotated with a caveat.",
            "",
        ]
        out += [f"- **{r['claim']}**: {r['detail']}" for _, r in fails.iterrows()]
        out += [""]
    if len(qualified):
        out += [
            "### Qualified",
            "",
        ]
        out += [f"- **{r['claim']}**: {r['detail']}" for _, r in qualified.iterrows()]
        out += [""]
    out += [
        "### Error families checked",
        "",
        "- aggregation conflation: a statistic computed on group means quoted as "
        "if computed on individual observations",
        "- pseudo-replication: comparison arms backed by too few independent units",
        "- unstable sign: a direction that changes with seed, replicate count, or "
        "sample size, replaced by a negligible band and a three-way verdict",
        "- assumption dependence: a conclusion that is really a statement about a "
        "modelling choice",
        "",
        f"**Reproduce.** `{cmd}`",
        "",
    ]
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--anki-root", type=Path, default=None)
    ap.add_argument("--duolingo", type=Path, default=None)
    ap.add_argument("--users", type=int, default=200)
    ap.add_argument("--nrows", type=int, default=500_000)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("results/audit"))
    args = ap.parse_args()

    if args.synthetic:
        curve = synth.generate(n_learners=25, n_items=20, days=700, seed=4)
        session = synth.generate_sessions(n_learners=40, n_items=50, seed=1)
    elif args.anki_root and args.duolingo:
        from revlogid.adapters import anki_revlogs, duolingo_hlr

        curve = anki_revlogs.load(args.anki_root, users=args.users)
        session = duolingo_hlr.load(args.duolingo, nrows=args.nrows)
    else:
        ap.error(
            "the audit needs both sources: pass --anki-root and --duolingo (see "
            "docs/DATA.md), or --synthetic to exercise the machinery. There is "
            "no automatic fallback."
        )

    table, line = run_full_audit(curve, session, quick=args.quick)
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "audit.csv", index=False)
    cmd = (
        "python -m tracks.audit.run "
        + ("--synthetic" if args.synthetic else
           f"--anki-root {args.anki_root} --duolingo {args.duolingo}")
        + (" --quick" if args.quick else "")
    )
    prov = provenance.Provenance.capture(cmd, [curve, session])
    prov.write(args.out)
    (args.out / "findings.md").write_text(
        _findings(table, line, args.synthetic, cmd) + prov.to_markdown()
    )

    pd.set_option("display.max_colwidth", 60)
    print(table.to_string(index=False))
    print(f"\n{line}")
    print(f"wrote {args.out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
