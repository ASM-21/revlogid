"""Track 7 entry point. See `python -m tracks.attrition.run --help`."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from revlogid import provenance, synth
from revlogid.adapters import anki_revlogs
from revlogid.validate import validate

from .analysis import run


def _findings(rs, out, cmd: str) -> str:
    banner = "> **SYNTHETIC DATA. Not a finding.**\n\n" if rs.synthetic else ""
    stability = out["stability"]
    lines = [
        banner + "## Track 7: attrition",
        "",
        f"Dataset: `{rs.header()}`",
        "",
        "**Dropout is inferred, not observed.** A learner who stops appearing may "
        "have switched devices, exported their collection, changed accounts, or "
        "been cut by the dataset's own sampling. Nothing below should be read as "
        "an observed exit.",
        "",
        f"**Stability across dropout definitions.** {stability['verdict']}.",
        "",
        out["table"].to_markdown(index=False, floatfmt=".4f"),
        "",
        "**Method.** A learner is treated as having dropped out when a gap of at "
        "least the threshold opens and nothing follows before the window ends; "
        "otherwise they are right-censored at their last review. The final gap is "
        "never counted as an event, because the window ending is not the learner "
        "leaving. Cox proportional hazards with Breslow ties, covariates "
        "standardised so hazard ratios are per standard deviation.",
        "",
    ]
    for th, res in out["by_threshold"].items():
        ph = res["ph"]
        violated = ph[ph["ph_violated"]]["covariate"].tolist()
        lines += [
            f"**Proportional hazards at the {th}-day threshold.** "
            + (
                f"Scaled residuals correlate with time for {', '.join(violated)}, "
                "so a single hazard ratio for the whole follow-up is misleading "
                "for those covariates."
                if violated
                else "No covariate shows a strong residual-time correlation."
            ),
            "",
        ]
    lines += [
        "**What would falsify this.** A hazard ratio that changes direction with "
        "the dropout threshold, which the table above tests directly. Also a "
        "proportional-hazards violation, which invalidates quoting one ratio "
        "across the whole follow-up regardless of its size.",
        "",
        f"**Reproduce.** `{cmd}`",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--anki-root", type=Path, default=None)
    ap.add_argument("--users", type=int, default=None)
    ap.add_argument("--thresholds", type=int, nargs="*", default=[30, 60, 90])
    ap.add_argument("--out", type=Path, default=Path("results/attrition"))
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()

    if args.synthetic:
        rs = synth.generate(n_learners=60, n_items=40, days=800, seed=4)
        args.thresholds = [10, 20, 30]
    elif args.anki_root:
        rs = anki_revlogs.load(args.anki_root, users=args.users)
    else:
        ap.error(
            "pass --anki-root (see docs/DATA.md) or --synthetic for a plumbing "
            "check. There is no automatic fallback."
        )

    print(rs.header())
    validate(rs).raise_if_invalid()
    out = run(rs, thresholds=tuple(args.thresholds))

    args.out.mkdir(parents=True, exist_ok=True)
    out["table"].to_csv(args.out / "hazard_ratios.csv", index=False)
    for th, res in out["by_threshold"].items():
        res["km"].to_csv(args.out / f"km_{th}d.csv", index=False)
        res["ph"].to_csv(args.out / f"ph_check_{th}d.csv", index=False)
        res["split"].to_csv(args.out / f"early_vs_late_{th}d.csv", index=False)
    pd.DataFrame([out["stability"]]).to_csv(args.out / "stability.csv", index=False)
    cmd = (
        "python -m tracks.attrition.run "
        + ("--synthetic" if args.synthetic else f"--anki-root {args.anki_root}")
        + " --thresholds " + " ".join(str(t) for t in args.thresholds)
    )
    prov = provenance.Provenance.capture(cmd, [rs])
    prov.write(args.out)
    (args.out / "findings.md").write_text(_findings(rs, out, cmd)
        + prov.to_markdown()
    )
    print(out["table"].to_string(index=False))
    print(f"\n{out['stability']['verdict']}")
    print(f"wrote {args.out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
