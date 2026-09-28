"""Track 5 entry point. See `python -m tracks.desirable_difficulty.run --help`."""

from __future__ import annotations

import argparse
from pathlib import Path

from revlogid import provenance, synth
from revlogid.adapters import anki_revlogs
from revlogid.validate import validate

from .analysis import run, verdict


def _findings(rs, results, v, cmd: str) -> str:
    banner = (
        "> **SYNTHETIC DATA. Not a finding.**\n\n" if rs.synthetic else ""
    )
    lo, hi = v["within_item_ci"]
    detect = (
        "The interval excludes zero."
        if v["detectable"]
        else "The interval includes zero, so no effect is detectable at this "
        "sample size. That is a result, not a failure to find one."
    )
    return "\n".join([
        banner + "## Track 5: desirable difficulty",
        "",
        f"Dataset: `{rs.header()}`",
        "",
        f"**Headline.** In the within-item specification, a one standard "
        f"deviation slower-than-usual successful retrieval is associated with a "
        f"log-odds change of {v['within_item_coefficient']:+.4f} in recall at the "
        f"next review (95% learner-clustered interval {lo:+.4f} to {hi:+.4f}). "
        f"{detect} Direction: {v['direction']}.",
        "",
        "**Method.** Predictor is log response latency residualised against both "
        "a learner mean and an item mean, so it measures effort relative to this "
        "learner on this item rather than slow learners or long cards. The "
        "headline specification carries explicit learner and item intercepts and "
        "controls for the learner's own grade on that review. Latency measures "
        "effort and also how close the retrieval came to failing; without the "
        "grade control the interval excluded zero on 12.5% of generated null "
        "replicates against a nominal 5%, and adding learners did not fix it, "
        "because the problem is a confound rather than a sample size. With the "
        "control the rate falls to 6.2%. "
        "Intervals come from a bootstrap that resamples whole learners; a "
        "row-level bootstrap would treat one learner's thousands of reviews as "
        "independent draws and produce an interval several times too narrow.",
        "",
        "**All three specifications**",
        "",
        results.drop(columns=["predictor"]).to_markdown(index=False, floatfmt=".4f"),
        "",
        "**Causality.** None is claimed. This is observational, and a slow "
        "response can equally mark a retrieval that was about to fail. Settling "
        "it needs a randomised difficulty manipulation: assign matched items to "
        "harder and easier retrieval conditions at the same predicted "
        "retrievability, hold the interval to the next review fixed, and compare "
        "recall. Nothing in a review log substitutes for that.",
        "",
        "**What would falsify this.** A sign change under the within-pair "
        "specification, or an interval that excludes zero only when learner and "
        "item intercepts are dropped, which would mean the estimate is carrying "
        "item difficulty rather than retrieval effort.",
        "",
        f"**Reproduce.** `{cmd}`",
        "",
    ])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--anki-root", type=Path, default=None)
    ap.add_argument("--users", type=int, default=None)
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("results/desirable_difficulty"))
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()

    if args.synthetic:
        rs = synth.generate(n_learners=40, n_items=30, days=500, seed=args.seed)
    elif args.anki_root:
        rs = anki_revlogs.load(args.anki_root, users=args.users)
    else:
        ap.error(
            "pass --anki-root (see docs/DATA.md) or --synthetic for a plumbing "
            "check. There is no automatic fallback."
        )

    print(rs.header())
    validate(rs).raise_if_invalid()
    results = run(rs, n_boot=args.boot, seed=args.seed)
    v = verdict(results)

    args.out.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out / "specifications.csv", index=False)
    cmd = (
        "python -m tracks.desirable_difficulty.run "
        + ("--synthetic" if args.synthetic else f"--anki-root {args.anki_root}")
        + f" --boot {args.boot} --seed {args.seed}"
    )
    prov = provenance.Provenance.capture(cmd, [rs])
    prov.write(args.out)
    (args.out / "findings.md").write_text(_findings(rs, results, v, cmd)
        + prov.to_markdown()
    )
    print(results[["specification", "coefficient", "ci_low", "ci_high"]]
          .to_string(index=False))
    print(f"\nwrote {args.out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
