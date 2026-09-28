"""Track 6 entry point. See `python -m tracks.interference.run_cli --help`.

Named ``run_cli`` rather than ``run`` because ``analysis.run`` is the library
entry point and shadowing it in the package namespace makes the import order
matter, which is a bad trade for a shorter module name.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from revlogid import provenance, synth
from revlogid.adapters import duolingo_hlr
from revlogid.validate import validate

from .analysis import run, verdict
from .similarity import CHANNELS


def _findings(rs, out, v, cmd: str) -> str:
    banner = "> **SYNTHETIC DATA. Not a finding.**\n\n" if rs.synthetic else ""
    power = out["transfer_power"]
    lines = [
        banner + "## Track 6: interference and transfer",
        "",
        f"Dataset: `{rs.header()}`",
        "",
        f"**Headline.** {v['summary']}.",
        "",
        "**Why a permutation null.** Which items appear together in a session is "
        "chosen by the scheduler, not by chance: items due at the same time "
        "share a history, and a shared history predicts recall on its own. The "
        "null reshuffles which items occupy which session slots within a "
        "learner, holding session sizes, each item's own review history and "
        "every control fixed. A coefficient inside that distribution is "
        "scheduling, not interference.",
        "",
        out["interference"].to_markdown(index=False, floatfmt=".4f"),
        "",
        f"Sessions: {out['n_sessions']:,}. Neighbour window: +/-{out['window']} "
        f"positions. Lexemes parsed successfully: "
        f"{out['parsed_lexeme_fraction']:.1%}.",
        "",
        "**Transfer half.** "
        + (
            f"Dropped. Only {power['learners_multi_course']} of "
            f"{power['learners_total']} learners study more than one course, "
            f"against a minimum of {power['minimum_required']}. The count was "
            "computed before any model was fitted, so this is a decision not to "
            "report noise rather than a null result."
            if not power["powered"]
            else f"{power['learners_multi_course']} of {power['learners_total']} "
            "learners study more than one course, which clears the minimum."
        ),
        "",
        "**What would falsify this.** A signal that survives the permutation "
        "null on one channel but not on a wider or narrower neighbour window, "
        "which would mean the window was chosen to fit. Also a channel that only "
        "works when learner and item intercepts are dropped, which would mean "
        "the coefficient is carrying item difficulty.",
        "",
        "**Caveats.** The window is two weeks and left-truncated, so nothing "
        "here speaks to long-term retention; retention claims are scoped to "
        "within-window intervals. Similarity is orthographic and morphological, "
        "not semantic: the release has surface forms and tags, not meanings.",
        "",
        f"**Reproduce.** `{cmd}`",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--duolingo", type=Path, default=None)
    ap.add_argument("--nrows", type=int, default=None)
    ap.add_argument("--language", default=None)
    ap.add_argument("--channels", nargs="*", default=list(CHANNELS))
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--perm", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("results/interference"))
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()

    if args.synthetic:
        rs = synth.generate_sessions(n_learners=45, n_items=40, seed=args.seed,
                                     interference=0.8, n_courses=3)
    elif args.duolingo:
        rs = duolingo_hlr.load(args.duolingo, nrows=args.nrows,
                               learning_language=args.language)
    else:
        ap.error(
            "pass --duolingo (see docs/DATA.md) or --synthetic for a plumbing "
            "check. There is no automatic fallback."
        )

    print(rs.header())
    validate(rs).raise_if_invalid()
    out = run(rs, channels=tuple(args.channels), window=args.window,
              n_perm=args.perm, seed=args.seed)
    v = verdict(out)

    args.out.mkdir(parents=True, exist_ok=True)
    out["interference"].to_csv(args.out / "interference.csv", index=False)
    pd.DataFrame([out["transfer_power"]]).to_csv(
        args.out / "transfer_power.csv", index=False
    )
    cmd = (
        "python -m tracks.interference.run_cli "
        + ("--synthetic" if args.synthetic else f"--duolingo {args.duolingo}")
        + f" --window {args.window} --perm {args.perm} --seed {args.seed}"
    )
    prov = provenance.Provenance.capture(cmd, [rs])
    prov.write(args.out)
    (args.out / "findings.md").write_text(_findings(rs, out, v, cmd)
        + prov.to_markdown()
    )
    print(out["interference"].to_string(index=False))
    print(f"\n{v['summary']}")
    print(f"wrote {args.out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
