"""`revlogid-fit-report`: print which tracks a dataset can support."""

from __future__ import annotations

import argparse

from . import tracks
from .adapters import anki_revlogs, duolingo_hlr

SOURCES = {
    "anki": lambda days: anki_revlogs.capabilities(observation_days=days),
    "duolingo": lambda days: duolingo_hlr.capabilities(),
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", nargs="?", choices=sorted(SOURCES) + ["all"], default="all")
    ap.add_argument("--days", type=int, default=900,
                    help="observation window for the Anki source")
    args = ap.parse_args()
    names = sorted(SOURCES) if args.source == "all" else [args.source]
    for n in names:
        print(tracks.fit_report(SOURCES[n](args.days)))
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
