"""Check that the manual dataset downloads are present and shaped as expected.

Neither anchor dataset is fetchable from a sandboxed session, so there is no
fetch script to run: `huggingface.co` and `dataverse.harvard.edu` are both
blocked through the egress proxy and neither file is mirrored on GitHub. What
this script does instead is verify a manual download before hours of track time
get spent on a directory that is missing a table or has the wrong columns.

    python scripts/verify_data.py --anki-root data/anki-revlogs-10k \\
        --duolingo data/learning_traces.13m.csv.gz

Exit code 0 if everything checked is usable, 1 otherwise.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ANKI_REVLOG_COLUMNS = {
    "card_id", "day_offset", "rating", "state", "duration",
    "elapsed_days", "elapsed_seconds",
}
ANKI_CARD_COLUMNS = {"card_id", "note_id", "deck_id"}
DUOLINGO_COLUMNS = {
    "p_recall", "timestamp", "delta", "user_id", "learning_language",
    "ui_language", "lexeme_id", "lexeme_string", "history_seen",
    "history_correct", "session_seen", "session_correct",
}


def _fail(msg: str, problems: list[str]) -> None:
    problems.append(msg)
    print(f"  FAIL  {msg}")


def _ok(msg: str) -> None:
    print(f"  ok    {msg}")


def check_anki(root: Path, problems: list[str]) -> None:
    print(f"\nAnki revlogs at {root}")
    if not root.exists():
        _fail(
            f"{root} does not exist. Download open-spaced-repetition/"
            "anki-revlogs-10k from Hugging Face; see docs/DATA.md",
            problems,
        )
        return

    import pandas as pd

    for table, expected in (
        ("revlogs", ANKI_REVLOG_COLUMNS),
        ("cards", ANKI_CARD_COLUMNS),
    ):
        d = root / table
        if not d.exists():
            _fail(f"missing {table}/ directory", problems)
            continue
        parts = sorted(d.glob("user_id=*"))
        if not parts:
            _fail(f"{table}/ has no user_id=* partitions", problems)
            continue
        files = list(parts[0].glob("*.parquet"))
        if not files:
            _fail(f"{parts[0]} contains no parquet file", problems)
            continue
        cols = set(pd.read_parquet(files[0]).columns)
        missing = expected - cols
        if missing:
            _fail(f"{table}/ is missing columns {sorted(missing)}", problems)
        else:
            _ok(f"{table}/: {len(parts)} user partitions, columns match")

    revlogs = root / "revlogs"
    if revlogs.exists():
        n = len(list(revlogs.glob("user_id=*")))
        if n < 50:
            _fail(
                f"only {n} user partitions; this looks like a sample rather than "
                "the full dataset, and several tracks need a wide learner pool",
                problems,
            )
    print(
        "  note  this source has no wall clock and no item text; tracks 4, 6 and "
        "the clock half of 8 cannot run on it"
    )


def check_duolingo(path: Path, problems: list[str]) -> None:
    print(f"\nDuolingo learning traces at {path}")
    if not path.exists():
        _fail(
            f"{path} does not exist. Download from Harvard Dataverse "
            "doi:10.7910/DVN/N8XJME; see docs/DATA.md",
            problems,
        )
        return

    import pandas as pd

    head = pd.read_csv(path, nrows=500)
    missing = DUOLINGO_COLUMNS - set(head.columns)
    if missing:
        _fail(f"missing columns {sorted(missing)}", problems)
        return
    _ok(f"columns match ({len(head.columns)} columns)")

    if (head["session_seen"] <= 0).any():
        _fail("session_seen has non-positive values", problems)
    if head["session_seen"].max() == 1:
        _fail(
            "session_seen is 1 everywhere in the first rows; the binomial "
            "denominator every model relies on would be degenerate",
            problems,
        )
    else:
        _ok(f"session_seen ranges up to {int(head['session_seen'].max())}")

    if (head["history_seen"] > 0).mean() > 0.5:
        _ok(
            "history_seen is mostly non-zero, consistent with the documented "
            "left-truncated window"
        )
    else:
        print(
            "  note  history_seen is mostly zero here, which is unexpected for "
            "this release; check you have the full file rather than a slice"
        )
    print(
        "  note  two-week window: nothing about dropout or long-run retention "
        "is identifiable from this source"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--anki-root", type=Path, default=None)
    ap.add_argument("--duolingo", type=Path, default=None)
    args = ap.parse_args()

    if not args.anki_root and not args.duolingo:
        ap.error("pass --anki-root and/or --duolingo")

    problems: list[str] = []
    if args.anki_root:
        check_anki(args.anki_root, problems)
    if args.duolingo:
        check_duolingo(args.duolingo, problems)

    print()
    if problems:
        print(f"{len(problems)} problem(s) found; see docs/DATA.md")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
