"""Guard the prose the way the tests guard the code.

Three failure modes this catches, none of which a test suite would:

1. **Overclaiming.** A word like "proves" or "novel" in body text is a claim the
   evidence here does not support. The same word inside a blockquote that also
   scopes it is fine, because that is what scoping looks like. So the check is
   positional, not a banned-word list.

2. **A deleted caveat.** Every load-bearing limitation in this repository exists
   because something went wrong without it. Deleting one is silent: nothing
   fails, the numbers do not move, and the document quietly starts claiming more
   than it can. Each is pinned by a required phrase.

3. **A figure that no longer recomputes.** Numbers quoted in prose are checked
   against the results files that produced them, not against a hardcoded copy.
   If the pipeline output moves and the prose does not, the build fails.

Run directly, or via ``scripts/check_claims.py``, which calls it.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

#: Words that assert more than an observational study on one learner can carry.
#: Permitted inside a blockquote that also scopes the claim, and permitted when
#: negated, because "this does not prove" is the opposite of overclaiming.
OVERCLAIM = (
    "proves", "proven", "conclusively", "definitively", "unprecedented",
    "novel finding", "first to show", "for the first time", "breakthrough",
    "establishes that", "demonstrates conclusively", "causes ", "caused by",
)

#: Phrases that scope a claim. A blockquote containing one of these may use an
#: overclaiming word, because that is a scoped claim rather than a bare one.
SCOPING = (
    "scope", "one learner", "not a population", "may not generalise",
    "may not generalize", "observational", "not new", "recognised", "recognized",
    "simulation", "synthetic", "not a finding",
)

#: Caveats that must survive. Each maps a file to a phrase that has to appear in
#: it, with the reason the caveat exists. Deleting one fails the build.
REQUIRED_CAVEATS: dict[str, list[tuple[str, str]]] = {
    "README.md": [
        ("endogenei?ty|endogenous",
         "the whole result is that the interval is not randomly assigned"),
        ("one learner",
         "a single-learner demonstration must never read as a population claim"),
        ("composition",
         "most of the rise is composition, and saying so is the honest headline"),
        ("docs/LITERATURE.md",
         "the rescoping record has to be reachable from the claim it rescoped"),
    ],
    "docs/LITERATURE.md": [
        ("Tabibian",
         "the paper that forced the rescoping must stay cited"),
        ("demonstration",
         "the claim is a demonstration, not a discovery"),
    ],
    "FINDINGS.md": [
        ("Scope conditions",
         "the argument must carry its scope conditions, not just its claims"),
        ("What would falsify",
         "a claim without a falsifier is not a claim"),
        ("One learner",
         "the single-learner scope must lead the conditions"),
        ("docs/LITERATURE.md",
         "the rescoping record must be reachable from the findings"),
    ],
    "docs/PRACTITIONERS.md": [
        ("one learner",
         "advice drawn from a single-learner log must say so where it is given"),
        ("observational",
         "practitioners must not read an observational association as an effect"),
    ],
    "docs/ACADEMIC.md": [
        ("unverified",
         "citations not checked against the source must stay marked as such"),
        ("one learner",
         "venue fit is conditional on the single-learner scope"),
    ],
    "ROADMAP.md": [
        ("The one real blocker",
         "the blocker must be stated in exactly one findable place"),
        ("permission",
         "the srs-benchmark licence constraint must stay documented"),
    ],
    "docs/DATA.md": [
        ("one learner",
         "the bundled export's single-learner limit gates four tracks"),
        ("host_not_allowed|blocked|403|not fetchable",
         "why the manual download exists at all"),
    ],
}

#: Numbers quoted in prose, and where they are recomputed from. Each entry is
#: (file, regex capturing the number, loader returning the true value, tolerance).
#: The loaders read the pipeline's own output rather than a stored constant.


def _shape_row(band_lo: float) -> float:
    """Observed recall for an interval band, recomputed from the bundled export."""
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT))
    from revlogid.adapters import anki_export
    from tracks.forgetting_curves import observed_interval_shape

    rs = anki_export.load(ROOT / "data" / "anki_export_josh.csv")
    shape = observed_interval_shape(rs)
    row = shape[shape["interval_lo"] == band_lo]
    if row.empty:
        raise LookupError(f"no interval band starting at {band_lo}")
    return float(row.iloc[0]["observed_recall"])


def _redrill_share() -> float:
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT))
    from revlogid.adapters import anki_export
    from tracks.forgetting_curves import excluded_counts

    rs = anki_export.load(ROOT / "data" / "anki_export_josh.csv")
    return excluded_counts(rs.frame)["same_session_share_of_intervals"] * 100.0


def _challenge(key: str) -> float:
    """Recompute an adversarial re-run figure from the bundled export."""
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT))
    from revlogid.adapters import anki_export
    from tracks.forgetting_curves import run_challenge

    out = run_challenge(anki_export.load(ROOT / "data" / "anki_export_josh.csv"))
    if key == "composition_pct":
        return out["composition_share_of_rise"] * 100.0
    if key == "masking_ratio":
        return out["correlation"]["masking_ratio"]
    if key == "peak_lo":
        return float(out["peak_range"][0])
    if key == "peak_hi":
        return float(out["peak_range"][1])
    raise KeyError(key)


_CLOCK_CACHE: dict = {}


def _clock(key: str) -> float:
    """Recompute a track 2c figure (clock-resolved re-run) from the export."""
    if "r" not in _CLOCK_CACHE:
        sys.path.insert(0, str(ROOT / "src"))
        sys.path.insert(0, str(ROOT))
        from revlogid.adapters import anki_export
        from tracks.forgetting_curves import clock

        _CLOCK_CACHE["r"] = clock.run(
            anki_export.load(ROOT / "data" / "anki_export_josh.csv"),
            n_boot=1000, seed=0,
        )
    r = _CLOCK_CACHE["r"]
    if key == "composition_pct":
        return r["clock"]["composition_share"] * 100.0
    if key == "share_ci_lo":
        return r["bootstrap_clock"]["composition_share_ci"][0] * 100.0
    if key == "share_ci_hi":
        return r["bootstrap_clock"]["composition_share_ci"][1] * 100.0
    if key == "boundary_lo":
        return r["composition_range_day"][0] * 100.0
    if key == "boundary_hi":
        return r["composition_range_day"][1] * 100.0
    if key == "false_tests_utc":
        rc = r["reclassification_utc_midnight"]
        return float(rc["redrills_counted_as_tests"])
    if key == "lost_tests_utc":
        rc = r["reclassification_utc_midnight"]
        return float(rc["tests_discarded_as_redrills"])
    if key == "reclassified_now":
        rc = r["reclassification"]
        return float(rc["redrills_counted_as_tests"]
                     + rc["tests_discarded_as_redrills"])
    if key == "day_composition_pct":
        return r["day"]["composition_share"] * 100.0
    if key == "utc_midnight_composition_pct":
        sweep = r["boundary_sweep"].set_index("utc_offset_hours")
        return float(sweep.loc[0, "composition_share"]) * 100.0
    if key == "vacuous_clock":
        return float(r["clock"]["vacuous_sweeps"])
    raise KeyError(key)


def _review_count() -> float:
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT))
    from revlogid.adapters import anki_export

    return float(len(anki_export.load(ROOT / "data" / "anki_export_josh.csv")))


FIGURES = [
    ("README.md", r"\| 1-3 days \| [\d,]+ \| ([\d.]+) \|",
     lambda: _shape_row(1.0), 0.001, "recall in the 1-3 day band"),
    ("README.md", r"\| 3-7 days \| [\d,]+ \| ([\d.]+) \|",
     lambda: _shape_row(3.0), 0.001, "recall in the 3-7 day band"),
    ("README.md", r"\| 7-14 days \| [\d,]+ \| \*\*([\d.]+)\*\* \|",
     lambda: _shape_row(7.0), 0.001, "peak recall, the whole result"),
    ("README.md", r"\| 14-30 days \| [\d,]+ \| ([\d.]+) \|",
     lambda: _shape_row(14.0), 0.001, "recall in the 14-30 day band"),
    ("README.md", r"\| 30\+ days \| [\d,]+ \| ([\d.]+) \|",
     lambda: _shape_row(30.0), 0.001, "recall past 30 days"),
    ("README.md", r"the latter were (\d+)% of all intervals",
     _redrill_share, 1.0, "same-session re-drill share"),
    ("README.md", r"On a real ([\d,]+)-review Anki log",
     _review_count, 0.5, "size of the bundled export"),
    ("README.md", r"shrinks the rise by (\d+)%",
     lambda: _challenge("composition_pct"), 1.0,
     "share of the rise that is between-card composition"),
    ("README.md", r"\*\*([\d.]+)x more negative\*\*",
     lambda: _challenge("masking_ratio"), 0.02,
     "how much pooling understates forgetting"),
    ("README.md", r"peak lands somewhere between (\d+) and \d+ days",
     lambda: _challenge("peak_lo"), 0.01, "lower end of the peak range"),
    ("README.md", r"peak lands somewhere between \d+ and (\d+) days",
     lambda: _challenge("peak_hi"), 0.01, "upper end of the peak range"),
    ("README.md", r"the same demeaning shrinks it by (\d+)%",
     lambda: _clock("composition_pct"), 1.0,
     "clock-resolved share of the rise that is composition"),
    ("README.md", r"card-clustered bootstrap interval of (\d+)-\d+%",
     lambda: _clock("share_ci_lo"), 1.0, "lower end of the composition interval"),
    ("README.md", r"card-clustered bootstrap interval of \d+-(\d+)%",
     lambda: _clock("share_ci_hi"), 1.0, "upper end of the composition interval"),
    ("README.md", r"anywhere from (\d+)% to \d+% depending only on where",
     lambda: _clock("boundary_lo"), 1.0, "day-boundary range, low end"),
    ("README.md", r"anywhere from \d+% to (\d+)% depending only on where",
     lambda: _clock("boundary_hi"), 1.0, "day-boundary range, high end"),
    ("README.md", r"(\d+)\s+re-drills \(median gap ten minutes\) that straddled UTC midnight",
     lambda: _clock("false_tests_utc"), 0.5,
     "re-drills a UTC-midnight index misfiled as retention tests"),
    ("README.md", r"(\d+) genuine next-day reviews",
     lambda: _clock("lost_tests_utc"), 0.5,
     "retention tests a UTC-midnight index misfiled as re-drills"),
    ("README.md", r"against that\s+index the clock reclassifies (\d+) rows",
     lambda: _clock("reclassified_now"), 0.5,
     "rows the rollover-hour index and the clock still file differently"),
    ("README.md", r"\((\d+)% under the UTC midnight this repo used before",
     lambda: _clock("utc_midnight_composition_pct"), 1.0,
     "composition share under the old UTC-midnight boundary"),
    ("README.md", r"(\d+)% under the\s+learner's own rollover hour\)",
     lambda: _clock("day_composition_pct"), 1.0,
     "composition share under the inferred rollover hour"),
    ("README.md", r"leaves (\d+) of the nine sweeps vacuous",
     lambda: _clock("vacuous_clock"), 0.5, "vacuous sweeps on the clock"),
]


def check_overclaims(failures: list[str]) -> None:
    for path in ("README.md", "FINDINGS.md", "ROADMAP.md", "docs/LITERATURE.md",
                 "docs/PRACTITIONERS.md", "docs/ACADEMIC.md"):
        f = ROOT / path
        if not f.exists():
            continue
        for i, line in enumerate(f.read_text().splitlines(), start=1):
            stripped = line.strip()
            lowered = stripped.lower()
            for word in OVERCLAIM:
                # word boundaries, or "proven" matches inside "provenance" and
                # the guard cries wolf on its own provenance blocks
                if not re.search(rf"\b{re.escape(word.strip())}\b", lowered):
                    continue
                if stripped.startswith(">") and any(s in lowered for s in SCOPING):
                    continue  # a scoped claim, which is the permitted form
                if any(
                    n in lowered
                    for n in ("not ", "never ", "cannot ", "no claim", "rather than")
                ):
                    continue  # a denial of the claim is not the claim
                failures.append(
                    f"{path}:{i} uses {word!r} outside a scoped blockquote: "
                    f"{stripped[:70]!r}"
                )


def check_required_caveats(failures: list[str]) -> None:
    for path, requirements in REQUIRED_CAVEATS.items():
        f = ROOT / path
        if not f.exists():
            failures.append(f"{path} is missing entirely")
            continue
        text = f.read_text()
        for pattern, why in requirements:
            found = (
                re.search(pattern, text, re.I)
                if "|" in pattern
                else pattern.lower() in text.lower()
            )
            if not found:
                failures.append(
                    f"{path} no longer contains the required caveat {pattern!r} "
                    f"({why})"
                )


def check_figures(failures: list[str]) -> None:
    for path, pattern, loader, tol, what in FIGURES:
        f = ROOT / path
        if not f.exists():
            continue
        m = re.search(pattern, f.read_text())
        if not m:
            failures.append(
                f"{path} no longer quotes {what}; the figure guard cannot find it"
            )
            continue
        quoted = float(m.group(1).replace(",", ""))
        try:
            actual = loader()
        except Exception as exc:  # a figure that cannot be recomputed is a failure
            failures.append(f"{path}: cannot recompute {what}: {exc}")
            continue
        if abs(quoted - actual) > tol:
            failures.append(
                f"{path} quotes {quoted} for {what}; recomputing from the data "
                f"gives {actual:.4f}"
            )


def main() -> int:
    failures: list[str] = []
    check_overclaims(failures)
    check_required_caveats(failures)
    check_figures(failures)
    if failures:
        print("prose guard FAILED")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("prose guard OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
