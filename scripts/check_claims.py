"""Verify numbers quoted in the markdown against the code that produces them.

Documentation drift is how a corrected number survives in one paragraph after
being fixed everywhere else. This runs in CI, so a README claim that no longer
holds fails the build rather than sitting there.

Add a check here whenever a number is written into a markdown file by hand.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def collected(target: str = "") -> int:
    args = [sys.executable, "-m", "pytest", "--collect-only", "-q"]
    if target:
        args.insert(-1, target)
    out = subprocess.run(args, cwd=ROOT, capture_output=True, text=True).stdout
    m = re.search(r"(\d+) tests? collected", out)
    if not m:
        raise RuntimeError(f"could not parse pytest collection output:\n{out[-800:]}")
    return int(m.group(1))


def check_test_counts(readme: str, failures: list[str]) -> None:
    m = re.search(r"- (\d+) tests on Python", readme)
    if not m:
        failures.append("README no longer states a total test count")
    elif int(m.group(1)) != collected():
        failures.append(
            f"README says {m.group(1)} tests; pytest collects {collected()}"
        )

    for label, path in (
        ("1 ingest + capability model", "tests/test_shared_layer.py"),
        ("2 forgetting curves", "tests/test_forgetting_curves.py"),
        ("2c clock resolution", "tests/test_clock_resolution.py"),
        ("3 budget scheduler", "tests/test_budget_scheduler.py"),
        ("4 item difficulty", "tests/test_item_difficulty.py"),
        ("6 interference", "tests/test_interference.py"),
        ("9 falsification", "tests/test_audit.py"),
    ):
        m = re.search(rf"{re.escape(label)} \|[^|]*\|[^|]*\| built, (\d+) tests",
                      readme)
        if not m:
            failures.append(f"README no longer states a test count for '{label}'")
            continue
        actual = collected(path)
        if int(m.group(1)) != actual:
            failures.append(
                f"README says {m.group(1)} tests for '{label}'; {path} collects {actual}"
            )

    m = re.search(
        r"have (\d+) more, provenance (\d+), power (\d+), and the real-data "
        r"fixture (\d+)",
        readme,
    )
    if not m:
        failures.append("README no longer states the helper test counts")
    else:
        for claimed, path in (
            (m.group(1), "tests/test_grouping.py"),
            (m.group(2), "tests/test_provenance.py"),
            (m.group(3), "tests/test_power.py"),
            (m.group(4), "tests/test_real_data.py"),
        ):
            if int(claimed) != collected(path):
                failures.append(
                    f"README says {claimed} tests for {path}; pytest collects "
                    f"{collected(path)}"
                )

    m = re.search(r"Tracks 5, 7 and 8 share a test file \((\d+) tests\)", readme)
    if not m:
        failures.append("README no longer states the shared track 5/7/8 test count")
    elif int(m.group(1)) != collected("tests/test_tracks_5_7_8.py"):
        failures.append(
            f"README says {m.group(1)} tests for tracks 5/7/8; "
            f"pytest collects {collected('tests/test_tracks_5_7_8.py')}"
        )


def check_track_assignment(readme: str, failures: list[str]) -> None:
    """The capability gate in the README example must match what the code raises."""
    sys.path.insert(0, str(ROOT / "src"))
    from revlogid import tracks
    from revlogid.adapters import anki_export

    fixture = ROOT / "data" / "anki_export_josh.csv"
    if not fixture.exists():
        return
    rs = anki_export.load(fixture)
    try:
        tracks.require_for("desirable-difficulty", rs.capabilities)
    except Exception as exc:
        quoted = re.search(r"has (\d+) learner\(s\), and this claim needs at "
                           r"least (\d+)", readme)
        if not quoted:
            failures.append("README no longer shows the capability-gate example")
        elif quoted.group(0) not in str(exc):
            failures.append(
                "the README's CapabilityError example no longer matches what the "
                f"code raises: {str(exc).splitlines()[1].strip()}"
            )
        return
    failures.append("README shows a CapabilityError the code no longer raises")


def _unused_check_track_assignment(readme: str, failures: list[str]) -> None:
    sys.path.insert(0, str(ROOT / "src"))
    from revlogid import tracks
    from revlogid.adapters import anki_revlogs, duolingo_hlr

    for name, caps in (
        ("Anki revlogs 10k", anki_revlogs.capabilities(observation_days=900)),
        ("Duolingo traces", duolingo_hlr.capabilities()),
    ):
        supported = sorted(
            t.number for t in tracks.TRACKS if t.number > 1 and t.supported_by(caps)
        )
        quoted = re.search(
            rf"\| supports tracks \| ([0-9, ]+) \| ([0-9, ]+) \|", readme
        )
        if not quoted:
            failures.append("README no longer has a 'supports tracks' row")
            return
        col = quoted.group(1) if name.startswith("Anki") else quoted.group(2)
        claimed = sorted(int(x) for x in re.findall(r"\d+", col))
        if claimed != supported:
            failures.append(
                f"README says {name} supports {claimed}; code says {supported}"
            )


def check_every_built_track_has_a_runner(failures: list[str]) -> None:
    """A track the README calls built must be runnable from the command line."""
    modules = {
        "2": "tracks/forgetting_curves/run.py",
        "2c": "tracks/forgetting_curves/clock_run.py",
        "3": "tracks/budget_scheduler/run.py",
        "4": "tracks/item_difficulty/run.py",
        "5": "tracks/desirable_difficulty/run.py",
        "6": "tracks/interference/run_cli.py",
        "7": "tracks/attrition/run.py",
        "8": "tracks/timing/run.py",
        "9": "tracks/audit/run.py",
    }
    for number, path in modules.items():
        if not (ROOT / path).exists():
            failures.append(f"README calls track {number} built but {path} is missing")


def check_version_consistency(failures: list[str]) -> None:
    """One version, spelled the same in three places."""
    try:
        import tomllib  # Python 3.11+
    except ModuleNotFoundError:  # Python 3.10, which CI still tests
        import tomli as tomllib

    toml = tomllib.loads((ROOT / "pyproject.toml").read_bytes().decode())
    v_toml = toml["project"]["version"]
    cff = re.search(r"^version: (\S+)", (ROOT / "CITATION.cff").read_text(), re.M)
    pkg = re.search(
        r'__version__ = "([^"]+)"',
        (ROOT / "src" / "revlogid" / "__init__.py").read_text(),
    )
    if not cff or not pkg:
        failures.append("could not find a version in CITATION.cff or the package")
        return
    if not (v_toml == cff.group(1) == pkg.group(1)):
        failures.append(
            f"version drift: pyproject {v_toml}, CITATION {cff.group(1)}, "
            f"package {pkg.group(1)}"
        )


def check_no_placeholders(failures: list[str]) -> None:
    """Placeholders shipped in metadata are worse than omissions."""
    bad = ("YOUR-USERNAME", "YOUR-FIRST", "YOUR-LAST", "YOUR-ORCID",
           "REPLACE-WITH", "lorem ipsum")
    for path in ("README.md", "CITATION.cff", "pyproject.toml", "NOTICE",
                 "ROADMAP.md"):
        text = (ROOT / path).read_text()
        for token in bad:
            if token in text:
                failures.append(f"{path} still contains the placeholder {token!r}")


def check_no_synthetic_findings(failures: list[str]) -> None:
    """A findings file must never carry a number derived from generated data."""
    findings = ROOT / "FINDINGS.md"
    if findings.exists() and "Not a finding" in findings.read_text():
        failures.append(
            "FINDINGS.md contains a fragment generated from synthetic data"
        )
    for md in ROOT.glob("results/**/findings.md"):
        if "Not a finding" in md.read_text():
            failures.append(
                f"{md.relative_to(ROOT)} was generated from synthetic data and "
                "must not be committed as a finding"
            )


def main() -> int:
    readme = (ROOT / "README.md").read_text()
    failures: list[str] = []
    check_test_counts(readme, failures)
    check_track_assignment(readme, failures)
    check_every_built_track_has_a_runner(failures)
    check_version_consistency(failures)
    check_no_placeholders(failures)
    check_no_synthetic_findings(failures)

    # the prose guard is a separate script so it can be run alone; it is called
    # here so there is exactly one command that has to pass before a push
    import subprocess as _sp

    prose = _sp.run(
        [sys.executable, str(ROOT / "scripts" / "check_prose.py")],
        cwd=ROOT, capture_output=True, text=True,
    )
    if prose.returncode != 0:
        failures += [
            line.strip().lstrip("- ")
            for line in prose.stdout.splitlines()
            if line.strip().startswith("-")
        ]

    if failures:
        print("claim check FAILED")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("claim check OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
