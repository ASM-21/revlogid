"""Provenance for a findings fragment.

A finding is only worth anything if someone can tell what produced it. This
records the three things that determine a number and are otherwise invisible in
the output: the environment, the code, and the exact slice of data used.

The dataset fingerprint deliberately does **not** hash the raw file. Tracks
subsample learners, filter to a course, or cap rows, so the file on disk is not
what the number was computed from. What gets hashed is the canonical review log
after adaptation and subsetting: learner count, item count, row count, the
observation window, and a digest over the identifier and outcome columns. Two
runs that produce the same fingerprint saw the same data; two that do not,
did not, however identical their command lines look.

Nothing here is secret: the digest covers opaque integer ids and outcomes, not
learner identities or raw text.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

TRACKED_PACKAGES = ("numpy", "pandas", "scipy", "pyarrow", "matplotlib")


def _package_versions() -> dict:
    out = {}
    for name in TRACKED_PACKAGES:
        try:
            module = __import__(name)
            out[name] = getattr(module, "__version__", "unknown")
        except ImportError:
            out[name] = "not installed"
    return out


def _git_state() -> dict:
    """Commit and dirty flag, when the code is in a git checkout."""

    def run(*args: str) -> str | None:
        try:
            return subprocess.run(
                args,
                cwd=Path(__file__).resolve().parents[2],
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout.strip() or None
        except Exception:
            return None

    commit = run("git", "rev-parse", "HEAD")
    if not commit:
        return {"commit": None, "dirty": None}
    status = run("git", "status", "--porcelain") or ""
    # Generating FINDINGS.md dirties FINDINGS.md, and results/ is ignored
    # working output. Counting either would flag every clean run as dirty, which
    # would make the flag useless exactly when it matters.
    self_generated = {"FINDINGS.md"}
    dirty_paths = [
        line[3:].strip()
        for line in status.splitlines()
        if line[3:].strip() and line[3:].strip() not in self_generated
        and not line[3:].strip().startswith("results/")
    ]
    return {"commit": commit, "dirty": bool(dirty_paths)}


def dataset_fingerprint(rs) -> dict:
    """A digest over the canonical log actually used, not the file on disk."""
    df = rs.frame
    if df.empty:
        return {"rows": 0, "digest": None}
    payload = np.ascontiguousarray(
        np.column_stack(
            [
                df["learner_id"].to_numpy(dtype="int64"),
                df["item_id"].to_numpy(dtype="int64"),
                df["day_offset"].to_numpy(dtype="int64"),
                np.round(df["outcome"].to_numpy(dtype="float64"), 6),
                df["trials"].to_numpy(dtype="int64"),
            ]
        )
    )
    digest = hashlib.sha256(payload.tobytes()).hexdigest()
    return {
        "source": rs.capabilities.name,
        "provenance": rs.capabilities.provenance,
        "licence": rs.license,
        "synthetic": bool(rs.synthetic),
        "rows": int(len(df)),
        "learners": int(rs.n_learners),
        "items": int(rs.n_items),
        "observation_days": int(rs.capabilities.observation_days),
        "left_truncated": bool(rs.capabilities.left_truncated),
        "mean_outcome": round(float(df["outcome"].mean()), 6),
        "digest": digest[:32],
    }


@dataclass
class Provenance:
    generated_utc: str
    python: str
    platform: str
    packages: dict
    git: dict
    command: str
    datasets: list = field(default_factory=list)

    @classmethod
    def capture(cls, command: str, review_sets=()) -> "Provenance":
        # a reproduce command containing an absolute path from the machine that
        # produced it is not a reproduce command
        root = str(Path(__file__).resolve().parents[2]) + "/"
        command = command.replace(root, "")
        return cls(
            generated_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            python=sys.version.split()[0],
            platform=platform.platform(),
            packages=_package_versions(),
            git=_git_state(),
            command=command,
            datasets=[dataset_fingerprint(rs) for rs in review_sets],
        )

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True)

    def write(self, directory: Path) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "provenance.json"
        path.write_text(self.to_json())
        return path

    def to_markdown(self) -> str:
        """A compact block for the end of a findings fragment."""
        lines = ["<details>", "<summary>Provenance</summary>", ""]
        dirty = self.git.get("dirty")
        commit = self.git.get("commit")
        code = (
            f"{commit[:12]}{' (uncommitted changes present)' if dirty else ''}"
            if commit
            else "not a git checkout"
        )
        lines += [
            f"- generated: {self.generated_utc}",
            f"- code: {code}",
            f"- python {self.python} on {self.platform}",
            "- packages: "
            + ", ".join(f"{k} {v}" for k, v in sorted(self.packages.items())),
            f"- command: `{self.command}`",
        ]
        for d in self.datasets:
            if not d.get("digest"):
                continue
            lines.append(
                f"- data: {d['source']} "
                f"({'SYNTHETIC, ' if d['synthetic'] else ''}"
                f"{d['rows']:,} rows / {d['learners']:,} learners / "
                f"{d['items']:,} items / {d['observation_days']}d), "
                f"digest `{d['digest']}`, licence {d['licence']}"
            )
        lines += ["", "</details>", ""]
        return "\n".join(lines)


def same_data(a: dict, b: dict) -> bool:
    """Did two runs see the same slice? Compare fingerprints, not command lines."""
    return bool(a.get("digest") and a.get("digest") == b.get("digest"))
