"""Tests for the provenance record attached to every findings fragment."""

from __future__ import annotations

import json

import pytest

from revlogid import synth
from revlogid.provenance import (
    Provenance,
    dataset_fingerprint,
    same_data,
)


@pytest.fixture(scope="module")
def rs():
    return synth.generate(n_learners=12, n_items=10, days=200, seed=5)


def test_fingerprint_covers_the_slice_actually_used_not_the_file(rs):
    """PINNED: tracks subsample, so the file on disk is not what produced a number.

    Two runs on different subsets must not share a fingerprint however identical
    their command lines look.
    """
    whole = dataset_fingerprint(rs)
    half = rs.frame[rs.frame["learner_id"] < 6]
    subset = dataset_fingerprint(
        type(rs)(frame=half, capabilities=rs.capabilities, license=rs.license,
                 synthetic=True)
    )
    assert whole["digest"] != subset["digest"]
    assert subset["rows"] < whole["rows"]


def test_fingerprint_is_stable_for_the_same_data(rs):
    a = dataset_fingerprint(rs)
    b = dataset_fingerprint(rs)
    assert same_data(a, b)


def test_fingerprint_ignores_row_order(rs):
    """Reordering rows is not a different dataset."""
    shuffled = type(rs)(
        frame=rs.frame.sample(frac=1.0, random_state=3).sort_values(
            ["learner_id", "item_id", "day_offset"], kind="mergesort"
        ),
        capabilities=rs.capabilities,
        license=rs.license,
        synthetic=True,
    )
    assert same_data(dataset_fingerprint(rs), dataset_fingerprint(shuffled))


def test_fingerprint_records_whether_the_data_was_generated(rs):
    d = dataset_fingerprint(rs)
    assert d["synthetic"] is True
    assert "GENERATED" in d["provenance"]


def test_capture_records_environment_and_command(rs):
    p = Provenance.capture("python -m tracks.attrition.run --synthetic", [rs])
    assert p.python
    assert "numpy" in p.packages and "pandas" in p.packages
    assert p.command.startswith("python -m")
    assert len(p.datasets) == 1


def test_provenance_json_round_trips(tmp_path, rs):
    p = Provenance.capture("cmd", [rs])
    path = p.write(tmp_path)
    loaded = json.loads(path.read_text())
    assert loaded["command"] == "cmd"
    assert loaded["datasets"][0]["digest"] == p.datasets[0]["digest"]


def test_markdown_block_names_the_digest_and_the_licence(rs):
    md = Provenance.capture("cmd", [rs]).to_markdown()
    assert "<details>" in md and "</details>" in md
    assert rs.capabilities.name in md
    assert "digest" in md
    assert "SYNTHETIC" in md


def test_markdown_flags_uncommitted_code():
    p = Provenance.capture("cmd")
    p.git = {"commit": "a" * 40, "dirty": True}
    assert "uncommitted changes present" in p.to_markdown()


def test_same_data_is_false_without_a_digest():
    assert same_data({}, {}) is False
    assert same_data({"digest": "x"}, {"digest": None}) is False
