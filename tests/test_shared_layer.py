"""Tests for the shared layer.

Two classes of test here:

* mechanical ones (dtypes, index arithmetic, split disjointness)
* claim-pinning ones, marked PINNED, which encode a factual statement made in
  the README or docs. If a PINNED test fails, a documented claim has drifted and
  the doc has to change with the code.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from revlogid import splits, synth, tracks
from revlogid.validate import validate
from revlogid.adapters import anki_revlogs, duolingo_hlr
from revlogid.schema import (
    CANONICAL_COLUMNS,
    Capabilities,
    CapabilityError,
    ReviewSet,
    coerce,
)


# --------------------------------------------------------------------------
# fixtures that mimic the real on-disk schemas exactly
# --------------------------------------------------------------------------


def fake_anki_revlogs(n_users: int = 6, seed: int = 0) -> pd.DataFrame:
    """Columns exactly as emitted by anki-revlogs-dataset-builder."""
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n_users):
        for card in range(12):
            day = 0
            for i in range(rng.integers(4, 9)):
                rating = int(rng.choice([1, 2, 3, 4], p=[0.15, 0.15, 0.55, 0.15]))
                rows.append(
                    {
                        "user_id": u,
                        "card_id": card,
                        "day_offset": int(day),
                        "rating": rating,
                        "state": 0 if i == 0 else 1,
                        "duration": int(rng.integers(800, 20_000)),
                        "elapsed_days": -1 if i == 0 else 3,
                        "elapsed_seconds": -1 if i == 0 else 259_200,
                        "deck_id": card % 3,
                    }
                )
                day += int(rng.integers(1, 40))
    return pd.DataFrame(rows)


def fake_duolingo_traces(n_users: int = 6, seed: int = 0) -> pd.DataFrame:
    """Columns exactly as in learning_traces.13m.csv."""
    rng = np.random.default_rng(seed)
    base = 1_362_096_000  # 2013-03-01
    rows = []
    for u in range(n_users):
        for lex in range(10):
            ts = base + int(rng.integers(0, 3600 * 24))
            for _ in range(rng.integers(2, 6)):
                seen = int(rng.integers(1, 7))
                correct = int(rng.integers(0, seen + 1))
                rows.append(
                    {
                        "p_recall": correct / seen,
                        "timestamp": ts,
                        "delta": int(rng.integers(3600, 86_400 * 5)),
                        "user_id": f"u{u:03d}",
                        "learning_language": "es",
                        "ui_language": "en",
                        "lexeme_id": f"lex{lex:03d}",
                        "lexeme_string": f"word{lex}/word{lex}<n>",
                        "history_seen": int(rng.integers(1, 30)),
                        "history_correct": int(rng.integers(0, 20)),
                        "session_seen": seen,
                        "session_correct": correct,
                    }
                )
                ts += int(rng.integers(3600, 86_400 * 3))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# schema
# --------------------------------------------------------------------------


def test_coerce_requires_every_canonical_column():
    df = pd.DataFrame({c: [1] for c in CANONICAL_COLUMNS[:-1]})
    with pytest.raises(ValueError, match="missing canonical columns"):
        coerce(df)


def test_synthetic_set_validates_clean():
    rs = synth.generate(n_learners=15, n_items=25, days=200, seed=3)
    rep = validate(rs)
    assert rep.ok, rep
    assert rs.synthetic is True
    assert list(rs.frame.columns) == list(CANONICAL_COLUMNS)


def test_review_index_and_elapsed_days_agree():
    rs = synth.generate(n_learners=10, n_items=20, days=120, seed=1)
    df = rs.frame
    first = df["review_index"] == 1
    assert df.loc[first, "elapsed_days"].isna().all()
    assert (df.loc[~first, "elapsed_days"] > 0).all()


def test_capability_gate_raises_with_a_useful_message():
    caps = anki_revlogs.capabilities(observation_days=900)
    with pytest.raises(CapabilityError, match="item_text"):
        caps.require("item_text")


def test_validator_rejects_mixed_outcome_kinds():
    rs = synth.generate(n_learners=8, n_items=10, days=60, seed=2)
    rs.frame.loc[0, "outcome_kind"] = "session_proportion"
    rep = validate(rs)
    assert not rep.ok
    assert any("mixed outcome_kind" in e for e in rep.errors)


def test_validator_rejects_capability_that_the_frame_contradicts():
    rs = synth.generate(n_learners=8, n_items=10, days=60, seed=2)
    caps = rs.capabilities
    rs.capabilities = Capabilities(
        name=caps.name,
        binary_outcome=True,
        graded_response=True,
        response_latency=True,
        wall_clock=True,  # a lie: the frame has NaT
        item_text=False,
        item_grouping=True,
        observation_days=caps.observation_days,
    )
    rep = validate(rs)
    assert any("wall_clock" in e for e in rep.errors)


def test_validator_rejects_a_window_shorter_than_the_data():
    rs = synth.generate(n_learners=8, n_items=10, days=90, seed=4)
    caps = rs.capabilities
    rs.capabilities = Capabilities(
        name=caps.name,
        binary_outcome=True,
        graded_response=True,
        response_latency=True,
        wall_clock=False,
        item_text=False,
        item_grouping=True,
        observation_days=5,
    )
    rep = validate(rs)
    assert any("capabilities declare" in e for e in rep.errors)


# --------------------------------------------------------------------------
# adapters
# --------------------------------------------------------------------------


def test_anki_adapter_produces_a_valid_canonical_set():
    rs = anki_revlogs.from_raw(fake_anki_revlogs(), min_reviews_per_learner=5)
    rep = validate(rs)
    assert rep.ok, rep
    assert rs.capabilities.name == "anki-revlogs-10k"


def test_anki_outcome_is_rating_gt_1():
    raw = fake_anki_revlogs()
    rs = anki_revlogs.from_raw(raw, min_reviews_per_learner=1)
    merged = rs.frame
    assert set(merged.loc[merged["rating"] == 1, "outcome"]) == {0.0}
    assert set(merged.loc[merged["rating"] > 1, "outcome"]) == {1.0}


def test_duolingo_adapter_produces_a_valid_canonical_set():
    rs = duolingo_hlr.from_raw(fake_duolingo_traces())
    rep = validate(rs)
    assert rep.ok, rep
    assert rs.capabilities.left_truncated is True
    assert (rs.frame["trials"] >= 1).all()


def test_duolingo_outcome_is_a_proportion_not_a_bernoulli_draw():
    rs = duolingo_hlr.from_raw(fake_duolingo_traces(seed=5))
    assert set(rs.frame["outcome_kind"]) == {"session_proportion"}
    assert rs.frame["trials"].max() > 1


def test_adapters_disagree_on_exactly_the_capabilities_that_matter():
    """PINNED: the split of tracks between the two datasets rests on this."""
    a = anki_revlogs.capabilities(observation_days=900)
    d = duolingo_hlr.capabilities()
    assert (a.response_latency, d.response_latency) == (True, False)
    assert (a.item_text, d.item_text) == (False, True)
    assert (a.wall_clock, d.wall_clock) == (False, True)
    assert (a.graded_response, d.graded_response) == (True, False)
    assert (a.left_truncated, d.left_truncated) == (False, True)
    assert d.observation_days == 14


# --------------------------------------------------------------------------
# tracks: the plan review, as executable assertions
# --------------------------------------------------------------------------


def test_anki_supports_exactly_tracks_2_3_5_7():
    """PINNED: README claims the Anki logs answer tracks 2, 3, 5 and 7."""
    caps = anki_revlogs.capabilities(observation_days=900)
    ok = {t.number for t in tracks.TRACKS if t.supported_by(caps) and t.number > 1}
    assert ok == {2, 3, 5, 7}


def test_duolingo_supports_exactly_tracks_4_6_8():
    """PINNED: README claims the Duolingo traces answer tracks 4, 6 and 8."""
    caps = duolingo_hlr.capabilities()
    ok = {t.number for t in tracks.TRACKS if t.supported_by(caps) and t.number > 1}
    assert ok == {4, 6, 8}


def test_no_single_dataset_supports_every_track():
    """PINNED: the repo needs both downloads; neither source is sufficient."""
    for caps in (anki_revlogs.capabilities(900), duolingo_hlr.capabilities()):
        assert not all(t.supported_by(caps) for t in tracks.TRACKS if t.number > 1)


def test_attrition_track_is_blocked_on_duolingo_for_the_stated_reason():
    problems = tracks.BY_SLUG["attrition"].check(duolingo_hlr.capabilities())
    joined = " ".join(problems)
    assert "left-truncated" in joined
    assert "14 days" in joined


def test_require_for_raises_at_a_track_entry_point():
    with pytest.raises(CapabilityError, match="item-difficulty"):
        tracks.require_for("item-difficulty", anki_revlogs.capabilities(900))


# --------------------------------------------------------------------------
# splits
# --------------------------------------------------------------------------


def test_group_kfold_never_leaks_a_learner_across_the_split():
    rs = synth.generate(n_learners=30, n_items=25, days=150, seed=7)
    df = rs.frame
    for train, test in splits.group_kfold(df, n_splits=5, seed=1):
        assert set(df.iloc[train]["learner_id"]) & set(df.iloc[test]["learner_id"]) == set()
        assert len(train) + len(test) == len(df)


def test_group_kfold_covers_every_row_exactly_once_across_folds():
    rs = synth.generate(n_learners=25, n_items=20, days=120, seed=8)
    df = rs.frame
    seen = np.concatenate([test for _, test in splits.group_kfold(df, 5, seed=2)])
    assert sorted(seen.tolist()) == list(range(len(df)))


def test_group_kfold_is_deterministic_given_a_seed():
    rs = synth.generate(n_learners=20, n_items=15, days=90, seed=9)
    a = [t.tolist() for _, t in splits.group_kfold(rs.frame, 4, seed=11)]
    b = [t.tolist() for _, t in splits.group_kfold(rs.frame, 4, seed=11)]
    assert a == b


def test_group_kfold_refuses_more_folds_than_groups():
    rs = synth.generate(n_learners=3, n_items=10, days=60, seed=10)
    with pytest.raises(ValueError, match="cannot fill"):
        list(splits.group_kfold(rs.frame, n_splits=5))


def test_temporal_holdout_puts_the_future_in_test():
    rs = synth.generate(n_learners=20, n_items=20, days=150, seed=12)
    df = rs.frame
    train, test = splits.temporal_holdout(df, 0.2)
    assert df.iloc[train]["day_offset"].max() <= df.iloc[test]["day_offset"].min()


def test_independence_check_catches_a_one_versus_one_comparison():
    df = pd.DataFrame(
        {"learner_id": [1, 1, 1, 2, 2, 2], "arm": ["a", "a", "a", "b", "b", "b"]}
    )
    with pytest.raises(ValueError, match="not replicated"):
        splits.independence_check(df, "arm", min_groups=2)


def test_independence_check_passes_when_arms_are_replicated():
    df = pd.DataFrame(
        {"learner_id": [1, 2, 3, 4, 5, 6], "arm": ["a", "a", "a", "b", "b", "b"]}
    )
    splits.independence_check(df, "arm", min_groups=2)


def test_module_exposes_no_row_level_kfold():
    """PINNED: naive row splits are deliberately absent from the split module."""
    assert not [n for n in dir(splits) if n.lower() in {"kfold", "train_test_split"}]


# --------------------------------------------------------------------------
# study-day boundary for raw exports
# --------------------------------------------------------------------------


def _stamps(hours, days=20, start="2024-03-01"):
    """One review at each listed UTC hour on each of ``days`` days."""
    base = pd.Timestamp(start, tz="UTC")
    return pd.Series(
        [base + pd.Timedelta(days=d, hours=h, minutes=7) for d in range(days)
         for h in hours]
    )


def _raw(ts, card_ids):
    return pd.DataFrame({
        "card_id": card_ids,
        "review_rating": 3,
        "review_time": [t.isoformat() for t in ts],
        "review_duration": 1000,
    })


def test_day_index_moves_the_boundary_to_the_rollover_hour():
    from revlogid.schema import day_index

    ts = pd.Series(pd.to_datetime(
        ["2024-03-01T23:30:00Z", "2024-03-02T01:30:00Z", "2024-03-02T04:30:00Z"]
    ))
    # UTC midnight splits the first two; a 04:00 UTC rollover does not
    d0, d4 = day_index(ts), day_index(ts, 4)
    assert d0[1] - d0[0] == 1
    assert d4[1] - d4[0] == 0
    assert d4[2] - d4[1] == 1


def test_rollover_is_inferred_inside_the_quiet_gap():
    """A learner active 15:00 to 05:00 UTC gets a boundary in 06:00 to 14:00."""
    from revlogid.schema import infer_rollover_hour_utc

    busy = list(range(15, 24)) + list(range(0, 6))
    assert infer_rollover_hour_utc(_stamps(busy)) == 10


def test_one_stray_review_does_not_drag_the_rollover_out_of_the_gap():
    """A few stray night reviews must not send the boundary to a daytime lull.

    Active 08:00 to 23:00 UTC with an empty hour at 15:00, asleep 00:00 to
    07:00 except for one review in each night hour over the whole log. The
    emptiest single hour is 15:00, but the sleep gap is the long quiet run.
    """
    from revlogid.schema import infer_rollover_hour_utc

    busy = [h for h in range(8, 24) if h != 15]
    ts = pd.concat([_stamps(busy), _stamps(range(0, 8), days=1)],
                   ignore_index=True)
    assert infer_rollover_hour_utc(ts) == 4


def test_rollover_falls_back_to_utc_midnight_when_there_is_nothing_to_infer():
    from revlogid.schema import infer_rollover_hour_utc

    assert infer_rollover_hour_utc(pd.Series([], dtype="datetime64[ns, UTC]")) == 0
    assert infer_rollover_hour_utc(_stamps(range(24))) == 0
    assert infer_rollover_hour_utc(pd.Series([pd.NaT, pd.NaT])) == 0


def test_rollover_tie_between_equal_gaps_is_deterministic():
    """Two equally long quiet runs: the earliest UTC hour wins, every time."""
    from revlogid.schema import infer_rollover_hour_utc

    busy = [h for h in range(24) if h not in (2, 3, 4, 14, 15, 16)]
    ts = _stamps(busy)
    assert infer_rollover_hour_utc(ts) == 3
    assert infer_rollover_hour_utc(ts.sample(frac=1, random_state=1)) == 3


def test_anki_export_rejects_a_rollover_that_is_not_an_hour():
    from revlogid.adapters import anki_export

    raw = _raw(_stamps([20, 22]), [1, 2] * 20)
    for bad in (24, -1, 4.5, "4", True):
        with pytest.raises(ValueError, match="rollover_hour_utc"):
            anki_export.from_raw(raw, rollover_hour_utc=bad)


def test_concat_keeps_each_exports_own_day_boundary():
    """An explicit rollover chosen at load time must survive stacking."""
    from revlogid.adapters import anki_export

    # one card reviewed at 23:00 and again at 01:00 UTC each night
    ts = _stamps([23, 1], days=5)
    raw = _raw(ts.sort_values(), [7] * len(ts))
    utc = anki_export.from_raw(raw, rollover_hour_utc=0)
    late = anki_export.from_raw(raw, rollover_hour_utc=12)
    both = anki_export.concat([utc, late])
    for i, alone in enumerate((utc, late)):
        stacked = both.frame[both.frame["learner_id"] == i]
        np.testing.assert_array_equal(
            stacked["elapsed_days"].to_numpy(), alone.frame["elapsed_days"].to_numpy()
        )
    # and the two boundaries really do differ on this pattern
    assert not np.array_equal(
        utc.frame["elapsed_days"].to_numpy(), late.frame["elapsed_days"].to_numpy()
    )
