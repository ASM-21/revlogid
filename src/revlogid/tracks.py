"""The eight tracks, and the capabilities each one structurally requires.

This module is the machine-readable form of the plan review. Before writing a
line of track code you can ask whether the dataset you have can answer the
question at all::

    from revlogid import tracks
    from revlogid.adapters import anki_revlogs

    print(tracks.fit_report(anki_revlogs.capabilities(observation_days=900)))

The point is to fail at the planning step rather than three days into a track
that was never identifiable from the data. Two of the tracks in the original
eight-track sketch were not answerable on the dataset they were assigned to.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .schema import Capabilities, CapabilityError


@dataclass(frozen=True)
class Track:
    number: int
    slug: str
    question: str
    #: capability attribute names that must be True
    requires: tuple[str, ...] = ()
    #: minimum observation window in days
    min_observation_days: int = 0
    #: minimum independent learners the estimator needs. Not a field-presence
    #: question: a one-learner source passes every capability check and then
    #: yields a zero-width bootstrap interval, which reads as a confident result.
    min_learners: int = 0
    #: minimum distinct items
    min_items: int = 0
    #: True if the claim needs complete histories from first exposure
    needs_complete_histories: bool = False
    notes: str = ""

    def check(self, caps: Capabilities) -> list[str]:
        """Return a list of reasons this dataset cannot support the track."""
        problems: list[str] = []
        try:
            caps.require(*self.requires)
        except CapabilityError as exc:
            problems.append(str(exc))
        if self.min_observation_days:
            try:
                caps.require_observation_days(self.min_observation_days)
            except CapabilityError as exc:
                problems.append(str(exc))
        if self.min_learners:
            try:
                caps.require_learners(self.min_learners)
            except CapabilityError as exc:
                problems.append(str(exc))
        if self.min_items:
            try:
                caps.require_items(self.min_items)
            except CapabilityError as exc:
                problems.append(str(exc))
        if self.needs_complete_histories:
            try:
                caps.require_complete_histories()
            except CapabilityError as exc:
                problems.append(str(exc))
        return problems

    def supported_by(self, caps: Capabilities) -> bool:
        return not self.check(caps)


TRACKS: tuple[Track, ...] = (
    Track(
        1,
        "ingest",
        "Can a clean, large-scale real review log be assembled, and which "
        "questions is each source structurally able to answer?",
        notes="This module and the adapters are that track's deliverable.",
    ),
    Track(
        2,
        "forgetting-curves",
        "Which forgetting-curve family (exponential, power-law, two-component "
        "stability/retrievability, Leitner) best predicts held-out recall, and "
        "does the ranking change between per-item, per-learner and pooled fits?",
        requires=("binary_outcome",),
        min_observation_days=90,
        min_items=20,
        notes=(
            "Needs a long window and per-review outcomes, so this is an Anki-logs "
            "track. Duolingo's two-week session proportions cannot separate "
            "curve families at long intervals."
        ),
    ),
    Track(
        3,
        "budget-scheduler",
        "Under a fixed daily review budget, does a retention-maximising schedule "
        "beat FSRS's own scheduler, not just SM-2 and review-everything-due?",
        requires=("binary_outcome", "graded_response"),
        min_observation_days=90,
        min_items=20,
        notes=(
            "Baseline changed from SM-2 to FSRS. Beating SM-2 is already published "
            "and would re-derive a known result."
        ),
    ),
    Track(
        4,
        "item-difficulty",
        "Do IRT and BKT models of item difficulty beat lexical heuristics "
        "(frequency, length, past success rate) at predicting the next response?",
        requires=("item_text",),
        min_learners=20,
        notes=(
            "Reassigned to Duolingo. Anki cards are anonymised integers, so the "
            "lexical baselines this track is built to beat cannot be computed there."
        ),
    ),
    Track(
        5,
        "desirable-difficulty",
        "Is desirable difficulty visible in review logs once item difficulty and "
        "learner ability are controlled, using latency as the difficulty proxy?",
        requires=("response_latency", "binary_outcome"),
        min_observation_days=90,
        # the headline interval is a learner-clustered bootstrap, which is a
        # resample of one person unless there are learners to resample
        min_learners=20,
        notes=(
            "Anki only: Duolingo's public release has no response times. Strictly "
            "observational, so the deliverable includes what a randomised "
            "difficulty manipulation would have to show."
        ),
    ),
    Track(
        6,
        "interference",
        "Does reviewing similar items close together depress retention "
        "(interference), and does related prior knowledge raise it (transfer)?",
        requires=("item_text", "item_grouping", "wall_clock"),
        min_learners=20,
        notes=(
            "Reassigned to Duolingo, and split: orthographic/semantic similarity "
            "needs lexeme strings; the weaker deck-proximity version is the only "
            "form runnable on Anki."
        ),
    ),
    Track(
        7,
        "attrition",
        "What predicts abandoning a course, and do early and late dropout have "
        "different hazard predictors?",
        requires=("binary_outcome",),
        min_observation_days=180,
        # a hazard model over one subject is not a hazard model
        min_learners=30,
        needs_complete_histories=True,
        notes=(
            "Cannot use Duolingo despite the original plan: a two-week "
            "left-truncated window has no time-to-dropout to model. Anki logs "
            "only, and dropout has to be defined as a censored gap, not as an "
            "observed exit."
        ),
    ),
    Track(
        8,
        "timing",
        "Beyond interval length, does timing (time of day, weekday, session "
        "position) add predictive power?",
        requires=("wall_clock",),
        notes=(
            "The time-of-day half is Duolingo only: the published Anki builder "
            "derives day_offset and drops review_time. The session-position half "
            "survives on Anki via elapsed_seconds."
        ),
    ),
)

BY_SLUG = {t.slug: t for t in TRACKS}


def fit_report(caps: Capabilities) -> str:
    """Human-readable table of which tracks this dataset can and cannot support."""
    lines = [f"dataset: {caps.name} ({caps.observation_days}d window)"]
    for t in TRACKS:
        problems = t.check(caps)
        mark = "OK  " if not problems else "NO  "
        lines.append(f"  {mark}{t.number} {t.slug}")
        for p in problems:
            lines.append(f"        {p.splitlines()[0]}")
    return "\n".join(lines)


def require_for(slug: str, caps: Capabilities) -> None:
    """Raise if ``caps`` cannot support the named track. Call this at the top of
    every track's entry point, so a track cannot silently run on a dataset that
    does not contain what its question needs."""
    track = BY_SLUG[slug]
    problems = track.check(caps)
    if problems:
        raise CapabilityError(
            f"track {track.number} ({track.slug}) is not identifiable from "
            f"{caps.name!r}:\n  - " + "\n  - ".join(p.splitlines()[0] for p in problems)
        )
