"""Lexical similarity between Duolingo lexemes.

The raw ``lexeme_string`` looks like ``bebe/beber<vblex><pri><p3><sg>``: a
surface form, a lemma, and a bag of morphological tags. Three similarity
channels come out of that, and they are kept separate rather than blended into
one score, because they support different claims:

``orthographic``
    Normalised edit distance on the surface form. Two words that *look* alike
    are the classic interference case.
``morphological``
    Jaccard overlap of the tag set. Two forms of the same paradigm compete in a
    different way from two lookalike unrelated words.
``lemma``
    Same lemma, different surface form. The strongest form of within-paradigm
    competition.

Similarity is computed lazily and cached per unordered pair. All-pairs over a
large vocabulary is quadratic and mostly wasted, because only items that
actually co-occur in a session are ever compared.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

TAG_RE = re.compile(r"<([^>]+)>")


@dataclass(frozen=True)
class Lexeme:
    surface: str
    lemma: str
    tags: frozenset[str]

    @property
    def is_parsed(self) -> bool:
        return bool(self.surface)


def parse_lexeme(raw: str | None) -> Lexeme:
    """Parse ``surface/lemma<tag><tag>`` defensively.

    Real data has malformed rows. A string that does not parse yields an empty
    Lexeme rather than raising, and :func:`similarity` returns 0 for it, so one
    bad row cannot take out a whole fit.
    """
    if not raw or not isinstance(raw, str):
        return Lexeme("", "", frozenset())
    text = raw.strip()
    tags = frozenset(TAG_RE.findall(text))
    head = TAG_RE.sub("", text)
    if "/" in head:
        surface, lemma = head.split("/", 1)
    else:
        surface, lemma = head, head
    return Lexeme(surface.strip().lower(), lemma.strip().lower(), tags)


@lru_cache(maxsize=200_000)
def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance, iterative with a single row of state."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cur.append(
                min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
            )
        prev = cur
    return prev[-1]


def orthographic_similarity(a: Lexeme, b: Lexeme) -> float:
    if not a.surface or not b.surface:
        return 0.0
    longest = max(len(a.surface), len(b.surface))
    if longest == 0:
        return 0.0
    return 1.0 - edit_distance(a.surface, b.surface) / longest


def morphological_similarity(a: Lexeme, b: Lexeme) -> float:
    if not a.tags and not b.tags:
        return 0.0
    union = a.tags | b.tags
    if not union:
        return 0.0
    return len(a.tags & b.tags) / len(union)


def lemma_similarity(a: Lexeme, b: Lexeme) -> float:
    if not a.lemma or not b.lemma:
        return 0.0
    return 1.0 if a.lemma == b.lemma else 0.0


CHANNELS = ("orthographic", "morphological", "lemma")


@dataclass
class SimilarityTable:
    """Cached similarity lookup over the item ids present in a frame."""

    lexemes: dict = field(default_factory=dict)
    _cache: dict = field(default_factory=dict)

    @classmethod
    def from_frame(cls, df) -> "SimilarityTable":
        pairs = (
            df[["item_id", "item_text"]]
            .dropna(subset=["item_text"])
            .drop_duplicates("item_id")
        )
        return cls(
            lexemes={
                int(i): parse_lexeme(t)
                for i, t in zip(pairs["item_id"], pairs["item_text"])
            }
        )

    def parsed_fraction(self) -> float:
        if not self.lexemes:
            return 0.0
        return float(
            np.mean([lex.is_parsed for lex in self.lexemes.values()])
        )

    def similarity(self, i: int, j: int, channel: str = "orthographic") -> float:
        if i == j:
            return 0.0  # an item does not interfere with itself
        key = (min(i, j), max(i, j), channel)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        a = self.lexemes.get(int(i))
        b = self.lexemes.get(int(j))
        if a is None or b is None:
            value = 0.0
        elif channel == "orthographic":
            value = orthographic_similarity(a, b)
        elif channel == "morphological":
            value = morphological_similarity(a, b)
        elif channel == "lemma":
            value = lemma_similarity(a, b)
        else:
            raise ValueError(f"unknown similarity channel {channel!r}")
        self._cache[key] = value
        return value

    def neighbour_similarity(
        self, target: int, others, channel: str = "orthographic"
    ) -> tuple[float, float]:
        """Max and mean similarity of ``target`` to a set of neighbouring items."""
        values = [self.similarity(target, o, channel) for o in others if o != target]
        if not values:
            return 0.0, 0.0
        return float(max(values)), float(np.mean(values))
