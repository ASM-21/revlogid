"""revlogid: shared layer for spaced-repetition research tracks."""

from .schema import (
    CANONICAL_COLUMNS,
    Capabilities,
    CapabilityError,
    ReviewSet,
    coerce,
    day_index,
    epoch_seconds,
)
from .validate import ValidationReport, validate
from . import grouping, power, provenance, splits, synth, tracks

__version__ = "1.1.0"

__all__ = [
    "CANONICAL_COLUMNS",
    "Capabilities",
    "CapabilityError",
    "ReviewSet",
    "ValidationReport",
    "coerce",
    "epoch_seconds",
    "day_index",
    "validate",
    "grouping",
    "power",
    "provenance",
    "splits",
    "synth",
    "tracks",
]
