"""Dataset adapters. Each declares the capabilities of its source."""

from . import anki_export, anki_revlogs, duolingo_hlr

__all__ = ["anki_export", "anki_revlogs", "duolingo_hlr"]
