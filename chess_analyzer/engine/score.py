"""Score normalization for detectors.

Stockfish returns `(cp | mate)` as two channels. For detector comparisons we
need a single comparable integer. Mate scores are saturated to ±MATE_CP, with
closer mates having larger magnitude so they still order correctly relative to
each other.
"""
from __future__ import annotations

from chess_analyzer.models import EngineLine

MATE_CP = 100_000


def cp_or_mate_white(line: EngineLine) -> int | None:
    """Single white-POV scalar for an EngineLine. None only if engine returned
    neither cp nor mate (shouldn't happen for a valid position)."""
    if line.score_mate is not None:
        sign = 1 if line.score_mate > 0 else -1
        # Closer mates score higher in magnitude.
        magnitude = MATE_CP - max(0, abs(line.score_mate))
        return sign * magnitude
    return line.score_cp


def cp_or_mate_stm(line: EngineLine, stm_is_white: bool) -> int | None:
    val = cp_or_mate_white(line)
    if val is None:
        return None
    return val if stm_is_white else -val


def saturate_cp_to_stm(cp_white: int | None, stm_is_white: bool) -> int | None:
    """For raw cp values already extracted from cache (no mate channel)."""
    if cp_white is None:
        return None
    return cp_white if stm_is_white else -cp_white
