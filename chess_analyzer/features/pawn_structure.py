"""§R1 Pawn structure taxonomy.

Each structure is a predicate over the per-file pawn presence + spot squares,
plus a canonical plan (one short sentence) keyed by color.

Detection is heuristic — meant to label positions for grouping, not to be
exhaustive. We return the first match in priority order.

Plans are intentionally short — they feed into the report and the Claude
coaching layer's prompt.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import chess


def pawn_squares(board: chess.Board, color: chess.Color) -> set[int]:
    return set(board.pieces(chess.PAWN, color))


def files_with_pawns(squares: set[int]) -> set[int]:
    return {chess.square_file(s) for s in squares}


def has_pawn(squares: set[int], file_idx: int, rank_idx: int) -> bool:
    return chess.square(file_idx, rank_idx) in squares


@dataclass
class Structure:
    key: str
    name: str
    match: Callable[[chess.Board], bool]
    plan_white: str
    plan_black: str


def plan_for(structure: Structure, color: str) -> str:
    return structure.plan_white if color == "white" else structure.plan_black


# Files: a=0 .. h=7. Ranks: 1=0 .. 8=7.
_A, _B, _C, _D, _E, _F, _G, _H = range(8)


def _is_iqp(board: chess.Board) -> bool:
    """One side has an isolated d-pawn on d4/d5 with no c or e pawn."""
    for color in (chess.WHITE, chess.BLACK):
        ps = pawn_squares(board, color)
        files = files_with_pawns(ps)
        # Look for d-pawn isolated.
        if _D in files and _C not in files and _E not in files:
            # And on d4 (white) or d5 (black).
            rank = 3 if color == chess.WHITE else 4
            if has_pawn(ps, _D, rank):
                return True
    return False


def _is_carlsbad(board: chess.Board) -> bool:
    """White: c3+d4 vs Black: c6+d5, e-pawns traded or both still on e3/e6."""
    w = pawn_squares(board, chess.WHITE)
    b = pawn_squares(board, chess.BLACK)
    if not (has_pawn(w, _D, 3) and has_pawn(w, _C, 2)):
        return False
    if not (has_pawn(b, _D, 4) and has_pawn(b, _C, 5)):
        return False
    # Half-open or both e-pawns present.
    return True


def _is_maroczy(board: chess.Board) -> bool:
    """White c4+e4 vs Black d6+e6, no Black c-pawn."""
    w = pawn_squares(board, chess.WHITE)
    b = pawn_squares(board, chess.BLACK)
    if not (has_pawn(w, _C, 3) and has_pawn(w, _E, 3)):
        return False
    if has_pawn(b, _C, 6):
        return False
    if not (has_pawn(b, _D, 5) and (has_pawn(b, _E, 5) or has_pawn(b, _E, 6))):
        return False
    return True


def _is_boleslavsky_hole(board: chess.Board) -> bool:
    """Black d6+e5 Sicilian shape (d5 hole). White d-pawn TRADED OFF (not on
    d-file at all). Otherwise this collides with the KID chain where white
    plays d5."""
    w = pawn_squares(board, chess.WHITE)
    b = pawn_squares(board, chess.BLACK)
    if _D in files_with_pawns(w):
        return False
    if not (has_pawn(b, _D, 5) and has_pawn(b, _E, 4)):
        return False
    return True


def _is_french_chain(board: chess.Board) -> bool:
    """White d4+e5 vs Black d5+e6."""
    w = pawn_squares(board, chess.WHITE)
    b = pawn_squares(board, chess.BLACK)
    return (
        has_pawn(w, _D, 3)
        and has_pawn(w, _E, 4)
        and has_pawn(b, _D, 4)
        and has_pawn(b, _E, 5)
    )


def _is_stonewall(board: chess.Board) -> bool:
    """White c3+d4+e3+f4 (or symmetric for black on ranks 5/6)."""
    for color in (chess.WHITE, chess.BLACK):
        ps = pawn_squares(board, color)
        r = (2, 3, 2, 3) if color == chess.WHITE else (5, 4, 5, 4)
        if (
            has_pawn(ps, _C, r[0])
            and has_pawn(ps, _D, r[1])
            and has_pawn(ps, _E, r[2])
            and has_pawn(ps, _F, r[3])
        ):
            return True
    return False


def _is_hedgehog(board: chess.Board) -> bool:
    """Black a6+b6+d6+e6, no c-pawn; White c4+e4."""
    w = pawn_squares(board, chess.WHITE)
    b = pawn_squares(board, chess.BLACK)
    if not (has_pawn(w, _C, 3) and has_pawn(w, _E, 3)):
        return False
    if has_pawn(b, _C, 6):
        return False
    if not (
        has_pawn(b, _A, 5)
        and has_pawn(b, _B, 5)
        and has_pawn(b, _D, 5)
        and has_pawn(b, _E, 5)
    ):
        return False
    return True


def _is_kid_chain(board: chess.Board) -> bool:
    """King's Indian chain: white d5+e4 vs black d6+e5."""
    w = pawn_squares(board, chess.WHITE)
    b = pawn_squares(board, chess.BLACK)
    return (
        has_pawn(w, _D, 4)
        and has_pawn(w, _E, 3)
        and has_pawn(b, _D, 5)
        and has_pawn(b, _E, 4)
    )


def _is_benoni(board: chess.Board) -> bool:
    """White c4+d5 vs Black c5+d6+e6."""
    w = pawn_squares(board, chess.WHITE)
    b = pawn_squares(board, chess.BLACK)
    return (
        has_pawn(w, _C, 3)
        and has_pawn(w, _D, 4)
        and has_pawn(b, _C, 4)
        and has_pawn(b, _D, 5)
        and has_pawn(b, _E, 5)
    )


def _is_closed_sicilian(board: chess.Board) -> bool:
    """Locked center c4/d3/e4 (white) with Black …c5 + …e6/d6."""
    w = pawn_squares(board, chess.WHITE)
    b = pawn_squares(board, chess.BLACK)
    return (
        has_pawn(w, _C, 3)
        and has_pawn(w, _D, 2)
        and has_pawn(w, _E, 3)
        and has_pawn(b, _C, 4)
    )


def _is_slav_symmetric(board: chess.Board) -> bool:
    """Symmetric c6+d5 vs c4+d4 (or c3+d4 after dxc4)."""
    w = pawn_squares(board, chess.WHITE)
    b = pawn_squares(board, chess.BLACK)
    return (
        has_pawn(w, _D, 3)
        and (has_pawn(w, _C, 2) or has_pawn(w, _C, 3))
        and has_pawn(b, _D, 4)
        and has_pawn(b, _C, 5)
    )


_STRUCTURES: list[Structure] = [
    Structure(
        "iqp",
        "Isolated Queen's Pawn",
        _is_iqp,
        "Piece play around the IQP, prepare d5 break, attack on kingside; trade pieces to neutralize.",
        "Blockade d5 with a knight, trade pieces to leave a weak pawn in endgame.",
    ),
    Structure(
        "carlsbad",
        "Carlsbad",
        _is_carlsbad,
        "Minority attack with b4-b5 to create a weak c6 pawn.",
        "Kingside attack with …f5, …Ne4, …Bd6/Bf6.",
    ),
    Structure(
        "maroczy_bind",
        "Maroczy Bind",
        _is_maroczy,
        "Maintain the c4+e4 bind, slow squeeze, prevent …b5/…d5.",
        "Break with …b5 or …d5 at the right moment; otherwise play piece-trades to ease the bind.",
    ),
    Structure(
        "boleslavsky_hole",
        "Boleslavsky Hole",
        _is_boleslavsky_hole,
        "Plant a knight on d5; clamp with c4; double rooks on d-file.",
        "Race with …b5 expansion or fight for d5 with …Be6/…Nb6; …f5 break if king safe.",
    ),
    Structure(
        "french_chain",
        "French Chain",
        _is_french_chain,
        "Kingside attack with f4-f5; pressure the base on e6.",
        "Break with …c5 (base of white's chain) and …f6 (head of chain).",
    ),
    Structure(
        "stonewall",
        "Stonewall",
        _is_stonewall,
        "Knight outpost on e5, kingside attack; concede e4/e5 squares.",
        "Knight outpost on e4, kingside attack; watch the bad bishop.",
    ),
    Structure(
        "hedgehog",
        "Hedgehog",
        _is_hedgehog,
        "Prevent …b5 and …d5; slow space advantage with Re1, Bd2, Qe2.",
        "Spring with …b5 or …d5 once pieces are coordinated; …Nh5/…g6 kingside play.",
    ),
    Structure(
        "kid_chain",
        "King's Indian Chain",
        _is_kid_chain,
        "Queenside expansion c5 and b4-b5; trade dark-square bishop.",
        "Kingside attack with …f5-…f4-…g5-…g4; close the queenside.",
    ),
    Structure(
        "benoni",
        "Benoni",
        _is_benoni,
        "Central break with e4-e5; pressure on d6; minor-piece coordination.",
        "Queenside expansion with …b5; knight to e5; …f5 break if safe.",
    ),
    Structure(
        "closed_sicilian",
        "Closed Sicilian",
        _is_closed_sicilian,
        "Slow kingside attack with f4, g4, Nf3-h4-f5.",
        "Queenside expansion with …Rb8, …a6, …b5.",
    ),
    Structure(
        "slav_symmetric",
        "Slav (symmetric)",
        _is_slav_symmetric,
        "Minority attack b4-b5 or central break with e4.",
        "Solid setup; …dxc4 followed by …b5 break or …c5 lever.",
    ),
]


def classify(board: chess.Board) -> Structure | None:
    for s in _STRUCTURES:
        try:
            if s.match(board):
                return s
        except Exception:
            continue
    return None


def classify_fen(fen: str) -> Structure | None:
    return classify(chess.Board(fen))
