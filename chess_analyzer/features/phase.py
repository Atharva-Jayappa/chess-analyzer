"""Phase classifier with monotonic state machine and ECO-aware opening detection.

Transitions are one-way: opening → middlegame → endgame. Once we leave a phase we
do not return. Each move also carries a `in_transition_zone` flag for the +/-2 ply
window around a phase change.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from importlib.resources import files
from typing import Iterable

import chess

from chess_analyzer.models import Phase

# Material values for non-pawn pieces.
_PIECE_VAL = {chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}

# Endgame thresholds.
_ENDGAME_NONPAWN_PER_SIDE = 13
_ENDGAME_TOTAL_NONPAWN_QUEENLESS = 20
_ENDGAME_PIECE_COUNT_NONKING = 6

# Opening exit thresholds.
_OPENING_HARD_PLY_CAP = 24
_OPENING_OUT_OF_BOOK_STREAK = 2
_DEVELOPED_MINORS_THRESHOLD = 3

_HOME_RANK_MINORS = {
    chess.WHITE: {chess.B1, chess.G1, chess.C1, chess.F1},
    chess.BLACK: {chess.B8, chess.G8, chess.C8, chess.F8},
}


@dataclass
class _BookEntry:
    eco: str
    name: str
    moves: tuple[str, ...]  # SAN sequence


class EcoBook:
    """In-memory ECO opening lookup. Match by longest SAN prefix."""

    def __init__(self, entries: list[_BookEntry]) -> None:
        self._entries = entries
        self._by_prefix: dict[tuple[str, ...], _BookEntry] = {
            e.moves: e for e in entries
        }
        self._max_depth = max((len(e.moves) for e in entries), default=0)
        self._prefix_set: set[tuple[str, ...]] = set()
        for e in entries:
            for i in range(1, len(e.moves) + 1):
                self._prefix_set.add(e.moves[:i])

    @classmethod
    def load_default(cls) -> "EcoBook":
        data = files("chess_analyzer.data").joinpath("eco.tsv").read_text(encoding="utf-8")
        entries: list[_BookEntry] = []
        reader = csv.DictReader(data.splitlines(), delimiter="\t")
        for row in reader:
            pgn = row["pgn"]
            sans = _strip_move_numbers(pgn)
            if not sans:
                continue
            entries.append(_BookEntry(eco=row["eco"], name=row["name"], moves=tuple(sans)))
        return cls(entries)

    def is_book_prefix(self, sans: tuple[str, ...]) -> bool:
        if len(sans) > self._max_depth:
            return False
        return sans in self._prefix_set

    def longest_match(self, sans: tuple[str, ...]) -> _BookEntry | None:
        for i in range(min(len(sans), self._max_depth), 0, -1):
            entry = self._by_prefix.get(sans[:i])
            if entry is not None:
                return entry
        return None


def _strip_move_numbers(pgn_movetext: str) -> list[str]:
    """Convert '1. e4 e5 2. Nf3 Nc6' -> ['e4','e5','Nf3','Nc6']."""
    tokens = pgn_movetext.replace(".", " ").replace("...", " ").split()
    out: list[str] = []
    for tok in tokens:
        if tok.isdigit() or not tok:
            continue
        out.append(tok)
    return out


@dataclass
class _ClassifierState:
    phase: Phase = "opening"
    out_of_book_streak: int = 0
    last_book_san_count: int = 0
    queens_off: bool = False
    central_pawn_resolved: bool = False
    phase_change_ply: int | None = None  # ply at which we LAST changed phase


_CENTER_SQUARES = {chess.D4, chess.D5, chess.E4, chess.E5}


def _nonpawn_material(board: chess.Board, color: chess.Color) -> int:
    total = 0
    for pt, v in _PIECE_VAL.items():
        total += v * len(board.pieces(pt, color))
    return total


def _developed_minors(board: chess.Board, color: chess.Color) -> int:
    home = _HOME_RANK_MINORS[color]
    moved = 0
    for sq in home:
        piece = board.piece_at(sq)
        if piece is None or piece.color != color:
            moved += 1
    return moved


def _is_endgame(board: chess.Board) -> bool:
    w = _nonpawn_material(board, chess.WHITE)
    b = _nonpawn_material(board, chess.BLACK)
    if w <= _ENDGAME_NONPAWN_PER_SIDE and b <= _ENDGAME_NONPAWN_PER_SIDE:
        return True
    queens = len(board.pieces(chess.QUEEN, chess.WHITE)) + len(
        board.pieces(chess.QUEEN, chess.BLACK)
    )
    if queens == 0 and (w + b) <= _ENDGAME_TOTAL_NONPAWN_QUEENLESS:
        return True
    nonking = sum(
        len(board.pieces(pt, c))
        for pt in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
        for c in (chess.WHITE, chess.BLACK)
    )
    if nonking <= _ENDGAME_PIECE_COUNT_NONKING:
        return True
    only_minors = (
        len(board.pieces(chess.ROOK, chess.WHITE)) == 0
        and len(board.pieces(chess.ROOK, chess.BLACK)) == 0
        and queens == 0
    )
    return only_minors


def _exit_opening(
    *,
    board_after: chess.Board,
    ply: int,
    state: _ClassifierState,
    in_book: bool,
) -> bool:
    if ply >= _OPENING_HARD_PLY_CAP:
        return True
    if not in_book:
        state.out_of_book_streak += 1
        if state.out_of_book_streak >= _OPENING_OUT_OF_BOOK_STREAK:
            return True
    else:
        state.out_of_book_streak = 0
    # Both sides castled or kings have moved (rough proxy via castling rights).
    w_can_castle = board_after.has_castling_rights(chess.WHITE)
    b_can_castle = board_after.has_castling_rights(chess.BLACK)
    if not w_can_castle and not b_can_castle:
        return True
    # Both sides have developed >= threshold minors.
    if (
        _developed_minors(board_after, chess.WHITE) >= _DEVELOPED_MINORS_THRESHOLD
        and _developed_minors(board_after, chess.BLACK) >= _DEVELOPED_MINORS_THRESHOLD
    ):
        return True
    if state.queens_off:
        return True
    if state.central_pawn_resolved:
        return True
    return False


def classify_game(
    sans: list[str],
    *,
    book: EcoBook | None = None,
    transition_zone_radius: int = 2,
) -> list[Phase]:
    """Classify each ply's phase. Returns one Phase per move in `sans`.

    Monotonic: once a phase advances, it never reverts.
    """
    if book is None:
        book = EcoBook.load_default()

    board = chess.Board()
    state = _ClassifierState()
    phases: list[Phase] = []
    san_history: list[str] = []
    phase_change_plies: list[int] = []

    for i, san in enumerate(sans):
        ply = i + 1
        try:
            move = board.parse_san(san)
        except (ValueError, chess.IllegalMoveError):
            # Defensive: stop classifying but pad remaining as last phase.
            phases.extend([state.phase] * (len(sans) - len(phases)))
            return phases[: len(sans)]

        # Side-effects we need BEFORE pushing.
        moving_piece = board.piece_at(move.from_square)
        captured = board.piece_at(move.to_square)

        # Detect a central pawn capture (any pawn capture on d4/d5/e4/e5).
        if (
            moving_piece is not None
            and moving_piece.piece_type == chess.PAWN
            and move.to_square in _CENTER_SQUARES
            and captured is not None
        ):
            state.central_pawn_resolved = True

        board.push(move)
        san_history.append(san)

        # Update queens_off after push.
        if (
            len(board.pieces(chess.QUEEN, chess.WHITE))
            + len(board.pieces(chess.QUEEN, chess.BLACK))
            == 0
        ):
            state.queens_off = True

        # Phase transitions.
        new_phase = state.phase
        if state.phase == "opening":
            in_book = book.is_book_prefix(tuple(san_history))
            if in_book:
                state.last_book_san_count = len(san_history)
            if _exit_opening(
                board_after=board, ply=ply, state=state, in_book=in_book
            ):
                new_phase = "middlegame"
        if state.phase != "endgame" and _is_endgame(board):
            new_phase = "endgame"

        if new_phase != state.phase:
            state.phase = new_phase
            phase_change_plies.append(ply)
        phases.append(state.phase)

    # Mark transition zones in a second pass (not returned here; caller can request).
    _ = transition_zone_radius  # consumed by `transition_zone_mask`
    return phases


def transition_zone_mask(
    phases: list[Phase], radius: int = 2
) -> list[bool]:
    """Return a bool per ply: True if within `radius` of a phase change."""
    mask = [False] * len(phases)
    changes = [
        i for i in range(1, len(phases)) if phases[i] != phases[i - 1]
    ]
    for c in changes:
        for j in range(max(0, c - radius), min(len(phases), c + radius + 1)):
            mask[j] = True
    return mask


def book_flags(
    sans: Iterable[str], book: EcoBook | None = None
) -> tuple[list[bool], str | None, str | None]:
    """Return (per-move is_book flags, eco, opening_name) using longest-prefix match."""
    if book is None:
        book = EcoBook.load_default()
    sans = list(sans)
    flags = [False] * len(sans)
    longest = book.longest_match(tuple(sans))
    if longest is None:
        return flags, None, None
    for i in range(len(longest.moves)):
        if i < len(flags):
            flags[i] = True
    return flags, longest.eco, longest.name
