"""Threat enumeration (R4 design).

A "threat" is a legal move whose destination either:
  - attacks an enemy piece of *higher* value than the moving piece (winning
    capture next move if defenders don't help), OR
  - attacks an *undefended* enemy piece (any free material).

Plus discovered attacks: pieces other than the mover that gain new attacks on
enemy pieces as a side effect of the move.

This is used by the Pruning detector to build the "candidate set" of moves the
human player is reasonably expected to have seen.
"""
from __future__ import annotations

import chess

_PIECE_VAL = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 1000,
}


def _attacked_enemy_squares(board: chess.Board, color: chess.Color) -> set[int]:
    """Return enemy-occupied squares attacked by any of `color`'s pieces."""
    enemy_color = not color
    out: set[int] = set()
    for sq in board.pieces(chess.PAWN, enemy_color):
        if board.is_attacked_by(color, sq):
            out.add(sq)
    for pt in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING):
        for sq in board.pieces(pt, enemy_color):
            if board.is_attacked_by(color, sq):
                out.add(sq)
    return out


def is_threat(board: chess.Board, move: chess.Move) -> bool:
    """True if `move` threatens material gain by direct attack or discovery."""
    mover_color = board.turn
    moving_piece = board.piece_at(move.from_square)
    if moving_piece is None:
        return False
    before_attacked = _attacked_enemy_squares(board, mover_color)

    board.push(move)
    try:
        piece_at_dest = board.piece_at(move.to_square)
        if piece_at_dest is None:
            return False
        mover_value = _PIECE_VAL[piece_at_dest.piece_type]
        for sq in board.attacks(move.to_square):
            victim = board.piece_at(sq)
            if victim is None or victim.color == mover_color:
                continue
            # Higher-value victim?
            if _PIECE_VAL[victim.piece_type] > mover_value:
                return True
            # Undefended victim?
            defenders = board.attackers(victim.color, sq)
            if not defenders:
                return True
        # Discovered attacks: enemy squares newly attacked by OTHER pieces.
        after_attacked = _attacked_enemy_squares(board, mover_color)
        new_attacks = after_attacked - before_attacked - {move.to_square}
        for sq in new_attacks:
            victim = board.piece_at(sq)
            if victim is None or victim.color == mover_color:
                continue
            # Attacker of this square must NOT be the mover's new square.
            attackers = board.attackers(mover_color, sq)
            if any(a != move.to_square for a in attackers):
                # The discoverer's value determines if this is a real threat:
                # any new attack on a higher-value or undefended piece counts.
                if _PIECE_VAL[victim.piece_type] >= 3 or not board.attackers(
                    victim.color, sq
                ):
                    return True
        return False
    finally:
        board.pop()


def captures_checks_threats(board: chess.Board) -> list[chess.Move]:
    """Return the union of captures, checks, and threats (R4 set)."""
    out: list[chess.Move] = []
    seen: set[chess.Move] = set()

    for m in board.legal_moves:
        is_cap = board.is_capture(m)
        is_chk = board.gives_check(m)
        if is_cap or is_chk:
            if m not in seen:
                out.append(m)
                seen.add(m)
            continue
        if is_threat(board, m):
            if m not in seen:
                out.append(m)
                seen.add(m)
    return out
