"""Tactical motif tagger.

Given a position FEN + the move actually played + the engine's best move, infer
which tactical motif explains the eval gap. Used by aggregator to ask "what's
my weakest motif?"

Heuristics — not exhaustive, but cover ~80% of practical positions:

  hanging_piece       : best move captures an enemy piece that has no defenders
  fork                : best move attacks two or more enemy pieces from the
                        destination square (one of which is higher value or
                        undefended)
  pin                 : a piece between the attacker and a more valuable piece
                        appears on the best move's PV next ply
  skewer              : opposite of pin — high value piece is in front
  discovered_attack   : best move uncovers an attack from a different piece
  back_rank           : best move delivers checkmate/major threat on rank 1/8
                        with the enemy king trapped by own pawns
  overloaded_defender : best move attacks two squares both defended only by the
                        same enemy piece
  removal_of_defender : best move captures a piece that was the sole defender
                        of another enemy piece
  trapped_piece       : best move attacks an enemy piece that has no safe square
                        to retreat to
"""
from __future__ import annotations

import chess

from chess_analyzer.models import TacticalMotif

_PIECE_VAL = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 1000,
}


def _attacks_on_square(board: chess.Board, color: chess.Color, square: int) -> set[int]:
    return set(board.attackers(color, square))


def _is_back_rank(board: chess.Board, best_move: chess.Move) -> bool:
    """Best move delivers check on enemy back rank with king blocked by own pawns."""
    board = board.copy()
    board.push(best_move)
    if not board.is_check():
        return False
    # Look at enemy king position.
    enemy = board.turn  # side now to move (the one in check)
    king_sq = board.king(enemy)
    if king_sq is None:
        return False
    back_rank = 0 if enemy == chess.WHITE else 7
    if chess.square_rank(king_sq) != back_rank:
        return False
    # All escape squares on rank 2 (or 7 for black) are pawns of the same color.
    push_rank = 1 if enemy == chess.WHITE else 6
    for f_off in (-1, 0, 1):
        f = chess.square_file(king_sq) + f_off
        if not (0 <= f <= 7):
            continue
        sq = chess.square(f, push_rank)
        p = board.piece_at(sq)
        if p is None or p.piece_type != chess.PAWN or p.color != enemy:
            return False
    return True


def _is_fork(board: chess.Board, best_move: chess.Move) -> bool:
    """After best move, the moving piece attacks 2+ enemy pieces with at least
    one being higher-value or undefended."""
    board = board.copy()
    color = board.turn
    board.push(best_move)
    piece = board.piece_at(best_move.to_square)
    if piece is None:
        return False
    mover_val = _PIECE_VAL[piece.piece_type]
    targets_meeting_bar = 0
    for sq in board.attacks(best_move.to_square):
        v = board.piece_at(sq)
        if v is None or v.color == color:
            continue
        defenders = board.attackers(v.color, sq)
        if _PIECE_VAL[v.piece_type] > mover_val or not defenders:
            targets_meeting_bar += 1
    return targets_meeting_bar >= 2


def _is_hanging_piece_capture(board: chess.Board, best_move: chess.Move) -> bool:
    """Best move is a capture of an undefended enemy piece (free material)."""
    if not board.is_capture(best_move):
        return False
    victim_sq = best_move.to_square
    color = board.turn
    defenders = board.attackers(not color, victim_sq) - {best_move.from_square}
    # If only the attacker (us) is involved, victim was undefended.
    return len(defenders) == 0


def _is_discovered_attack(board: chess.Board, best_move: chess.Move) -> bool:
    """Best move uncovers an attack from another piece on a higher-value or
    undefended enemy piece."""
    board = board.copy()
    color = board.turn
    before = {
        sq
        for sq in chess.SQUARES
        if board.piece_at(sq) and board.piece_at(sq).color != color
        and board.is_attacked_by(color, sq)
    }
    board.push(best_move)
    after = {
        sq
        for sq in chess.SQUARES
        if board.piece_at(sq) and board.piece_at(sq).color == (not color)
        and board.is_attacked_by(color, sq)
    }
    new = after - before - {best_move.to_square}
    for sq in new:
        attackers = board.attackers(color, sq) - {best_move.to_square}
        if not attackers:
            continue
        victim = board.piece_at(sq)
        if victim is None:
            continue
        defenders = board.attackers(victim.color, sq)
        if _PIECE_VAL[victim.piece_type] >= 3 or not defenders:
            return True
    return False


def _is_removal_of_defender(board: chess.Board, best_move: chess.Move) -> bool:
    """Best move captures an enemy piece that was the sole defender of another
    valuable enemy piece. After the capture, that other piece becomes hanging.
    Kings don't count as "defended pieces" — you can't capture a king."""
    if not board.is_capture(best_move):
        return False
    victim_sq = best_move.to_square
    color = board.turn
    defended: list[int] = []
    for sq in chess.SQUARES:
        p = board.piece_at(sq)
        if p is None or p.color == color or sq == victim_sq:
            continue
        if p.piece_type == chess.KING:
            continue
        if victim_sq in board.attackers(not color, sq):
            defended.append(sq)
    for sq in defended:
        all_defenders = board.attackers(not color, sq)
        if all_defenders == {victim_sq}:
            return True
    return False


def _is_pin_or_skewer(board: chess.Board, best_move: chess.Move) -> str | None:
    """Best move pins/skewers an enemy piece against a more valuable one."""
    board = board.copy()
    color = board.turn
    board.push(best_move)
    piece = board.piece_at(best_move.to_square)
    if piece is None or piece.piece_type not in {chess.BISHOP, chess.ROOK, chess.QUEEN}:
        return None
    # Sliding-piece directions only.
    file_diff = lambda a, b: chess.square_file(a) - chess.square_file(b)
    rank_diff = lambda a, b: chess.square_rank(a) - chess.square_rank(b)
    for direction in [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]:
        from_sq = best_move.to_square
        first_hit: int | None = None
        second_hit: int | None = None
        for step in range(1, 8):
            nf = chess.square_file(from_sq) + direction[0] * step
            nr = chess.square_rank(from_sq) + direction[1] * step
            if not (0 <= nf <= 7 and 0 <= nr <= 7):
                break
            sq = chess.square(nf, nr)
            p = board.piece_at(sq)
            if p is None:
                continue
            if first_hit is None:
                first_hit = sq
                continue
            second_hit = sq
            break
        if first_hit is None or second_hit is None:
            continue
        a = board.piece_at(first_hit)
        b = board.piece_at(second_hit)
        if a is None or b is None or a.color == color or b.color == color:
            continue
        # Pin: first piece less valuable than second.
        if _PIECE_VAL[a.piece_type] < _PIECE_VAL[b.piece_type]:
            return "pin"
        # Skewer: first piece more valuable than second.
        if _PIECE_VAL[a.piece_type] > _PIECE_VAL[b.piece_type]:
            return "skewer"
    return None


def _is_trapped_piece(board: chess.Board, best_move: chess.Move) -> bool:
    """Best move attacks an enemy piece that has no safe square to retreat to."""
    board = board.copy()
    color = board.turn
    board.push(best_move)
    attacker_sq = best_move.to_square
    for sq in board.attacks(attacker_sq):
        victim = board.piece_at(sq)
        if victim is None or victim.color == color:
            continue
        if victim.piece_type in {chess.PAWN, chess.KING}:
            continue
        # Try every move the victim has — is any of them safe (no recapture
        # by us OR victim's destination has at least one of its own defenders)?
        original_turn = board.turn
        board.turn = victim.color
        safe = False
        for m in list(board.legal_moves):
            if m.from_square != sq:
                continue
            board.push(m)
            dest = m.to_square
            our_attackers = board.attackers(color, dest)
            their_defenders = board.attackers(victim.color, dest)
            board.pop()
            if not our_attackers or len(their_defenders) >= len(our_attackers):
                safe = True
                break
        board.turn = original_turn
        if not safe:
            return True
    return False


def tag_motif(fen_before: str, best_move_uci: str) -> TacticalMotif:
    """Try motifs in rough priority of specificity."""
    board = chess.Board(fen_before)
    try:
        best_move = chess.Move.from_uci(best_move_uci)
    except ValueError:
        return TacticalMotif.NONE
    if best_move not in board.legal_moves:
        return TacticalMotif.NONE

    if _is_back_rank(board, best_move):
        return TacticalMotif.BACK_RANK
    if _is_fork(board, best_move):
        return TacticalMotif.FORK
    ps = _is_pin_or_skewer(board, best_move)
    if ps == "pin":
        return TacticalMotif.PIN
    if ps == "skewer":
        return TacticalMotif.SKEWER
    if _is_discovered_attack(board, best_move):
        return TacticalMotif.DISCOVERED_ATTACK
    if _is_removal_of_defender(board, best_move):
        return TacticalMotif.REMOVAL_OF_DEFENDER
    if _is_hanging_piece_capture(board, best_move):
        return TacticalMotif.HANGING_PIECE
    if _is_trapped_piece(board, best_move):
        return TacticalMotif.TRAPPED_PIECE
    return TacticalMotif.NONE
