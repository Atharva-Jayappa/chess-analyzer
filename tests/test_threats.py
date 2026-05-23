"""Threat enumerator tests (R4 design)."""
from __future__ import annotations

import chess

from chess_analyzer.features.threats import (
    captures_checks_threats,
    is_threat,
)


def test_attack_on_higher_value_is_threat():
    # White knight on e5 with a free move to c6 attacking the black queen on d8.
    board = chess.Board("3qk3/8/8/4N3/8/8/8/4K3 w - - 0 1")
    move = chess.Move.from_uci("e5c6")  # Nc6, attacks queen
    assert is_threat(board, move)


def test_attack_on_undefended_pawn_is_threat():
    # White rook on a1, undefended black pawn on a7. Ra5 doesn't capture but
    # threatens Rxa7 next.
    board = chess.Board("4k3/p7/8/8/8/8/8/R3K3 w - - 0 1")
    move = chess.Move.from_uci("a1a5")
    assert is_threat(board, move)


def test_move_without_attack_is_not_threat():
    board = chess.Board("4k3/8/8/8/8/8/P7/4K3 w - - 0 1")
    move = chess.Move.from_uci("e1d1")  # king sidestep, no attack
    assert not is_threat(board, move)


def test_captures_and_checks_included_in_set():
    # White to move, e4-e5 attacks knight on f6 (threat); Nxd5 capture; Bb5+ check.
    board = chess.Board(
        "rnbqkb1r/ppp1pppp/5n2/3p4/4P3/2N5/PPPP1PPP/R1BQKBNR w KQkq - 0 1"
    )
    set_ = {m.uci() for m in captures_checks_threats(board)}
    # e4xd5 is a capture; e4-e5 attacks knight (threat).
    assert "e4d5" in set_
    assert "e4e5" in set_


def test_captures_checks_threats_non_empty_in_complex_position():
    # Real middlegame; just sanity check the function returns moves.
    board = chess.Board(
        "r1bq1rk1/ppp2ppp/2n2n2/2bpp3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 1"
    )
    moves = captures_checks_threats(board)
    assert len(moves) > 0
