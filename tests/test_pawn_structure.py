"""Pawn structure classifier tests."""
from __future__ import annotations

import chess

from chess_analyzer.features.pawn_structure import classify_fen


def test_iqp_classified():
    # White has IQP on d4 after a Tarrasch-like trade.
    fen = "r1bqkbnr/pp3ppp/2n1p3/8/3P4/2N5/PP3PPP/R1BQKBNR w KQkq - 0 1"
    s = classify_fen(fen)
    assert s is not None
    assert s.key == "iqp"


def test_carlsbad_classified():
    # White pawns c3, d4, e3 vs Black pawns c6, d5, e6 (post-cxd5/exd5 Exchange QGD).
    fen = "r1bqkb1r/pp3ppp/2p1pn2/3p4/3P4/2P1PN2/PP3PPP/R1BQKB1R w KQkq - 0 1"
    s = classify_fen(fen)
    assert s is not None
    assert s.key == "carlsbad"


def test_starting_position_unclassified():
    s = classify_fen(chess.STARTING_FEN)
    assert s is None


def test_kid_chain_classified():
    fen = "rnbqkb1r/ppp2pp1/3p1n1p/3Pp3/4P3/2N5/PPP2PPP/R1BQKBNR w KQkq - 0 1"
    s = classify_fen(fen)
    assert s is not None
    assert s.key == "kid_chain"
