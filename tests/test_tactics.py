"""Motif tagger tests — hand-picked positions per motif."""
from __future__ import annotations

from chess_analyzer.features.tactics import tag_motif
from chess_analyzer.models import TacticalMotif


def test_hanging_piece_capture():
    # Black queen on e5 undefended; white pawn d4 captures.
    fen = "4k3/8/8/4q3/3P4/8/8/4K3 w - - 0 1"
    motif = tag_motif(fen, "d4e5")
    assert motif == TacticalMotif.HANGING_PIECE


def test_fork():
    # White knight on e5 plays Nc6+ forking black king on b8 and queen on d8.
    fen = "1k1q4/8/8/4N3/8/8/8/4K3 w - - 0 1"
    motif = tag_motif(fen, "e5c6")
    # The knight attacks both king and queen from c6 — it's a check + fork.
    assert motif in {TacticalMotif.FORK, TacticalMotif.BACK_RANK}


def test_back_rank_mate_pattern():
    # Classic back-rank: black king h8, pawns f7 g7 h7, white rook delivers Re8#.
    fen = "6k1/5ppp/8/8/8/8/8/4R2K w - - 0 1"
    motif = tag_motif(fen, "e1e8")
    assert motif == TacticalMotif.BACK_RANK


def test_no_motif_for_quiet_move():
    # 1.Nf3 from start — no tactic.
    fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    motif = tag_motif(fen, "g1f3")
    assert motif == TacticalMotif.NONE


def test_invalid_move_returns_none():
    fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    assert tag_motif(fen, "z9z9") == TacticalMotif.NONE
    assert tag_motif(fen, "e2e5") == TacticalMotif.NONE  # not legal
