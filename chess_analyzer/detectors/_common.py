"""Helpers shared by detectors."""
from __future__ import annotations

import hashlib

import chess
import pandas as pd

from chess_analyzer.features import pawn_structure
from chess_analyzer.models import Color, PositionContext, TacticalMotif


def make_error_id(detector: str, game_id: str, ply: int) -> str:
    raw = f"{detector}|{game_id}|{ply}"
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def cp_white_to_stm(cp_white: int | None, stm_is_white: bool) -> int | None:
    """Flip white-POV centipawns to side-to-move POV."""
    if cp_white is None:
        return None
    return cp_white if stm_is_white else -cp_white


def context_from_row(row: pd.Series) -> PositionContext:
    struct = pawn_structure.classify_fen(str(row["fen_before"]))
    return PositionContext(
        game_id=str(row["game_id"]),
        ply=int(row["ply"]),
        move_number=int(row["move_number"]),
        side=Color(row["side"]),
        fen_before=str(row["fen_before"]),
        my_move_uci=str(row["uci"]),
        my_move_san=str(row["san"]),
        phase=str(row["phase"]),
        clock_sec=float(row["clock_sec"]) if pd.notna(row["clock_sec"]) else None,
        structure=struct.key if struct else None,
        motif=TacticalMotif.NONE,  # filled by features/tactics later
    )


def is_only_legal_move(fen: str) -> bool:
    board = chess.Board(fen)
    legal = list(board.legal_moves)
    return len(legal) <= 1
