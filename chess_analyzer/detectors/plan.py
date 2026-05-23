"""§4C Plan Coherence Detector.

In quiet middlegame positions, is the player following a coherent plan or just
shuffling pieces?

Indicators flagged for a sliding 5-move window (counting only the user's moves):
  - repeat_piece_moves : same piece moves 2+ times in the window without
      capture/check/threat
  - no_pawn_break      : no pawn break attempted in 8+ consecutive user moves
      while in a structure that has a known break
  - slow_eval_decay    : stm-POV eval drifts down 30+ cp over the window with
      no tactical reason (no big shallow eval jumps)

A drift error is emitted at the START of the window if at least two indicators
fire (or if eval_drift exceeds 80 cp alone).

Engine work: this detector only READS the cache — it relies on the Pruning
detector having populated shallow evals at every "my move" position. If a
shallow eval is missing for some moves we use Lichess-server eval as fallback,
otherwise we skip the window.
"""
from __future__ import annotations

import chess
import pandas as pd

from chess_analyzer.detectors._common import (
    context_from_row,
    cp_white_to_stm,
    make_error_id,
)
from chess_analyzer.engine.cache import AnalysisCache
from chess_analyzer.features import pawn_structure
from chess_analyzer.features.threats import is_threat
from chess_analyzer.models import PlanDriftError

WINDOW_MY_MOVES = 5
NO_BREAK_WINDOW_MY_MOVES = 8
EVAL_DECAY_THRESHOLD_CP = 30
HARD_EVAL_DECAY_CP = 80
SHALLOW_DEPTH_FOR_FALLBACK = 12  # only used to read existing cache; never writes


def _eval_stm_from_cache(
    cache: AnalysisCache, fen: str, stm_is_white: bool, depths_try: tuple[int, ...]
) -> int | None:
    for d in depths_try:
        pa = cache.get(fen, depth=d, multipv=1)
        if pa is None or not pa.lines or pa.lines[0].score_cp is None:
            continue
        return cp_white_to_stm(pa.lines[0].score_cp, stm_is_white)
    return None


def _pawn_break_for(structure_key: str, color: str) -> set[str] | None:
    """Conventional pawn break SAN-prefixes per structure+color. Used to detect
    whether a break was attempted in the window."""
    table: dict[tuple[str, str], set[str]] = {
        ("iqp", "white"): {"d5"},
        ("iqp", "black"): set(),  # blockade, not break
        ("carlsbad", "white"): {"b4", "b5"},
        ("carlsbad", "black"): {"f5"},
        ("maroczy_bind", "white"): set(),
        ("maroczy_bind", "black"): {"b5", "d5"},
        ("boleslavsky_hole", "white"): set(),
        ("boleslavsky_hole", "black"): {"b5", "d5", "f5"},
        ("french_chain", "white"): {"f5"},
        ("french_chain", "black"): {"c5", "f6"},
        ("stonewall", "white"): set(),
        ("stonewall", "black"): set(),
        ("hedgehog", "white"): set(),
        ("hedgehog", "black"): {"b5", "d5"},
        ("kid_chain", "white"): {"c5", "b5"},
        ("kid_chain", "black"): {"f5", "f4", "g5"},
        ("benoni", "white"): {"e5"},
        ("benoni", "black"): {"b5", "f5"},
        ("closed_sicilian", "white"): {"f5"},
        ("closed_sicilian", "black"): {"b5"},
        ("slav_symmetric", "white"): {"b5", "e4"},
        ("slav_symmetric", "black"): {"c5", "b5"},
    }
    return table.get((structure_key, color))


def _looks_quiet(san: str) -> bool:
    return ("x" not in san) and ("+" not in san) and ("#" not in san)


def detect_plan_drift_errors(
    df: pd.DataFrame,
    cache: AnalysisCache,
) -> list[PlanDriftError]:
    out: list[PlanDriftError] = []

    for game_id, gdf in df.groupby("game_id", sort=False):
        gdf = gdf.sort_values("ply").reset_index(drop=True)
        mine = gdf[gdf["is_mine"]].reset_index(drop=True)
        if len(mine) < WINDOW_MY_MOVES:
            continue

        # Pre-compute stm-POV evals at each user move.
        stm_evals: list[int | None] = []
        structures: list[str | None] = []
        for _, row in mine.iterrows():
            stm_is_white = row["side"] == "white"
            ev = _eval_stm_from_cache(
                cache, row["fen_before"], stm_is_white, depths_try=(18, 14, 12)
            )
            if ev is None and pd.notna(row.get("lichess_eval_cp")):
                ev = cp_white_to_stm(int(row["lichess_eval_cp"]), stm_is_white)
            stm_evals.append(ev)
            struct = pawn_structure.classify_fen(row["fen_before"])
            structures.append(struct.key if struct else None)

        # Sliding window over user-move indices.
        for start in range(len(mine) - WINDOW_MY_MOVES + 1):
            window = mine.iloc[start : start + WINDOW_MY_MOVES]
            row0 = window.iloc[0]
            if row0["phase"] != "middlegame":
                continue
            struct_key = structures[start]
            if struct_key is None:
                continue
            color = row0["side"]

            indicators: list[str] = []

            # 1) repeat piece moves (quiet)
            piece_origins: dict[int, int] = {}
            for _, mrow in window.iterrows():
                if not _looks_quiet(mrow["san"]):
                    piece_origins.clear()
                    continue
                move = chess.Move.from_uci(mrow["uci"])
                # Group by destination, since we don't have piece-id continuity
                # cheaply. Same-piece shuffling between two squares produces the
                # same origin-after-prev-destination chain.
                piece_origins[move.from_square] = (
                    piece_origins.get(move.from_square, 0) + 1
                )
            if any(v >= 2 for v in piece_origins.values()):
                indicators.append("repeat_piece_moves")

            # 2) slow eval decay
            window_evals = stm_evals[start : start + WINDOW_MY_MOVES]
            if all(v is not None for v in window_evals):
                first, last = window_evals[0], window_evals[-1]
                drop = (first or 0) - (last or 0)
                jumps = [
                    abs((window_evals[i + 1] or 0) - (window_evals[i] or 0))
                    for i in range(len(window_evals) - 1)
                ]
                if drop >= EVAL_DECAY_THRESHOLD_CP and max(jumps) < HARD_EVAL_DECAY_CP:
                    indicators.append("slow_eval_decay")
                # Hard-only path: a big drop alone is enough.
                hard_drop = drop >= HARD_EVAL_DECAY_CP
            else:
                hard_drop = False

            # 3) no pawn break attempted in extended window
            breaks = _pawn_break_for(struct_key, color)
            if breaks:
                ext_end = min(start + NO_BREAK_WINDOW_MY_MOVES, len(mine))
                ext = mine.iloc[start:ext_end]
                attempted = False
                for _, mrow in ext.iterrows():
                    if any(mrow["san"].startswith(b) for b in breaks):
                        attempted = True
                        break
                if not attempted and (ext_end - start) >= NO_BREAK_WINDOW_MY_MOVES:
                    indicators.append("no_pawn_break")

            if not indicators:
                continue
            if not (len(indicators) >= 2 or hard_drop):
                continue

            eval_drift = 0
            if all(v is not None for v in window_evals):
                eval_drift = -((window_evals[0] or 0) - (window_evals[-1] or 0))

            struct = pawn_structure.classify_fen(row0["fen_before"])
            book_plan = (
                pawn_structure.plan_for(struct, color) if struct is not None else ""
            )
            what_i_did = " · ".join(window["san"].tolist())

            out.append(
                PlanDriftError(
                    error_id=make_error_id("plan", row0["game_id"], int(row0["ply"])),
                    ctx=context_from_row(row0),
                    structure=struct_key,
                    drift_window_plies=WINDOW_MY_MOVES * 2,
                    eval_drift_cp=eval_drift,
                    indicators=indicators,
                    book_plan=book_plan,
                    what_i_did=what_i_did,
                )
            )
    return out
