"""Evaluate a specific candidate move across multiple depths.

Used by the Horizon detector (§4B): we want to know how the eval of MY move
changes between depth 5/10/15/20. Anything that drops by >1.0 pawns from
shallow to deep is a horizon error.

Implementation: search the position with `searchmoves=[played]` so Stockfish
focuses on that move's subtree, then read the score at the requested depth.
"""
from __future__ import annotations

import chess
import chess.engine

from datetime import datetime, timezone

from chess_analyzer.engine.cache import AnalysisCache
from chess_analyzer.engine.multipv import _score_to_cp
from chess_analyzer.models import EngineLine, PositionAnalysis

_DEFAULT_DEPTHS = (5, 10, 15, 20)


def eval_by_depth(
    engine: chess.engine.SimpleEngine,
    cache: AnalysisCache | None,
    fen_before: str,
    move_uci: str,
    *,
    depths: tuple[int, ...] = _DEFAULT_DEPTHS,
) -> dict[int, tuple[int | None, int | None]]:
    """Return {depth: (cp_white, mate_white)} for `move_uci` from `fen_before`.

    We push the move and search at each depth. Both channels are surfaced so the
    caller can saturate mate scores correctly.
    """
    board = chess.Board(fen_before)
    move = chess.Move.from_uci(move_uci)
    if move not in board.legal_moves:
        raise ValueError(f"Illegal move {move_uci} from {fen_before}")
    board.push(move)
    fen_after = board.fen()
    sf_version = engine.id.get("name", "unknown")

    out: dict[int, tuple[int | None, int | None]] = {}
    for d in sorted(depths):
        cached = cache.get(fen_after, depth=d, multipv=1) if cache else None
        if cached is not None and cached.lines:
            line = cached.lines[0]
            out[d] = (line.score_cp, line.score_mate)
            continue

        info = engine.analyse(board, chess.engine.Limit(depth=d))
        if isinstance(info, list):
            info = info[0]
        score = info.get("score")
        if score is None:
            out[d] = (None, None)
            continue
        cp, mate = _score_to_cp(score)
        out[d] = (cp, mate)

        if cache is not None:
            cache.put(
                PositionAnalysis(
                    fen=fen_after,
                    depth=d,
                    multipv=1,
                    lines=[
                        EngineLine(
                            multipv=1,
                            depth=d,
                            score_cp=cp,
                            score_mate=mate,
                            pv=[],
                        )
                    ],
                    sf_version=sf_version,
                    nnue_net=None,
                    computed_at=datetime.now(timezone.utc),
                )
            )
    return out
