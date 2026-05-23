"""Robust multipv analysis with cache.

Strategy:
1. Try `engine.analyse(board, Limit(depth=D), multipv=N)`. Modern python-chess
   returns a list of N InfoDicts. If we get back a single dict (older versions)
   or fewer entries than expected and there are >=N legal moves, fall back.
2. Streaming fallback uses `engine.analysis(...)` and waits until all N lines
   reach the target depth.
"""
from __future__ import annotations

from datetime import datetime, timezone

import chess
import chess.engine

from chess_analyzer.engine.cache import AnalysisCache
from chess_analyzer.models import EngineLine, PositionAnalysis


def _score_to_cp(score: chess.engine.PovScore) -> tuple[int | None, int | None]:
    """Return (cp_white_pov, mate_white_pov)."""
    white = score.white()
    if white.is_mate():
        return None, white.mate()
    cp = white.score()
    return cp, None


def _info_to_line(info: chess.engine.InfoDict, board: chess.Board) -> EngineLine:
    multipv = int(info.get("multipv", 1))
    depth = int(info.get("depth", 0))
    score = info.get("score")
    cp: int | None = None
    mate: int | None = None
    if score is not None:
        cp, mate = _score_to_cp(score)
    pv_moves = info.get("pv", []) or []
    pv_uci = [m.uci() for m in pv_moves]
    return EngineLine(
        multipv=multipv,
        depth=depth,
        score_cp=cp,
        score_mate=mate,
        pv=pv_uci,
    )


def _analyse_via_analyse(
    engine: chess.engine.SimpleEngine, board: chess.Board, depth: int, multipv: int
) -> list[EngineLine] | None:
    """Try the simple `analyse(..., multipv=N)` path. Returns None if it doesn't
    appear to honor multipv."""
    legal = board.legal_moves.count()
    expected = min(multipv, legal)
    try:
        result = engine.analyse(
            board, chess.engine.Limit(depth=depth), multipv=multipv
        )
    except Exception:
        return None
    if isinstance(result, dict):
        # multipv ignored — single dict back. Treat as failure for >1 case.
        if multipv == 1:
            return [_info_to_line(result, board)]
        return None
    if not isinstance(result, list):
        return None
    if len(result) < expected:
        return None
    return [_info_to_line(d, board) for d in result]


def _analyse_via_stream(
    engine: chess.engine.SimpleEngine, board: chess.Board, depth: int, multipv: int
) -> list[EngineLine]:
    """Streaming fallback. Wait until every multipv line reaches `depth`."""
    legal = board.legal_moves.count()
    expected = min(multipv, legal)
    latest: dict[int, chess.engine.InfoDict] = {}
    with engine.analysis(
        board, chess.engine.Limit(depth=depth), multipv=multipv
    ) as analysis:
        for info in analysis:
            mp = info.get("multipv")
            if mp is None:
                continue
            latest[int(mp)] = info
            if len(latest) >= expected and all(
                int(latest[i].get("depth", 0)) >= depth
                for i in latest
            ):
                break
    return [_info_to_line(latest[i], board) for i in sorted(latest)]


def analyse_multipv(
    engine: chess.engine.SimpleEngine,
    cache: AnalysisCache | None,
    fen: str,
    *,
    depth: int,
    multipv: int,
) -> PositionAnalysis:
    """Direct engine-handle version. Caller is responsible for engine ownership."""
    if cache is not None:
        hit = cache.get(fen, depth=depth, multipv=multipv)
        if hit is not None:
            return hit
    board = chess.Board(fen)
    lines = _analyse_via_analyse(engine, board, depth, multipv)
    if lines is None:
        lines = _analyse_via_stream(engine, board, depth, multipv)
    sf_version = engine.id.get("name", "unknown")
    pa = PositionAnalysis(
        fen=fen,
        depth=depth,
        multipv=multipv,
        lines=lines,
        sf_version=sf_version,
        nnue_net=None,
        computed_at=datetime.now(timezone.utc),
    )
    if cache is not None:
        cache.put(pa)
    return pa
