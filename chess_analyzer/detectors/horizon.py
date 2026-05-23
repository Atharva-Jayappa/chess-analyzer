"""§4B Horizon Error Detector.

Eval-by-depth ladder on my move; flag when shallow looks much better than deep.
Mate-aware (saturates mate to ±MATE_CP for comparison).
"""
from __future__ import annotations

import chess
import chess.engine
import pandas as pd
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)

from chess_analyzer.detectors._common import (
    context_from_row,
    is_only_legal_move,
    make_error_id,
)
from chess_analyzer.engine.cache import AnalysisCache
from chess_analyzer.engine.multidepth import eval_by_depth
from chess_analyzer.engine.multipv import analyse_multipv
from chess_analyzer.engine.pool import StockfishPool
from chess_analyzer.engine.score import MATE_CP, cp_or_mate_white
from chess_analyzer.features.tactics import tag_motif
from chess_analyzer.models import EngineLine, HorizonError

DEPTHS = (5, 10, 14, 18)
HORIZON_DROP_THRESHOLD_CP = 100  # stm-POV
TRAP_TOLERANCE_CP = 50


def _saturate_white(cp: int | None, mate: int | None) -> int | None:
    return cp_or_mate_white(
        EngineLine(multipv=1, depth=0, score_cp=cp, score_mate=mate, pv=[])
    )


def _refutation_pv(
    engine: chess.engine.SimpleEngine,
    cache: AnalysisCache,
    fen_before: str,
    move_uci: str,
) -> list[str]:
    board = chess.Board(fen_before)
    move = chess.Move.from_uci(move_uci)
    if move not in board.legal_moves:
        return []
    board.push(move)
    pa = analyse_multipv(engine, cache, board.fen(), depth=DEPTHS[-1], multipv=1)
    if not pa.lines:
        return []
    return pa.lines[0].pv[:6]


def _analyze_one(
    engine: chess.engine.SimpleEngine,
    cache: AnalysisCache,
    row: pd.Series,
) -> HorizonError | None:
    fen_before = row["fen_before"]
    uci = row["uci"]
    stm_is_white = row["side"] == "white"

    raw = eval_by_depth(engine, cache, fen_before, uci, depths=DEPTHS)
    curve_w_sat: dict[int, int] = {}
    for d, (cp, mate) in raw.items():
        sat = _saturate_white(cp, mate)
        if sat is None:
            return None
        curve_w_sat[d] = sat
    curve_stm = {d: (v if stm_is_white else -v) for d, v in curve_w_sat.items()}

    depths_sorted = sorted(curve_stm)
    shallow_d, deep_d = depths_sorted[0], depths_sorted[-1]
    drop = curve_stm[shallow_d] - curve_stm[deep_d]

    # Below-threshold drop OR drop dominated by mate-flip (already saturated) is
    # flagged the same; both indicate the move's true value was hidden shallow.
    if drop < HORIZON_DROP_THRESHOLD_CP:
        return None

    threshold = curve_stm[shallow_d] - TRAP_TOLERANCE_CP
    trap_depth = deep_d
    for d in depths_sorted[1:]:
        if curve_stm[d] < threshold:
            trap_depth = d
            break

    refutation = _refutation_pv(engine, cache, fen_before, uci)
    reporting_curve = {
        d: max(-MATE_CP, min(MATE_CP, v)) for d, v in curve_stm.items()
    }
    ctx = context_from_row(row)
    # Tag motif on the refutation's first move (what the opponent does to us).
    if refutation:
        ctx.motif = tag_motif(_fen_after_uci(fen_before, uci), refutation[0])
    return HorizonError(
        error_id=make_error_id("horizon", row["game_id"], row["ply"]),
        ctx=ctx,
        eval_curve_cp=reporting_curve,
        horizon_drop_cp=drop,
        trap_depth=trap_depth,
        refutation_pv=refutation,
    )


def _fen_after_uci(fen_before: str, uci: str) -> str:
    board = chess.Board(fen_before)
    board.push(chess.Move.from_uci(uci))
    return board.fen()


def detect_horizon_errors(
    df: pd.DataFrame,
    pool: StockfishPool,
    cache: AnalysisCache,
    *,
    show_progress: bool = True,
    on_advance=None,  # type: ignore[no-untyped-def]
) -> list[HorizonError]:
    work = df[df["is_mine"] & ~df["is_book"]].copy()
    unique_forced = {
        fen: is_only_legal_move(fen) for fen in work["fen_before"].unique()
    }
    work = work[~work["fen_before"].map(unique_forced)]
    rows = [r for _, r in work.iterrows()]
    total = len(rows)

    errors: list[HorizonError] = []
    progress: Progress | None = None
    task_id = None
    if show_progress:
        progress = Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total}"),
            TimeElapsedColumn(),
        )
        progress.start()
        task_id = progress.add_task("horizon", total=total)

    done = [0]

    def tick() -> None:
        done[0] += 1
        if progress is not None and task_id is not None:
            progress.advance(task_id)
        if on_advance is not None:
            on_advance(done[0], total)

    try:
        for result in pool.map_jobs(
            lambda engine, row: _analyze_one(engine, cache, row),
            rows,
            on_progress=tick,
        ):
            if result is not None:
                errors.append(result)
    finally:
        if progress is not None:
            progress.stop()
    return errors
