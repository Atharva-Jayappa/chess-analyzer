"""§4A Pruning Error Detector. See module docstring in v0 for algorithm.

Parallel-safe: one engine handle per worker (acquired by `pool.map_jobs`); each
position's full pipeline runs to completion on that engine.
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
from chess_analyzer.engine.multipv import analyse_multipv
from chess_analyzer.engine.pool import StockfishPool
from chess_analyzer.engine.score import cp_or_mate_stm, cp_or_mate_white
from chess_analyzer.features.tactics import tag_motif
from chess_analyzer.features.threats import captures_checks_threats
from chess_analyzer.models import PruningError

SHALLOW_DEPTH = 12
OBVIOUSNESS_DEPTH = 6
DEEP_DEPTH = 18
DEEP_MULTIPV = 5
SUSPECT_THRESHOLD_CP = 30  # stm-POV
FLAG_THRESHOLD_CP = 50  # stm-POV
MAX_CANDIDATE_EXTRA_EVALS = 16


def _best_at_shallow(
    engine: chess.engine.SimpleEngine, cache: AnalysisCache, fen: str
) -> tuple[str | None, int | None]:
    pa = analyse_multipv(engine, cache, fen, depth=SHALLOW_DEPTH, multipv=1)
    if not pa.lines or not pa.lines[0].pv:
        return None, None
    line = pa.lines[0]
    return line.pv[0], cp_or_mate_white(line)


def _eval_move(
    engine: chess.engine.SimpleEngine,
    cache: AnalysisCache,
    fen_before: str,
    move_uci: str,
    *,
    depth: int,
) -> int | None:
    """White-POV eval (with mate saturated) for the position after playing
    `move_uci` from `fen_before`. Always at multipv=1."""
    board = chess.Board(fen_before)
    move = chess.Move.from_uci(move_uci)
    if move not in board.legal_moves:
        return None
    board.push(move)
    pa = analyse_multipv(engine, cache, board.fen(), depth=depth, multipv=1)
    if not pa.lines:
        return None
    return cp_or_mate_white(pa.lines[0])


def _sorted_candidates(
    fen: str, deep_top_moves: list[str], played_uci: str
) -> list[str]:
    """Captures+checks+threats (sorted: checks first, then captures by victim
    value, then threats) ∪ deep top moves ∪ played. Stable order so truncation
    is predictable."""
    board = chess.Board(fen)
    cct = captures_checks_threats(board)

    def key(m: chess.Move) -> tuple[int, int]:
        is_chk = 0 if board.gives_check(m) else 1
        cap_target = board.piece_at(m.to_square)
        victim_val = (
            10 - {chess.QUEEN: 9, chess.ROOK: 5, chess.BISHOP: 3, chess.KNIGHT: 3, chess.PAWN: 1}.get(
                cap_target.piece_type, 0
            )
            if cap_target is not None
            else 99
        )
        return (is_chk, victim_val)

    cct_sorted = [m.uci() for m in sorted(cct, key=key)]
    out: list[str] = []
    seen: set[str] = set()
    for m in deep_top_moves + cct_sorted + [played_uci]:
        if m not in seen:
            out.append(m)
            seen.add(m)
    return out


def _obviousness_rank(
    engine: chess.engine.SimpleEngine,
    cache: AnalysisCache,
    fen: str,
    target_uci: str,
) -> int:
    pa = analyse_multipv(engine, cache, fen, depth=OBVIOUSNESS_DEPTH, multipv=DEEP_MULTIPV)
    for line in sorted(pa.lines, key=lambda l: l.multipv):
        if line.pv and line.pv[0] == target_uci:
            return line.multipv
    return DEEP_MULTIPV + 1


def _analyze_one(
    engine: chess.engine.SimpleEngine,
    cache: AnalysisCache,
    row: pd.Series,
) -> PruningError | None:
    fen = row["fen_before"]
    played_uci = row["uci"]
    stm_is_white = row["side"] == "white"

    # Pass 1: shallow filter.
    best_uci_shallow, best_w_shallow = _best_at_shallow(engine, cache, fen)
    played_w_shallow = _eval_move(
        engine, cache, fen, played_uci, depth=SHALLOW_DEPTH
    )
    if best_w_shallow is None or played_w_shallow is None:
        return None

    best_stm = best_w_shallow if stm_is_white else -best_w_shallow
    played_stm = played_w_shallow if stm_is_white else -played_w_shallow
    if best_stm - played_stm < SUSPECT_THRESHOLD_CP:
        return None
    if best_uci_shallow == played_uci:
        return None

    # Pass 2: deep multipv.
    deep_pa = analyse_multipv(engine, cache, fen, depth=DEEP_DEPTH, multipv=DEEP_MULTIPV)
    deep_top_moves: list[str] = [
        line.pv[0]
        for line in sorted(deep_pa.lines, key=lambda l: l.multipv)
        if line.pv
    ]
    if not deep_top_moves:
        return None

    played_w_deep = _eval_move(engine, cache, fen, played_uci, depth=DEEP_DEPTH)
    if played_w_deep is None:
        return None

    cands = _sorted_candidates(fen, deep_top_moves, played_uci)
    deep_evals: dict[str, int] = {}
    for line in sorted(deep_pa.lines, key=lambda l: l.multipv):
        val = cp_or_mate_white(line)
        if line.pv and val is not None:
            deep_evals[line.pv[0]] = val
    deep_evals[played_uci] = played_w_deep

    extras = [c for c in cands if c not in deep_evals][:MAX_CANDIDATE_EXTRA_EVALS]
    for cand in extras:
        val = _eval_move(engine, cache, fen, cand, depth=DEEP_DEPTH)
        if val is not None:
            deep_evals[cand] = val

    # Pick stm-best within evaluated set.
    NEG_INF = -10**18
    best_in_set = max(
        deep_evals.items(),
        key=lambda kv: (kv[1] if stm_is_white else -kv[1]) if kv[1] is not None else NEG_INF,
    )
    best_uci, best_w_deep = best_in_set
    best_stm_deep = best_w_deep if stm_is_white else -best_w_deep
    played_stm_deep = played_w_deep if stm_is_white else -played_w_deep
    gap = best_stm_deep - played_stm_deep
    if gap < FLAG_THRESHOLD_CP or best_uci == played_uci:
        return None
    if best_uci not in cands:
        return None

    rank = _obviousness_rank(engine, cache, fen, best_uci)
    board = chess.Board(fen)
    best_san = board.san(chess.Move.from_uci(best_uci))

    ctx = context_from_row(row)
    ctx.motif = tag_motif(fen, best_uci)
    return PruningError(
        error_id=make_error_id("pruning", row["game_id"], row["ply"]),
        ctx=ctx,
        played_eval_cp=played_stm_deep,
        best_move_uci=best_uci,
        best_move_san=best_san,
        best_eval_cp=best_stm_deep,
        eval_gap_cp=gap,
        obviousness_rank=rank,
        candidate_set_size=len(cands),
    )


def detect_pruning_errors(
    df: pd.DataFrame,
    pool: StockfishPool,
    cache: AnalysisCache,
    *,
    show_progress: bool = True,
    on_advance=None,  # type: ignore[no-untyped-def]
) -> list[PruningError]:
    """`on_advance(done, total)` fires per completed position. Pass either
    `show_progress=True` for a terminal bar, an `on_advance` callback for
    programmatic progress, or both."""
    work = df[df["is_mine"] & ~df["is_book"]].copy()
    unique_forced = {
        fen: is_only_legal_move(fen) for fen in work["fen_before"].unique()
    }
    work = work[~work["fen_before"].map(unique_forced)]
    rows = [r for _, r in work.iterrows()]
    total = len(rows)

    errors: list[PruningError] = []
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
        task_id = progress.add_task("pruning", total=total)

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
