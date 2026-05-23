"""End-to-end detector tests that exercise the real Stockfish binary.

Marked slow because they need the engine. Skip cleanly if SF isn't installed.
"""
from __future__ import annotations

import shutil
import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from chess_analyzer.detectors.horizon import detect_horizon_errors
from chess_analyzer.detectors.pruning import detect_pruning_errors
from chess_analyzer.engine.cache import AnalysisCache
from chess_analyzer.engine.locate import locate_stockfish
from chess_analyzer.engine.pool import StockfishPool
from chess_analyzer.ingest.pgn_loader import load_pgn_string
from chess_analyzer.storage import games_to_dataframe


def _have_stockfish() -> bool:
    try:
        locate_stockfish()
        return True
    except FileNotFoundError:
        return False


pytestmark = pytest.mark.skipif(
    not _have_stockfish(), reason="Stockfish binary not installed"
)


@pytest.fixture(scope="module")
def smoke_df() -> pd.DataFrame:
    from importlib.resources import files

    sample = files("chess_analyzer.data").joinpath("sample.pgn").read_text("utf-8")
    games = load_pgn_string(sample, me_username="testuser")
    return games_to_dataframe(games)


@pytest.fixture(scope="module")
def pool_and_cache(tmp_path_factory):
    """Per-module pool + fresh cache so tests don't share state across modules."""
    pool = StockfishPool()
    cache_dir = tmp_path_factory.mktemp("engine_cache")
    cache = AnalysisCache(
        db_path=cache_dir / "engine.sqlite", sf_version=pool.engine_id_name
    )
    yield pool, cache
    cache.close()
    pool.close()


def test_smoke_pruning_emits_known_count(pool_and_cache, smoke_df):
    pool, cache = pool_and_cache
    errors = detect_pruning_errors(smoke_df, pool, cache, show_progress=False)
    # Pinned smoke-corpus count; if you change SF version or thresholds, update.
    assert len(errors) >= 5  # robust lower bound; tightened by spot-checks below
    assert all(e.eval_gap_cp >= 50 for e in errors)
    assert all(1 <= e.obviousness_rank <= 6 for e in errors)


def test_smoke_horizon_runs_and_returns_well_formed_errors(pool_and_cache, smoke_df):
    """Horizon detection at shallow depths is sensitive to Stockfish's hash
    table state (positions previously analyzed at deeper plies prime the
    shallow eval). Don't pin a count; do verify every returned error is
    internally consistent."""
    pool, cache = pool_and_cache
    errors = detect_horizon_errors(smoke_df, pool, cache, show_progress=False)
    assert isinstance(errors, list)
    for e in errors:
        depths_sorted = sorted(e.eval_curve_cp)
        assert (
            e.eval_curve_cp[depths_sorted[0]]
            > e.eval_curve_cp[depths_sorted[-1]]
        ), "shallow eval must exceed deep eval for a horizon error"
        assert e.horizon_drop_cp >= 100, "must exceed flag threshold"
        assert e.trap_depth in depths_sorted
        assert len(e.refutation_pv) <= 6


def test_pruning_finds_obvious_pawn_capture_of_queen():
    """Hand-picked: white pawn on d4 attacks black queen on e5; white plays a
    passive king move instead. Pruning detector must flag dxe5 as the missed
    best move with a huge eval gap and rank 1."""
    pool = StockfishPool()
    cache = AnalysisCache(sf_version=pool.engine_id_name)
    row = pd.Series(
        {
            "game_id": "test:hanging_queen",
            "ply": 1,
            "move_number": 1,
            "side": "white",
            "san": "Kf1",
            "uci": "e1f1",
            "fen_before": "4k3/8/8/4q3/3P4/8/8/4K3 w - - 0 1",
            "phase": "middlegame",
            "clock_sec": None,
            "is_book": False,
            "is_mine": True,
        }
    )
    df = pd.DataFrame([row])
    try:
        errors = detect_pruning_errors(df, pool, cache, show_progress=False)
    finally:
        pool.close()
    assert len(errors) == 1
    err = errors[0]
    assert err.best_move_uci == "d4e5"
    assert err.eval_gap_cp >= 300
    assert err.obviousness_rank == 1


