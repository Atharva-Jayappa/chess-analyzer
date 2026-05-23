"""Aggregator tests: patterns dedupe, scorecard sanity, stats shape."""
from __future__ import annotations

import pandas as pd

from chess_analyzer.aggregate.patterns import build_patterns
from chess_analyzer.aggregate.scorecard import compute_scorecard
from chess_analyzer.aggregate.stats import compute_stats, derive_time_spent
from chess_analyzer.models import (
    Color,
    ErrorType,
    PositionContext,
    PruningError,
    TacticalMotif,
)


def _ctx(game_id="g1", ply=1, side=Color.WHITE, structure=None, motif=TacticalMotif.NONE):
    return PositionContext(
        game_id=game_id,
        ply=ply,
        move_number=(ply + 1) // 2,
        side=side,
        fen_before="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        my_move_uci="e2e4",
        my_move_san="e4",
        phase="middlegame",
        clock_sec=10.0,
        structure=structure,
        motif=motif,
    )


def _pruning(error_id, gap, ctx):
    return PruningError(
        error_id=error_id,
        ctx=ctx,
        played_eval_cp=0,
        best_move_uci="e2e4",
        best_move_san="e4",
        best_eval_cp=gap,
        eval_gap_cp=gap,
        obviousness_rank=1,
        candidate_set_size=10,
    )


def test_patterns_dedupe_collapses_identical_membership():
    """Two slice-sets producing the same error membership collapse into one
    pattern, with the more informative dims winning."""
    # 3 pruning errors, all middlegame, all white, all 'unknown' structure,
    # all motif=NONE — so (type, structure) and (type, phase) and (type, side)
    # all describe the same 3 errors.
    errs = [
        _pruning(f"id{i}", 200, _ctx(ply=i)) for i in range(3)
    ]
    pats = build_patterns(errs, min_frequency=2, top_n=20)
    # All have same membership; should collapse to a small number of distinct
    # patterns (NOT one per slice).
    member_sets = {frozenset(p.representative_error_ids) for p in pats}
    assert len(member_sets) == 1
    # And the surviving pattern's dims must be at least as informative as
    # `{type, structure=unknown}`.
    assert len(pats) == 1


def test_patterns_minimum_frequency_filter():
    errs = [_pruning("only", 200, _ctx())]
    pats = build_patterns(errs, min_frequency=2)
    assert pats == []


def test_patterns_surface_severe_subcluster():
    """When errors split into a small-severe cluster and a large-mild cluster,
    both should appear in the top-N (the combined 'all errors' cluster will
    usually rank highest by freq*severity, but the severe subcluster must
    still surface for the user to drill into)."""
    severe = [_pruning(f"a{i}", 1000, _ctx(side=Color.BLACK)) for i in range(2)]
    mild = [
        _pruning(f"b{i}", 60, _ctx(side=Color.WHITE, motif=TacticalMotif.PIN))
        for i in range(5)
    ]
    pats = build_patterns(severe + mild, min_frequency=2, top_n=10)
    severities = sorted(p.mean_severity_cp for p in pats)
    assert max(severities) >= 900  # severe-only cluster (2 errors, 1000cp each)
    assert min(severities) <= 100  # mild cluster (5 errors, 60cp each)


def test_derive_time_spent_basic():
    df = pd.DataFrame(
        [
            {"game_id": "g1", "ply": 1, "side": "white", "clock_sec": 300.0, "tc_increment_sec": 3, "is_mine": True},
            {"game_id": "g1", "ply": 2, "side": "black", "clock_sec": 300.0, "tc_increment_sec": 3, "is_mine": False},
            {"game_id": "g1", "ply": 3, "side": "white", "clock_sec": 295.0, "tc_increment_sec": 3, "is_mine": True},
        ]
    )
    out = derive_time_spent(df)
    # ply 1: no prev clock for this side → NaN
    # ply 3 (white): 300 - 295 + 3 = 8
    assert pd.isna(out.loc[out["ply"] == 1, "time_spent_sec"].iloc[0])
    assert out.loc[out["ply"] == 3, "time_spent_sec"].iloc[0] == 8.0


def test_scorecard_no_errors_is_perfect():
    df = pd.DataFrame(
        [
            {
                "game_id": "g1",
                "ply": 1,
                "side": "white",
                "is_mine": True,
                "me_color": "white",
                "clock_sec": 300.0,
                "tc_increment_sec": 3,
                "is_book": True,
                "lichess_eval_cp": 20,
            }
        ]
    )
    sc = compute_scorecard(df, [])
    assert sc.pruning == 100.0
    assert sc.horizon == 100.0
    assert sc.planning == 100.0
