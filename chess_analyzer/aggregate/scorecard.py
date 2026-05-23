"""Six 0-100 Aimchess-style scores. Higher = better.

Normalization is calibrated against rough rating-class baselines (~1500 ELO
typical):

  Pruning           — penalize errors-per-100-moves and mean severity
  Horizon           — penalize avg horizon drop and frequency
  Planning          — penalize plan_drift frequency and structure-drift severity
  TimeMgmt          — penalize blunders clustered in <5s autopilot moves and
                       >120s calc-breakdown moves
  OpeningTransition — penalize post-book error spike
  Resourcefulness   — reward conversions from winning positions + holds from
                       losing positions (computed from per-game eval trajectory)
"""
from __future__ import annotations

import math
from typing import Iterable

import pandas as pd

from chess_analyzer.aggregate.stats import derive_time_spent, errors_dataframe
from chess_analyzer.models import ErrorRecord, ErrorType, Scorecard


def _clamp(x: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, x))


def _decay_score(value: float, scale: float) -> float:
    """Map [0, +∞) -> [100, 0). value=0 → 100, value=scale → 50, larger → lower."""
    return _clamp(100.0 * math.exp(-value / scale))


def _pruning_score(errs_df: pd.DataFrame, my_move_count: int) -> float:
    if errs_df.empty or my_move_count == 0:
        return 100.0
    sub = errs_df[errs_df["type"] == "pruning"]
    if sub.empty:
        return 100.0
    per100 = 100 * len(sub) / my_move_count
    mean_sev = float(sub["severity_cp"].mean())
    # Heavier penalty for big gaps. 3 errs/100 moves at 150cp mean = ~50.
    raw = per100 * (1 + mean_sev / 200)
    return _decay_score(raw, scale=6.0)


def _horizon_score(errs_df: pd.DataFrame, my_move_count: int) -> float:
    if errs_df.empty or my_move_count == 0:
        return 100.0
    sub = errs_df[errs_df["type"] == "horizon"]
    if sub.empty:
        return 100.0
    per100 = 100 * len(sub) / my_move_count
    mean_drop = float(sub["severity_cp"].mean())
    raw = per100 * (1 + mean_drop / 300)
    return _decay_score(raw, scale=4.0)


def _planning_score(errs_df: pd.DataFrame, my_move_count: int) -> float:
    if errs_df.empty or my_move_count == 0:
        return 100.0
    sub = errs_df[errs_df["type"] == "plan_drift"]
    if sub.empty:
        return 100.0
    per100 = 100 * len(sub) / my_move_count
    return _decay_score(per100, scale=4.0)


def _time_mgmt_score(
    errs_df: pd.DataFrame, my_moves_with_time: pd.DataFrame
) -> float:
    if errs_df.empty:
        return 100.0
    if my_moves_with_time.empty:
        return 100.0
    # Merge to attribute time_bucket per error.
    joined = errs_df.merge(
        my_moves_with_time[["game_id", "ply", "time_bucket"]],
        on=["game_id", "ply"],
        how="left",
    )
    bad_buckets = joined[joined["time_bucket"].isin(["autopilot_<5s", "calc_breakdown_>120s"])]
    if joined.empty:
        return 100.0
    bad_rate = len(bad_buckets) / len(joined)
    # 0% bad-bucket errors → 100; 50% → 50; 100% → 0.
    return _clamp(100 * (1 - bad_rate))


def _opening_transition_score(moves_df: pd.DataFrame, errs_df: pd.DataFrame) -> float:
    """Post-book error rate (first 20 plies after book) vs overall error rate.
    Score 100 means no spike; lower means leaks right after theory."""
    my = moves_df[moves_df["is_mine"]].copy()
    if my.empty or errs_df.empty:
        return 100.0
    # Mark post-book window.
    in_window: list[bool] = []
    by_game: dict[str, int] = {}
    for _, row in my.sort_values(["game_id", "ply"]).iterrows():
        gid = row["game_id"]
        if gid not in by_game:
            # find first non-book ply for this game
            game_my = my[my["game_id"] == gid].sort_values("ply")
            non_book = game_my[~game_my["is_book"]]
            by_game[gid] = int(non_book["ply"].iloc[0]) if not non_book.empty else 10**6
        first = by_game[gid]
        in_window.append(first <= int(row["ply"]) < first + 20)
    my_marked = my.sort_values(["game_id", "ply"]).copy()
    my_marked["in_window"] = in_window

    n_window = int(my_marked["in_window"].sum())
    n_total = len(my_marked)
    if n_window == 0 or n_total == 0:
        return 100.0
    # Map errors into window via (game_id, ply).
    err_keys = set(
        zip(errs_df["game_id"].tolist(), errs_df["ply"].astype(int).tolist())
    )
    window_errs = sum(
        1
        for _, row in my_marked[my_marked["in_window"]].iterrows()
        if (row["game_id"], int(row["ply"])) in err_keys
    )
    overall_rate = len(errs_df) / n_total
    window_rate = window_errs / n_window
    if overall_rate <= 0:
        return 100.0
    ratio = window_rate / overall_rate  # 1 = no spike, 2 = double-rate
    return _decay_score(max(0.0, ratio - 1), scale=0.6)


def _resourcefulness_score(moves_df: pd.DataFrame) -> float:
    """Per-game: examine eval trajectory. Define winning = stm-POV eval > +200cp
    sustained for 5 plies in a row; losing = < -200cp similarly. Score = avg of
    (conversions, holds)."""
    if moves_df.empty:
        return 100.0

    wins = 0
    win_chances = 0
    holds = 0
    hold_chances = 0
    for game_id, gdf in moves_df.groupby("game_id"):
        gdf = gdf.sort_values("ply")
        if gdf.empty:
            continue
        # We have white-POV evals as lichess_eval_cp (when available).
        evals = gdf["lichess_eval_cp"].dropna().astype(int).tolist()
        if len(evals) < 5:
            continue
        me_white = gdf["me_color"].iloc[0] == "white"
        if not me_white:
            evals = [-v for v in evals]
        # Find first window of 5 with evals all > +200 (winning chance)
        was_winning = False
        was_losing = False
        for i in range(len(evals) - 4):
            window = evals[i : i + 5]
            if not was_winning and all(v > 200 for v in window):
                was_winning = True
                win_chances += 1
            if not was_losing and all(v < -200 for v in window):
                was_losing = True
                hold_chances += 1
        # Convert? Final eval > +200 (won or winning).
        if was_winning and evals[-1] > 200:
            wins += 1
        # Hold? Final eval > -200 (drew or recovered).
        if was_losing and evals[-1] > -200:
            holds += 1

    parts = []
    if win_chances:
        parts.append(100 * wins / win_chances)
    if hold_chances:
        parts.append(100 * holds / hold_chances)
    return float(sum(parts) / len(parts)) if parts else 100.0


def compute_scorecard(
    moves_df: pd.DataFrame, errors: Iterable[ErrorRecord]
) -> Scorecard:
    errs_df = errors_dataframe(errors)
    enriched = derive_time_spent(moves_df)
    my_moves = enriched[enriched["is_mine"]].copy()
    n_my = len(my_moves)

    def _time_bucket(t):
        if t is None or pd.isna(t):
            return "unknown"
        if t < 5:
            return "autopilot_<5s"
        if t < 30:
            return "normal_5_30s"
        if t < 120:
            return "deliberate_30_120s"
        return "calc_breakdown_>120s"

    my_moves["time_bucket"] = my_moves["time_spent_sec"].map(_time_bucket)

    return Scorecard(
        pruning=_pruning_score(errs_df, n_my),
        horizon=_horizon_score(errs_df, n_my),
        planning=_planning_score(errs_df, n_my),
        time_mgmt=_time_mgmt_score(errs_df, my_moves),
        opening_transition=_opening_transition_score(enriched, errs_df),
        resourcefulness=_resourcefulness_score(enriched),
    )
