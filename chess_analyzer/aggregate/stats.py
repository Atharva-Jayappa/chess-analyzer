"""Per-axis statistics: time-blunder correlation, color asymmetry, openings.

Inputs:
  moves_df : DataFrame from storage.read_games_parquet
  errors   : list[ErrorRecord]
"""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable

import pandas as pd

from chess_analyzer.models import Color, ErrorRecord, ErrorType


def derive_time_spent(moves_df: pd.DataFrame) -> pd.DataFrame:
    """Add `time_spent_sec` column = prev_clock_my_side - this_clock + increment.
    Sets NaN where prev clock isn't available."""
    df = moves_df.sort_values(["game_id", "ply"]).reset_index(drop=True).copy()
    out_col: list[float | None] = [None] * len(df)
    # For each game, keep last-seen clock per side.
    prev_clock: dict[tuple[str, str], float] = {}
    for i, row in df.iterrows():
        key = (row["game_id"], row["side"])
        prev = prev_clock.get(key)
        cur = row["clock_sec"]
        inc = row["tc_increment_sec"] or 0
        if prev is not None and pd.notna(cur):
            out_col[i] = max(0.0, prev - cur + inc)
        if pd.notna(cur):
            prev_clock[key] = float(cur)
    df["time_spent_sec"] = out_col
    return df


def _time_bucket(time_spent: float | None) -> str:
    if time_spent is None:
        return "unknown"
    if time_spent < 5:
        return "autopilot_<5s"
    if time_spent < 30:
        return "normal_5_30s"
    if time_spent < 120:
        return "deliberate_30_120s"
    return "calc_breakdown_>120s"


def errors_dataframe(errors: Iterable[ErrorRecord]) -> pd.DataFrame:
    """Flatten the discriminated-union errors into a single dataframe with
    common columns + a `severity_cp` projection (eval_gap / horizon_drop /
    eval_drift)."""
    rows: list[dict] = []
    for e in errors:
        ctx = e.ctx
        sev = 0
        et = e.type
        if et == ErrorType.PRUNING:
            sev = int(e.eval_gap_cp)  # type: ignore[attr-defined]
        elif et == ErrorType.HORIZON:
            sev = int(e.horizon_drop_cp)  # type: ignore[attr-defined]
        elif et == ErrorType.PLAN_DRIFT:
            sev = int(abs(e.eval_drift_cp))  # type: ignore[attr-defined]
        rows.append(
            {
                "error_id": e.error_id,
                "type": et.value,
                "game_id": ctx.game_id,
                "ply": ctx.ply,
                "side": ctx.side.value,
                "phase": ctx.phase,
                "structure": ctx.structure or "unknown",
                "motif": ctx.motif.value,
                "clock_sec": ctx.clock_sec,
                "severity_cp": sev,
            }
        )
    return pd.DataFrame(rows)


def compute_stats(
    moves_df: pd.DataFrame, errors: list[ErrorRecord]
) -> dict[str, dict]:
    """Return a stats dict ready for embedding in the Report model."""
    errs_df = errors_dataframe(errors)
    enriched_moves = derive_time_spent(moves_df)
    my_moves = enriched_moves[enriched_moves["is_mine"]].copy()
    my_moves["time_bucket"] = my_moves["time_spent_sec"].map(_time_bucket)

    # Color split: error counts and mean severity per color, per type.
    color_split: dict[str, dict[str, float]] = {}
    for color in ("white", "black"):
        my_color_moves = my_moves[my_moves["side"] == color]
        c_errs = errs_df[errs_df["side"] == color] if not errs_df.empty else errs_df
        n_moves = len(my_color_moves)
        d = {
            "my_moves": float(n_moves),
            "errors_total": float(len(c_errs)),
            "errors_per_100_moves": float(100 * len(c_errs) / n_moves) if n_moves else 0.0,
        }
        for et in ("pruning", "horizon", "plan_drift"):
            sub = c_errs[c_errs["type"] == et] if not c_errs.empty else c_errs
            d[f"{et}_count"] = float(len(sub))
            d[f"{et}_mean_severity_cp"] = float(sub["severity_cp"].mean()) if len(sub) else 0.0
        color_split[color] = d

    # Time-bucket split.
    time_split: dict[str, dict[str, float]] = {}
    # Merge errors back by (game_id, ply) to attribute a time_bucket per error.
    if not errs_df.empty:
        key_cols = ["game_id", "ply", "time_bucket"]
        merged = errs_df.merge(
            my_moves[key_cols].rename(columns={"ply": "ply"}),
            on=["game_id", "ply"],
            how="left",
        )
    else:
        merged = errs_df.assign(time_bucket=[])
    for bucket in (
        "autopilot_<5s",
        "normal_5_30s",
        "deliberate_30_120s",
        "calc_breakdown_>120s",
        "unknown",
    ):
        b_moves = my_moves[my_moves["time_bucket"] == bucket]
        b_errs = merged[merged["time_bucket"] == bucket] if not merged.empty else merged
        n = len(b_moves)
        time_split[bucket] = {
            "my_moves": float(n),
            "errors_total": float(len(b_errs)),
            "errors_per_100_moves": float(100 * len(b_errs) / n) if n else 0.0,
            "mean_severity_cp": float(b_errs["severity_cp"].mean()) if len(b_errs) else 0.0,
        }

    # Opening transition leak: errors per 100 moves in the first 10 plies AFTER
    # leaving the book.
    handoff = _opening_handoff(enriched_moves, errs_df)

    return {
        "color_split": color_split,
        "time_bucket_split": time_split,
        "opening_handoff": handoff,
    }


def _opening_handoff(moves_df: pd.DataFrame, errs_df: pd.DataFrame) -> dict[str, dict]:
    """For each ECO opening, compute error rate in the 10-ply window right
    after the book ends. Identifies "knows the moves, not the ideas"."""
    out: dict[str, dict] = {}
    my = moves_df[moves_df["is_mine"]].copy()
    for (eco, color), gdf in my.groupby(["eco", "me_color"]):
        if not isinstance(eco, str):
            continue
        post_book_window: list[tuple[str, int]] = []
        for game_id, gg in gdf.groupby("game_id"):
            gg = gg.sort_values("ply")
            non_book = gg[~gg["is_book"]]
            if non_book.empty:
                continue
            first_non_book_ply = int(non_book["ply"].iloc[0])
            window = gg[
                (gg["ply"] >= first_non_book_ply)
                & (gg["ply"] < first_non_book_ply + 20)
            ]
            for _, row in window.iterrows():
                post_book_window.append((row["game_id"], int(row["ply"])))
        if not post_book_window:
            continue
        keys = pd.DataFrame(post_book_window, columns=["game_id", "ply"])
        n_moves = len(keys)
        n_errs = 0
        if not errs_df.empty:
            joined = keys.merge(
                errs_df[["game_id", "ply", "severity_cp"]],
                on=["game_id", "ply"],
                how="left",
            )
            n_errs = int(joined["severity_cp"].notna().sum())
        out[f"{eco}|{color}"] = {
            "moves_in_window": float(n_moves),
            "errors_in_window": float(n_errs),
            "errors_per_100_moves": float(100 * n_errs / n_moves) if n_moves else 0.0,
        }
    return out
