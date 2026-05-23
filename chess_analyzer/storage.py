"""Persist `Game` objects to parquet with one row per move (denormalized).

Game-level metadata is duplicated on every move row so downstream pandas work
needs no joins. ~80 columns × 5k rows × 60 games = trivial size.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from chess_analyzer.models import Game


def games_to_dataframe(games: Iterable[Game]) -> pd.DataFrame:
    rows: list[dict] = []
    for g in games:
        meta = g.meta
        tc = meta.time_control
        base = {
            "game_id": meta.game_id,
            "source": meta.source.value,
            "url": str(meta.url) if meta.url else None,
            "played_at": meta.played_at,
            "white": meta.white,
            "black": meta.black,
            "me_color": meta.me_color.value,
            "result": meta.result,
            "eco": meta.eco,
            "opening_name": meta.opening_name,
            "tc_initial_sec": tc.initial_sec,
            "tc_increment_sec": tc.increment_sec,
            "tc_category": tc.category,
            "my_rating": meta.my_rating,
            "opp_rating": meta.opp_rating,
            "termination": meta.termination,
        }
        for m in g.moves:
            rows.append(
                {
                    **base,
                    "ply": m.ply,
                    "move_number": m.move_number,
                    "side": m.side.value,
                    "san": m.san,
                    "uci": m.uci,
                    "fen_before": m.fen_before,
                    "fen_after": m.fen_after,
                    "clock_sec": m.clock_sec,
                    "lichess_eval_cp": m.lichess_eval_cp,
                    "is_book": m.is_book,
                    "phase": m.phase,
                    "in_transition_zone": m.in_transition_zone,
                    "is_mine": m.is_mine,
                }
            )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def write_games_parquet(games: Iterable[Game], path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = games_to_dataframe(games)
    df.to_parquet(path, index=False)
    return path


def read_games_parquet(path: Path | str) -> pd.DataFrame:
    return pd.read_parquet(path)
