"""Lichess ingest via berserk. Reuses server [%eval] and [%clk] annotations.

If `berserk` is not installed, falls back to raw httpx against the public export
endpoint. We always request `evals=true&clocks=true&opening=true`.
"""
from __future__ import annotations

from typing import Iterator

import httpx

from chess_analyzer.ingest.pgn_loader import load_pgn_string
from chess_analyzer.models import Game

_LICHESS_EXPORT_URL = "https://lichess.org/api/games/user/{user}"
_DEFAULT_HEADERS = {
    "Accept": "application/x-chess-pgn",
    "User-Agent": "chess-analyzer/0.1.0",
}


def fetch_lichess_pgn(
    username: str,
    *,
    max_games: int = 50,
    color: str | None = None,
    perf_type: str | None = None,
    token: str | None = None,
) -> str:
    """Fetch raw PGN text from Lichess for `username`. No berserk dep required."""
    params: dict[str, str] = {
        "max": str(max_games),
        "evals": "true",
        "clocks": "true",
        "opening": "true",
        "moves": "true",
        "tags": "true",
        "literate": "false",
    }
    if color in ("white", "black"):
        params["color"] = color
    if perf_type:
        params["perfType"] = perf_type
    headers = dict(_DEFAULT_HEADERS)
    if token:
        headers["Authorization"] = f"Bearer {token}"
    with httpx.Client(timeout=60.0) as client:
        resp = client.get(
            _LICHESS_EXPORT_URL.format(user=username),
            params=params,
            headers=headers,
        )
        resp.raise_for_status()
        return resp.text


def fetch_lichess_games(
    username: str,
    *,
    max_games: int = 50,
    color: str | None = None,
    perf_type: str | None = None,
    token: str | None = None,
) -> list[Game]:
    pgn = fetch_lichess_pgn(
        username,
        max_games=max_games,
        color=color,
        perf_type=perf_type,
        token=token,
    )
    return load_pgn_string(pgn, me_username=username)


def iter_lichess_games(
    username: str,
    *,
    max_games: int = 50,
    color: str | None = None,
    perf_type: str | None = None,
    token: str | None = None,
) -> Iterator[Game]:
    yield from fetch_lichess_games(
        username,
        max_games=max_games,
        color=color,
        perf_type=perf_type,
        token=token,
    )
