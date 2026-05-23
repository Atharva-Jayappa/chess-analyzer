"""Chess.com ingest via the public Published-Data API. Serial requests only.

Endpoints:
  list of monthly archives: https://api.chess.com/pub/player/{user}/games/archives
  one monthly archive:      https://api.chess.com/pub/player/{user}/games/{YYYY}/{MM}
"""
from __future__ import annotations

import os
from datetime import datetime, timezone

import httpx

from chess_analyzer.ingest.pgn_loader import load_pgn_string
from chess_analyzer.models import Game

_ARCHIVES_URL = "https://api.chess.com/pub/player/{user}/games/archives"

_DEFAULT_UA = (
    f"chess-analyzer/0.1.0 (contact: "
    f"{os.environ.get('CHESS_ANALYZER_CONTACT', 'unset@example.com')})"
)


def _client(timeout: float = 60.0) -> httpx.Client:
    return httpx.Client(
        timeout=timeout, headers={"User-Agent": _DEFAULT_UA, "Accept": "application/json"}
    )


def list_archive_urls(username: str) -> list[str]:
    with _client() as client:
        resp = client.get(_ARCHIVES_URL.format(user=username))
        resp.raise_for_status()
        return list(resp.json().get("archives", []))


def fetch_monthly_pgn(archive_url: str) -> str:
    """Fetch a single month's PGN bundle. Chess.com supports a /pgn suffix."""
    pgn_url = archive_url.rstrip("/") + "/pgn"
    with _client() as client:
        resp = client.get(pgn_url)
        resp.raise_for_status()
        return resp.text


def fetch_chesscom_games(
    username: str,
    *,
    max_games: int = 50,
    color: str | None = None,
    time_class: str | None = None,
) -> list[Game]:
    """Walk monthly archives newest-first until we have `max_games`.

    `time_class` (one of bullet/blitz/rapid/daily) is enforced via the JSON
    archive's per-game metadata when filtering.
    """
    archives = list_archive_urls(username)
    archives.sort(reverse=True)  # newest first
    collected: list[Game] = []
    for archive_url in archives:
        if len(collected) >= max_games:
            break
        # We could use the JSON archive to pre-filter by time_class, but the PGN
        # endpoint is simpler — filter post-parse on the resulting Games.
        pgn_text = fetch_monthly_pgn(archive_url)
        games = load_pgn_string(pgn_text, me_username=username)
        for g in games:
            if color and g.meta.me_color.value != color:
                continue
            if time_class and g.meta.time_control.category != time_class:
                continue
            collected.append(g)
            if len(collected) >= max_games:
                break
    # Sort newest-first by played_at then trim.
    collected.sort(key=lambda g: g.meta.played_at, reverse=True)
    return collected[:max_games]


def fetch_chesscom_recent_pgn_blob(username: str, months_back: int = 2) -> str:
    """Helper: concatenated PGN for the last N months. Useful for one-shot debug."""
    archives = list_archive_urls(username)
    archives.sort(reverse=True)
    out: list[str] = []
    now = datetime.now(timezone.utc)
    _ = now
    for url in archives[:months_back]:
        out.append(fetch_monthly_pgn(url))
    return "\n\n".join(out)
