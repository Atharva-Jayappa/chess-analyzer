"""Parse a PGN string (or file) into one or more `Game` objects.

Extracts clock and eval annotations from move comments where present.
"""
from __future__ import annotations

import io
import re
from datetime import datetime, timezone
from pathlib import Path

import chess
import chess.pgn

from chess_analyzer.features.phase import EcoBook, book_flags, classify_game, transition_zone_mask
from chess_analyzer.models import (
    Color,
    Game,
    GameMeta,
    MoveRecord,
    Source,
    TimeControl,
)

_EVAL_RE = re.compile(r"\[%eval\s+([^\]]+)\]")
_CLK_RE = re.compile(r"\[%clk\s+([0-9:.]+)\]")

_TC_CATEGORIES = (
    # (max_estimated_seconds_for_total_game, category)
    (179, "bullet"),
    (479, "blitz"),
    (1499, "rapid"),
    (10_000, "classical"),
)


def _classify_time_control(initial: int, increment: int) -> str:
    # Lichess-style estimate: initial + 40 * increment.
    est = initial + 40 * increment
    for cap, cat in _TC_CATEGORIES:
        if est <= cap:
            return cat
    return "correspondence"


def _parse_pgn_time_control(value: str | None) -> TimeControl:
    if not value or value in {"-", "?"}:
        return TimeControl(initial_sec=0, increment_sec=0, category="correspondence")
    # Forms: "300+3", "180", "1/259200" (correspondence), "300+0"
    if "/" in value:
        return TimeControl(initial_sec=0, increment_sec=0, category="correspondence")
    if "+" in value:
        a, b = value.split("+", 1)
        try:
            initial = int(a)
            increment = int(b)
        except ValueError:
            return TimeControl(initial_sec=0, increment_sec=0, category="correspondence")
    else:
        try:
            initial = int(value)
            increment = 0
        except ValueError:
            return TimeControl(initial_sec=0, increment_sec=0, category="correspondence")
    return TimeControl(
        initial_sec=initial,
        increment_sec=increment,
        category=_classify_time_control(initial, increment),
    )


def _eval_to_cp(eval_token: str) -> int | None:
    """Convert a PGN [%eval] token to centipawns (white-POV). Returns None if mate."""
    tok = eval_token.strip()
    if tok.startswith("#"):
        # Mate score; encode separately at higher layer if needed.
        return None
    try:
        return int(round(float(tok) * 100))
    except ValueError:
        return None


def _clk_to_sec(clk_token: str) -> float | None:
    parts = clk_token.split(":")
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        return None
    if len(nums) == 3:
        h, m, s = nums
        return h * 3600 + m * 60 + s
    if len(nums) == 2:
        m, s = nums
        return m * 60 + s
    if len(nums) == 1:
        return nums[0]
    return None


def _played_at(headers: dict[str, str]) -> datetime:
    date_str = headers.get("UTCDate") or headers.get("Date") or "1970.01.01"
    time_str = headers.get("UTCTime") or headers.get("Time") or "00:00:00"
    for fmt in ("%Y.%m.%d %H:%M:%S", "%Y.%m.%d"):
        try:
            return datetime.strptime(f"{date_str} {time_str}".strip(), fmt).replace(
                tzinfo=timezone.utc
            )
        except ValueError:
            continue
    return datetime(1970, 1, 1, tzinfo=timezone.utc)


def _detect_source_from_headers(headers: dict[str, str]) -> Source:
    site = (headers.get("Site") or "").lower()
    if "lichess" in site:
        return Source.LICHESS
    if "chess.com" in site:
        return Source.CHESSCOM
    return Source.PGN


def _game_id(headers: dict[str, str], source: Source) -> str:
    site = headers.get("Site") or ""
    if source == Source.LICHESS:
        # Site like "https://lichess.org/abcd1234"
        slug = site.rsplit("/", 1)[-1]
        return f"lichess:{slug or headers.get('GameId', 'unknown')}"
    if source == Source.CHESSCOM:
        slug = site.rsplit("/", 1)[-1]
        return f"chesscom:{slug or headers.get('Link', 'unknown')}"
    return f"pgn:{headers.get('Event','game')}:{headers.get('Round','?')}:{headers.get('Date','?')}"


def _result_normalized(value: str | None) -> str:
    if value in {"1-0", "0-1", "1/2-1/2", "*"}:
        return value
    return "*"


def parse_pgn_to_game(
    game_node: chess.pgn.Game,
    me_username: str,
    *,
    book: EcoBook | None = None,
) -> Game | None:
    headers = dict(game_node.headers)
    source = _detect_source_from_headers(headers)
    white = headers.get("White", "?")
    black = headers.get("Black", "?")
    if me_username.lower() not in (white.lower(), black.lower()):
        return None
    me_color = Color.WHITE if me_username.lower() == white.lower() else Color.BLACK

    tc = _parse_pgn_time_control(headers.get("TimeControl"))

    try:
        white_elo = int(headers.get("WhiteElo", "")) if headers.get("WhiteElo") else None
    except ValueError:
        white_elo = None
    try:
        black_elo = int(headers.get("BlackElo", "")) if headers.get("BlackElo") else None
    except ValueError:
        black_elo = None

    my_rating = white_elo if me_color == Color.WHITE else black_elo
    opp_rating = black_elo if me_color == Color.WHITE else white_elo

    # Walk mainline once collecting SANs + per-ply comments.
    board = chess.Board()
    sans: list[str] = []
    comments: list[str] = []
    fen_before_list: list[str] = []
    fen_after_list: list[str] = []
    ucis: list[str] = []
    node = game_node
    while node.variations:
        next_node = node.variation(0)
        move = next_node.move
        san = board.san(move)
        fen_before_list.append(board.fen())
        sans.append(san)
        ucis.append(move.uci())
        board.push(move)
        fen_after_list.append(board.fen())
        comments.append(next_node.comment or "")
        node = next_node

    if not sans:
        return None

    phases = classify_game(sans, book=book)
    transitions = transition_zone_mask(phases)
    book_per_move, eco, opening_name = book_flags(sans, book=book)

    moves: list[MoveRecord] = []
    for i, san in enumerate(sans):
        side = Color.WHITE if i % 2 == 0 else Color.BLACK
        comment = comments[i]
        eval_match = _EVAL_RE.search(comment)
        clk_match = _CLK_RE.search(comment)
        eval_cp = _eval_to_cp(eval_match.group(1)) if eval_match else None
        clock_sec = _clk_to_sec(clk_match.group(1)) if clk_match else None
        moves.append(
            MoveRecord(
                ply=i + 1,
                move_number=(i // 2) + 1,
                side=side,
                san=san,
                uci=ucis[i],
                fen_before=fen_before_list[i],
                fen_after=fen_after_list[i],
                clock_sec=clock_sec,
                lichess_eval_cp=eval_cp if source == Source.LICHESS else None,
                is_book=book_per_move[i],
                phase=phases[i],
                in_transition_zone=transitions[i],
                is_mine=(side == me_color),
            )
        )

    meta = GameMeta(
        game_id=_game_id(headers, source),
        source=source,
        url=_url_from_headers(headers, source),
        played_at=_played_at(headers),
        white=white,
        black=black,
        me_color=me_color,
        result=_result_normalized(headers.get("Result")),
        eco=eco or headers.get("ECO"),
        opening_name=opening_name or headers.get("Opening"),
        time_control=tc,
        my_rating=my_rating,
        opp_rating=opp_rating,
        termination=headers.get("Termination"),
    )
    return Game(meta=meta, moves=moves)


def _url_from_headers(headers: dict[str, str], source: Source) -> str | None:
    site = headers.get("Site")
    if site and site.startswith("http"):
        return site
    link = headers.get("Link")
    if link and link.startswith("http"):
        return link
    return None


def load_pgn_string(pgn_text: str, me_username: str) -> list[Game]:
    """Parse a multi-game PGN string. Returns games where `me_username` played."""
    book = EcoBook.load_default()
    stream = io.StringIO(pgn_text)
    out: list[Game] = []
    while True:
        node = chess.pgn.read_game(stream)
        if node is None:
            break
        game = parse_pgn_to_game(node, me_username, book=book)
        if game is not None:
            out.append(game)
    return out


def load_pgn_file(path: Path | str, me_username: str) -> list[Game]:
    return load_pgn_string(Path(path).read_text(encoding="utf-8"), me_username)
