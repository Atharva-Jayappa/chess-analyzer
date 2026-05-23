from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, HttpUrl


class Source(StrEnum):
    LICHESS = "lichess"
    CHESSCOM = "chesscom"
    PGN = "pgn"


class Color(StrEnum):
    WHITE = "white"
    BLACK = "black"


Phase = Literal["opening", "middlegame", "endgame"]
ResultStr = Literal["1-0", "0-1", "1/2-1/2", "*"]
TimeCategory = Literal["bullet", "blitz", "rapid", "classical", "correspondence"]


class TimeControl(BaseModel):
    initial_sec: int
    increment_sec: int
    category: TimeCategory


class GameMeta(BaseModel):
    game_id: str
    source: Source
    url: HttpUrl | None = None
    played_at: datetime
    white: str
    black: str
    me_color: Color
    result: ResultStr
    eco: str | None = None
    opening_name: str | None = None
    time_control: TimeControl
    my_rating: int | None = None
    opp_rating: int | None = None
    termination: str | None = None


class MoveRecord(BaseModel):
    ply: int
    move_number: int
    side: Color
    san: str
    uci: str
    fen_before: str
    fen_after: str
    clock_sec: float | None = None
    lichess_eval_cp: int | None = None  # white-POV centipawns from PGN [%eval]
    is_book: bool = False
    phase: Phase
    in_transition_zone: bool = False
    is_mine: bool


class Game(BaseModel):
    meta: GameMeta
    moves: list[MoveRecord]


class EngineLine(BaseModel):
    multipv: int
    depth: int
    score_cp: int | None = None
    score_mate: int | None = None
    pv: list[str]


class PositionAnalysis(BaseModel):
    fen: str
    depth: int
    multipv: int
    lines: list[EngineLine]
    sf_version: str
    nnue_net: str | None = None
    computed_at: datetime


class TacticalMotif(StrEnum):
    HANGING_PIECE = "hanging_piece"
    FORK = "fork"
    PIN = "pin"
    SKEWER = "skewer"
    DISCOVERED_ATTACK = "discovered_attack"
    BACK_RANK = "back_rank"
    OVERLOADED_DEFENDER = "overloaded_defender"
    REMOVAL_OF_DEFENDER = "removal_of_defender"
    TRAPPED_PIECE = "trapped_piece"
    NONE = "none"


class ErrorType(StrEnum):
    PRUNING = "pruning"
    HORIZON = "horizon"
    PLAN_DRIFT = "plan_drift"


class PositionContext(BaseModel):
    game_id: str
    ply: int
    move_number: int
    side: Color
    fen_before: str
    my_move_uci: str
    my_move_san: str
    phase: Phase
    clock_sec: float | None = None
    time_spent_sec: float | None = None
    structure: str | None = None
    motif: TacticalMotif = TacticalMotif.NONE


class PruningError(BaseModel):
    type: Literal[ErrorType.PRUNING] = ErrorType.PRUNING
    error_id: str
    ctx: PositionContext
    played_eval_cp: int
    best_move_uci: str
    best_move_san: str
    best_eval_cp: int
    eval_gap_cp: int
    obviousness_rank: int = Field(ge=1)
    candidate_set_size: int


class HorizonError(BaseModel):
    type: Literal[ErrorType.HORIZON] = ErrorType.HORIZON
    error_id: str
    ctx: PositionContext
    eval_curve_cp: dict[int, int]
    horizon_drop_cp: int
    trap_depth: int
    refutation_pv: list[str]


class PlanDriftError(BaseModel):
    type: Literal[ErrorType.PLAN_DRIFT] = ErrorType.PLAN_DRIFT
    error_id: str
    ctx: PositionContext
    structure: str
    drift_window_plies: int
    eval_drift_cp: int
    indicators: list[Literal["repeat_piece_moves", "no_pawn_break", "slow_eval_decay"]]
    book_plan: str
    what_i_did: str


ErrorRecord = PruningError | HorizonError | PlanDriftError


CoachingStatus = Literal[
    "pending",       # not coached yet
    "ok",            # LLM call succeeded and produced parsable JSON
    "no_examples",   # no representative errors found in errors.json
    "no_content",    # LLM returned empty/null content even after retry
    "parse_failed",  # LLM returned content but it wasn't parseable JSON
    "http_error",    # OpenRouter HTTP error
    "skipped",       # caller chose to skip (e.g. coach disabled)
]


class Pattern(BaseModel):
    pattern_id: str
    name: str
    error_type: ErrorType
    frequency: int
    mean_severity_cp: float
    representative_error_ids: list[str]
    dimensions: dict[str, str]
    misconception: str | None = None
    drill: str | None = None
    coaching_status: CoachingStatus = "pending"
    coaching_error: str | None = None


class Scorecard(BaseModel):
    """Aimchess-style 0..100 scores; higher = better."""
    pruning: float
    horizon: float
    planning: float
    time_mgmt: float
    opening_transition: float
    resourcefulness: float


class Report(BaseModel):
    generated_at: datetime
    user: str
    source: Source
    games_analyzed: int
    error_counts: dict[ErrorType, int]
    scorecard: Scorecard
    top_patterns: list[Pattern]
    color_split: dict[Color, dict[str, float]]
    time_bucket_split: dict[str, dict[str, float]]
