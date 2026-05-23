"""Coaching layer: prompt building, response parsing, cache, and mocked coach."""
from __future__ import annotations

import json

import pytest

from chess_analyzer.coaching.coach import coach_patterns
from chess_analyzer.coaching.llm import ChatMessage, OpenRouterClient, ResponseCache
from chess_analyzer.coaching.prompts import (
    SYSTEM_PROMPT,
    build_user_prompt,
    parse_response,
)
from chess_analyzer.models import (
    Color,
    ErrorType,
    Pattern,
    PositionContext,
    PruningError,
    TacticalMotif,
)


def _ctx(eid="e1"):
    return PositionContext(
        game_id="g1",
        ply=21,
        move_number=11,
        side=Color.WHITE,
        fen_before="rnbqkb1r/pp3ppp/2p1pn2/3p4/3P4/2P1PN2/PP3PPP/R1BQKB1R w KQkq - 0 1",
        my_move_uci="g1f3",
        my_move_san="Nf3",
        phase="middlegame",
        clock_sec=42.0,
        structure="carlsbad",
        motif=TacticalMotif.PIN,
    )


def _pruning_err(eid="e1"):
    return PruningError(
        error_id=eid,
        ctx=_ctx(),
        played_eval_cp=0,
        best_move_uci="b2b4",
        best_move_san="b4",
        best_eval_cp=120,
        eval_gap_cp=120,
        obviousness_rank=2,
        candidate_set_size=12,
    )


def _pattern(rep_ids):
    return Pattern(
        pattern_id="p1",
        name="Pruning errors via pin (middlegame)",
        error_type=ErrorType.PRUNING,
        frequency=3,
        mean_severity_cp=180.0,
        representative_error_ids=rep_ids,
        dimensions={"type": "pruning", "motif": "pin", "phase": "middlegame"},
    )


def test_parse_response_plain_json():
    raw = '{"name": "Missed minority attack", "misconception": "x", "drill": "y"}'
    out = parse_response(raw)
    assert out["name"] == "Missed minority attack"


def test_parse_response_code_fenced():
    raw = (
        "```json\n"
        '{"name": "n", "misconception": "m", "drill": "d"}\n'
        "```"
    )
    out = parse_response(raw)
    assert out["misconception"] == "m"


def test_parse_response_surrounded_by_prose():
    raw = (
        "Sure, here it is:\n"
        '{"name": "n", "misconception": "m", "drill": "d"}\n'
        "Hope that helps!"
    )
    out = parse_response(raw)
    assert out["drill"] == "d"


def test_parse_response_raises_on_no_json():
    with pytest.raises(ValueError):
        parse_response("definitely not json")


def test_build_user_prompt_contains_key_facts():
    p = _pattern(["e1"])
    err = _pruning_err("e1")
    prompt = build_user_prompt(p, [err])
    assert "carlsbad" in prompt
    assert "Nf3" in prompt
    assert "b4" in prompt
    assert "+1.20" in prompt  # best eval
    assert "pin" in prompt


def test_response_cache_round_trip(tmp_path):
    cache = ResponseCache(db_path=tmp_path / "llm.sqlite")
    cache.put("sys", "user", "m1", "RESPONSE", usage={"total_tokens": 50})
    assert cache.get("sys", "user", "m1") == "RESPONSE"
    assert cache.get("sys", "user", "m2") is None  # different model
    cache.close()


def test_openrouter_client_requires_key(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(Exception):
        OpenRouterClient()


def test_coach_patterns_uses_cache_no_network(tmp_path, monkeypatch):
    """Pre-warm the cache; coach_patterns should never hit the network."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    cache = ResponseCache(db_path=tmp_path / "llm.sqlite")
    client = OpenRouterClient(model="m-test", cache=cache)

    pattern = _pattern(["e1"])
    err = _pruning_err("e1")
    user_prompt = build_user_prompt(pattern, [err])
    pre = json.dumps(
        {"name": "Pin blindness in Carlsbad", "misconception": "MIS", "drill": "DRL"}
    )
    cache.put(SYSTEM_PROMPT, user_prompt, "m-test", pre)

    out = coach_patterns([pattern], [err], client=client)
    assert out[0].name == "Pin blindness in Carlsbad"
    assert out[0].misconception == "MIS"
    assert out[0].drill == "DRL"
    cache.close()


def test_coach_patterns_skips_on_llm_error(tmp_path, monkeypatch):
    """If the LLM call fails (no cache hit, fake key), on_error='skip' should
    leave the pattern unchanged."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "definitely-not-real")
    cache = ResponseCache(db_path=tmp_path / "llm.sqlite")
    client = OpenRouterClient(model="m-test", cache=cache)

    pattern = _pattern(["e1"])
    err = _pruning_err("e1")
    out = coach_patterns([pattern], [err], client=client, on_error="skip")
    # No misconception filled because we couldn't reach OpenRouter.
    assert out[0].misconception is None
    cache.close()
