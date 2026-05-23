"""High-level: enrich Pattern objects with name/misconception/drill from an LLM."""
from __future__ import annotations

from typing import Iterable

from chess_analyzer.coaching.llm import ChatMessage, OpenRouterClient
from chess_analyzer.coaching.prompts import (
    SYSTEM_PROMPT,
    build_user_prompt,
    parse_response,
)
from chess_analyzer.models import ErrorRecord, Pattern


def _index_errors(errors: Iterable[ErrorRecord]) -> dict[str, ErrorRecord]:
    return {e.error_id: e for e in errors}


def coach_patterns(
    patterns: list[Pattern],
    errors: Iterable[ErrorRecord],
    *,
    client: OpenRouterClient,
    max_examples_per_pattern: int = 3,
    on_error: str = "skip",  # "skip" | "raise"
    only_failed: bool = False,
) -> list[Pattern]:
    """Mutate `patterns` (and return them) with LLM-generated coaching.

    Each pattern gets a `coaching_status` set so the UI can show why an
    enrichment is missing. If `only_failed=True`, skip patterns whose status
    is already 'ok' (used by the re-coach endpoint)."""
    from chess_analyzer.coaching.llm import OpenRouterError

    err_by_id = _index_errors(errors)
    for p in patterns:
        if only_failed and p.coaching_status == "ok":
            continue

        rep_errs = [
            err_by_id[eid]
            for eid in p.representative_error_ids[:max_examples_per_pattern]
            if eid in err_by_id
        ]
        if not rep_errs:
            p.coaching_status = "no_examples"
            p.coaching_error = "no representative errors found"
            continue

        user_prompt = build_user_prompt(p, rep_errs)
        try:
            raw = client.chat(
                [
                    ChatMessage(role="system", content=SYSTEM_PROMPT),
                    ChatMessage(role="user", content=user_prompt),
                ]
            )
        except OpenRouterError as exc:
            msg = str(exc)
            p.coaching_status = "no_content" if "empty content" in msg else "http_error"
            p.coaching_error = msg
            if on_error == "raise":
                raise
            continue
        except Exception as exc:
            p.coaching_status = "http_error"
            p.coaching_error = f"{exc.__class__.__name__}: {exc}"
            if on_error == "raise":
                raise
            continue

        try:
            parsed = parse_response(raw)
        except Exception as exc:
            p.coaching_status = "parse_failed"
            p.coaching_error = f"{exc.__class__.__name__}: {exc}; raw[:200]={raw[:200]!r}"
            continue

        name = (parsed.get("name") or "").strip()
        misconception = (parsed.get("misconception") or "").strip()
        drill = (parsed.get("drill") or "").strip()
        if name:
            p.name = name
        if misconception:
            p.misconception = misconception
        if drill:
            p.drill = drill
        p.coaching_status = "ok" if (name or misconception or drill) else "parse_failed"
        p.coaching_error = None if p.coaching_status == "ok" else "model returned no fields"
    return patterns
