"""Token pricing table for OpenRouter models.

Prices are $/million tokens, (input, output). Drift over time — override via
`OPENROUTER_PRICING_JSON` env var pointing at a JSON file of the same shape,
or pass `pricing=` to `estimate_cost_usd`.

For models not in the table, we return None (don't fabricate a number).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

# Conservative defaults as of mid-2025. KEY MATCHING IS SUBSTRING (lowercased).
DEFAULT_PRICING: dict[str, tuple[float, float]] = {
    # DeepSeek family
    "deepseek/deepseek-chat-v3": (0.27, 1.10),
    "deepseek/deepseek-chat": (0.27, 1.10),
    "deepseek/deepseek-v3": (0.27, 1.10),
    "deepseek/deepseek-r1": (0.55, 2.19),
    "deepseek/deepseek-v4": (0.50, 2.00),  # speculative; override if real prices known
    # Anthropic
    "anthropic/claude-3-5-haiku": (0.80, 4.0),
    "anthropic/claude-3-5-sonnet": (3.0, 15.0),
    "anthropic/claude-3-7-sonnet": (3.0, 15.0),
    "anthropic/claude-sonnet-4": (3.0, 15.0),
    "anthropic/claude-haiku": (1.0, 5.0),
    "anthropic/claude-opus": (15.0, 75.0),
    # OpenAI
    "openai/gpt-4o-mini": (0.15, 0.60),
    "openai/gpt-4o": (2.5, 10.0),
    "openai/gpt-4.1-mini": (0.40, 1.60),
    "openai/gpt-4.1": (2.0, 8.0),
    # Open
    "meta-llama/llama-3.3-70b-instruct": (0.12, 0.30),
}


def load_pricing() -> dict[str, tuple[float, float]]:
    env_path = os.environ.get("OPENROUTER_PRICING_JSON")
    if env_path and Path(env_path).is_file():
        raw = json.loads(Path(env_path).read_text(encoding="utf-8"))
        return {k.lower(): tuple(v) for k, v in raw.items()}  # type: ignore[misc]
    return {k.lower(): v for k, v in DEFAULT_PRICING.items()}


def _lookup(model: str, table: dict[str, tuple[float, float]]) -> tuple[float, float] | None:
    m = model.lower()
    if m in table:
        return table[m]
    # Substring match against longest key first (most specific wins).
    for key in sorted(table, key=len, reverse=True):
        if key in m or m in key:
            return table[key]
    return None


def estimate_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    *,
    pricing: dict[str, tuple[float, float]] | None = None,
) -> float | None:
    table = pricing or load_pricing()
    price = _lookup(model, table)
    if price is None:
        return None
    in_per_mtok, out_per_mtok = price
    return (input_tokens / 1_000_000) * in_per_mtok + (
        output_tokens / 1_000_000
    ) * out_per_mtok
