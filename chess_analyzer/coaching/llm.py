"""OpenRouter chat-completions client + on-disk response cache.

We use httpx directly (one dep, already in our stack) against OpenRouter's
OpenAI-compatible endpoint. Env vars:

  OPENROUTER_API_KEY   required.
  OPENROUTER_MODEL     model slug, e.g. "deepseek/deepseek-chat" (default).
                       Override to whatever slug OpenRouter shows you.
  OPENROUTER_BASE_URL  default "https://openrouter.ai/api/v1".
  OPENROUTER_REFERER   optional; sent as HTTP-Referer (OpenRouter analytics).
  OPENROUTER_TITLE     optional; sent as X-Title.

Responses are cached on disk keyed by sha256(system+user+model). Saves dev cost
and gives idempotent reports for the same input.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from chess_analyzer.coaching.pricing import estimate_cost_usd

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "deepseek/deepseek-chat"


@dataclass
class UsageStats:
    """Cumulative across a client's lifetime + per-call breakdown."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    calls: int = 0
    cache_hits: int = 0
    cost_usd: float = 0.0  # only counts non-cached calls
    cost_known: bool = True  # False if any call had no price for its model

    def add(
        self,
        *,
        input_t: int,
        output_t: int,
        model: str,
        from_cache: bool,
    ) -> None:
        self.calls += 1
        if from_cache:
            self.cache_hits += 1
            return
        self.input_tokens += input_t
        self.output_tokens += output_t
        self.total_tokens += input_t + output_t
        est = estimate_cost_usd(model, input_t, output_t)
        if est is None:
            self.cost_known = False
        else:
            self.cost_usd += est

    def summary(self) -> dict:
        return {
            "calls": self.calls,
            "cache_hits": self.cache_hits,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "cost_known": self.cost_known,
        }


@dataclass
class ChatMessage:
    role: str  # "system" | "user" | "assistant"
    content: str


class OpenRouterError(RuntimeError):
    pass


class ResponseCache:
    """Tiny on-disk cache keyed by (system, user, model)."""

    _SCHEMA = """
    CREATE TABLE IF NOT EXISTS llm_cache (
        key TEXT PRIMARY KEY,
        model TEXT NOT NULL,
        response_text TEXT NOT NULL,
        usage_json TEXT,
        cached_at REAL NOT NULL
    );
    """

    def __init__(self, db_path: Path | str = Path("cache/llm.sqlite")) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(
            self.db_path, check_same_thread=False, isolation_level=None
        )
        self._conn.executescript(self._SCHEMA)

    @staticmethod
    def _key(system: str, user: str, model: str) -> str:
        payload = json.dumps(
            {"system": system, "user": user, "model": model}, sort_keys=True
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    def get(self, system: str, user: str, model: str) -> str | None:
        key = self._key(system, user, model)
        with self._lock:
            row = self._conn.execute(
                "SELECT response_text FROM llm_cache WHERE key=?", (key,)
            ).fetchone()
        return row[0] if row else None

    def put(
        self,
        system: str,
        user: str,
        model: str,
        response_text: str,
        usage: dict | None = None,
    ) -> None:
        key = self._key(system, user, model)
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO llm_cache "
                "(key, model, response_text, usage_json, cached_at) "
                "VALUES (?,?,?,?,?)",
                (key, model, response_text, json.dumps(usage or {}), time.time()),
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class OpenRouterClient:
    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        referer: str | None = None,
        title: str | None = None,
        timeout: float = 60.0,
        cache: ResponseCache | None = None,
    ) -> None:
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not self.api_key:
            raise OpenRouterError(
                "OPENROUTER_API_KEY not set; pass api_key= or set the env var"
            )
        self.model = model or os.environ.get("OPENROUTER_MODEL") or DEFAULT_MODEL
        self.base_url = (
            base_url or os.environ.get("OPENROUTER_BASE_URL") or DEFAULT_BASE_URL
        ).rstrip("/")
        self.referer = referer or os.environ.get("OPENROUTER_REFERER")
        self.title = title or os.environ.get("OPENROUTER_TITLE", "chess-analyzer")
        self.timeout = timeout
        self.cache = cache
        self.usage = UsageStats()

    def _headers(self) -> dict[str, str]:
        h = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "X-Title": self.title,
        }
        if self.referer:
            h["HTTP-Referer"] = self.referer
        return h

    def chat(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.4,
        max_tokens: int = 1024,
        response_format_json: bool = True,
    ) -> str:
        """Send a chat completion and return the assistant content string.

        Robust against models that return `content: null` when JSON format is
        requested — auto-retries once without `response_format`.
        """
        system = next((m.content for m in messages if m.role == "system"), "")
        user = "\n\n---\n\n".join(m.content for m in messages if m.role == "user")
        if self.cache is not None:
            hit = self.cache.get(system, user, self.model)
            if hit is not None and hit.strip():
                self.usage.add(input_t=0, output_t=0, model=self.model, from_cache=True)
                return hit

        content = self._post_chat(messages, temperature, max_tokens, response_format_json)
        if (not content) and response_format_json:
            # Retry once without JSON format — some models (incl. some DeepSeek
            # builds) return null content when response_format is set.
            content = self._post_chat(messages, temperature, max_tokens, False)

        if not content:
            # Don't raise — we want the caller to handle this gracefully and
            # record a structured failure rather than swallow.
            raise OpenRouterError(
                f"Model {self.model!r} returned empty content "
                "(tried with and without response_format=json_object)"
            )

        if self.cache is not None:
            self.cache.put(system, user, self.model, content)
        return content

    def _post_chat(
        self,
        messages: list[ChatMessage],
        temperature: float,
        max_tokens: int,
        response_format_json: bool,
    ) -> str | None:
        """Single POST. Returns content (may be None/empty) or raises on
        HTTP/parse errors. Always updates usage so the caller's accounting
        reflects what was actually billed."""
        payload: dict = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format_json:
            payload["response_format"] = {"type": "json_object"}

        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=self._headers(),
            )
        if resp.status_code != 200:
            raise OpenRouterError(
                f"OpenRouter HTTP {resp.status_code}: {resp.text[:500]}"
            )
        body = resp.json()
        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as exc:
            raise OpenRouterError(f"Unexpected response shape: {body}") from exc

        # Always bill what was used, even if content was null.
        usage = body.get("usage") or {}
        in_t = int(usage.get("prompt_tokens") or 0)
        out_t = int(usage.get("completion_tokens") or 0)
        self.usage.add(input_t=in_t, output_t=out_t, model=self.model, from_cache=False)
        return content if isinstance(content, str) else None
