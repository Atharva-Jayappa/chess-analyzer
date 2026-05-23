"""Persist cumulative LLM cost across runs."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


def append_run(ledger_path: Path, *, model: str, usage: dict, label: str = "") -> dict:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    runs: list[dict] = []
    if ledger_path.exists():
        try:
            runs = json.loads(ledger_path.read_text(encoding="utf-8"))
        except Exception:
            runs = []
    entry = {
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model,
        "label": label,
        **usage,
    }
    runs.append(entry)
    ledger_path.write_text(json.dumps(runs, indent=2), encoding="utf-8")
    return entry


def totals(ledger_path: Path) -> dict:
    if not ledger_path.exists():
        return {"calls": 0, "cost_usd": 0.0, "total_tokens": 0}
    runs = json.loads(ledger_path.read_text(encoding="utf-8"))
    return {
        "calls": sum(r.get("calls", 0) for r in runs),
        "cost_usd": round(sum(r.get("cost_usd", 0.0) for r in runs), 6),
        "total_tokens": sum(r.get("total_tokens", 0) for r in runs),
        "runs": len(runs),
    }
