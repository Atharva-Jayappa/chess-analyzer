"""Prompt templates for the coaching layer.

System prompt is kept stable so we get cache hits on per-pattern user prompts.
Output is requested as JSON for reliable parsing.
"""
from __future__ import annotations

import json
from typing import Iterable

from chess_analyzer.models import ErrorRecord, ErrorType, Pattern

SYSTEM_PROMPT = """\
You are a chess coach analyzing a recurring weakness in your student's play.

You will receive ONE cluster of 2-5 positions that share the same kind of mistake.
The engine truth is provided — you do NOT need to recompute or second-guess it.

Your job: write three things in JSON, nothing else.

{
  "name": "a short (5-9 words) human-readable name for the pattern",
  "misconception": "one sentence (<= 30 words) on the mental shortcut or blind spot",
  "drill": "one specific, actionable suggestion: a Lichess puzzle theme, a study \
topic, or a calculation exercise. Concrete enough to act on this week."
}

Style:
- Speak to the student in second person ("you").
- Avoid generic chess platitudes ("calculate more carefully").
- Anchor in the specific motif/structure/phase shown in the data.
- No preamble. No markdown. JSON only.
"""


def _fmt_error_for_prompt(err: ErrorRecord) -> str:
    ctx = err.ctx
    base = (
        f"  FEN: {ctx.fen_before}\n"
        f"  I played: {ctx.my_move_san}  (side: {ctx.side.value}, move {ctx.move_number}, phase {ctx.phase})\n"
        f"  Structure: {ctx.structure or 'unclassified'}  Motif: {ctx.motif.value}\n"
    )
    if err.type == ErrorType.PRUNING:
        base += (
            f"  Engine best: {err.best_move_san} (eval {err.best_eval_cp/100:+.2f}, "  # type: ignore[attr-defined]
            f"my move {err.played_eval_cp/100:+.2f}, gap {err.eval_gap_cp/100:+.2f})\n"  # type: ignore[attr-defined]
            f"  Obviousness rank of missed move at depth 6: {err.obviousness_rank}\n"  # type: ignore[attr-defined]
        )
    elif err.type == ErrorType.HORIZON:
        curve = ", ".join(  # type: ignore[attr-defined]
            f"d{d}:{v/100:+.2f}" for d, v in sorted(err.eval_curve_cp.items())  # type: ignore[attr-defined]
        )
        base += (
            f"  Eval-by-depth: [{curve}]  drop {err.horizon_drop_cp/100:+.2f} pawns\n"  # type: ignore[attr-defined]
            f"  Trap depth: {err.trap_depth} ply\n"  # type: ignore[attr-defined]
            f"  Refutation begins: {' '.join(err.refutation_pv[:4])}\n"  # type: ignore[attr-defined]
        )
    elif err.type == ErrorType.PLAN_DRIFT:
        base += (
            f"  Window: {err.what_i_did}\n"  # type: ignore[attr-defined]
            f"  Indicators: {', '.join(err.indicators)}\n"  # type: ignore[attr-defined]
            f"  Book plan for this structure: {err.book_plan}\n"  # type: ignore[attr-defined]
            f"  Eval drift over window: {err.eval_drift_cp/100:+.2f}\n"  # type: ignore[attr-defined]
        )
    return base


def build_user_prompt(
    pattern: Pattern, errors: Iterable[ErrorRecord]
) -> str:
    err_blocks = []
    for i, err in enumerate(errors, 1):
        err_blocks.append(f"Example {i}:\n{_fmt_error_for_prompt(err)}")
    dims_pretty = ", ".join(f"{k}={v}" for k, v in pattern.dimensions.items())

    return (
        f"Pattern dimensions: {dims_pretty}\n"
        f"Frequency in this batch: {pattern.frequency} errors\n"
        f"Mean severity: {pattern.mean_severity_cp/100:+.2f} pawns\n"
        f"Error type: {pattern.error_type.value}\n\n"
        + "\n".join(err_blocks)
        + "\n\nReturn the JSON now."
    )


def parse_response(raw: str) -> dict:
    """Extract the JSON object from the LLM response. Tolerates code fences
    and surrounding prose."""
    s = raw.strip()
    # Strip ```json fences if present.
    if s.startswith("```"):
        s = s.split("```", 2)
        # ['', 'json\n{...}', ''] or ['', '{...}', '']
        s = s[1] if len(s) > 1 else raw
        if s.startswith("json"):
            s = s[4:].lstrip()
    # Find first '{' and last '}'.
    a = s.find("{")
    b = s.rfind("}")
    if a == -1 or b == -1 or b <= a:
        raise ValueError(f"No JSON object in response: {raw[:200]}")
    try:
        return json.loads(s[a : b + 1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"Bad JSON in response: {raw[:200]}") from exc
