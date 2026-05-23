"""Minimal Markdown report (Phase 5 deliverable; Phase 6 will expand)."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Iterable

from chess_analyzer.models import ErrorRecord, ErrorType, Pattern, Scorecard


_LICHESS_ANALYSIS = "https://lichess.org/analysis/standard/"


def _lichess_link(fen: str) -> str:
    return _LICHESS_ANALYSIS + fen.replace(" ", "_")


def _scorecard_bar(value: float) -> str:
    """Tiny unicode bar 0..100."""
    blocks = "▁▂▃▄▅▆▇█"
    idx = min(len(blocks) - 1, max(0, int(value / 100 * (len(blocks) - 1))))
    return blocks[idx] * 5 + f" {value:.0f}/100"


def render_markdown_report(
    *,
    user: str,
    source: str,
    games_analyzed: int,
    scorecard: Scorecard,
    patterns: list[Pattern],
    errors: list[ErrorRecord],
    stats: dict | None = None,
) -> str:
    sc = scorecard.model_dump()
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    err_count = {et.value: 0 for et in ErrorType}
    for e in errors:
        err_count[e.type.value] += 1

    lines: list[str] = []
    lines.append(f"# Chess pattern report — `{user}`\n")
    lines.append(f"_{games_analyzed} games from {source}, generated {now}._\n")
    lines.append("")
    lines.append("## Headline")
    lines.append(
        f"- **{sum(err_count.values())}** errors flagged "
        f"(pruning {err_count['pruning']}, horizon {err_count['horizon']}, "
        f"plan-drift {err_count['plan_drift']})."
    )
    lines.append("")
    lines.append("## Scorecard")
    lines.append("| Dimension | Score |")
    lines.append("|---|---|")
    for k, v in sc.items():
        lines.append(f"| {k.replace('_', ' ').title()} | {_scorecard_bar(v)} |")
    lines.append("")

    lines.append("## Top leak patterns")
    if not patterns:
        lines.append("_No recurring patterns found in this batch._")
    for i, p in enumerate(patterns, 1):
        lines.append(f"### {i}. {p.name}")
        lines.append(
            f"_{p.error_type.value} · freq {p.frequency} · "
            f"mean severity {p.mean_severity_cp/100:+.2f} pawns_"
        )
        if p.misconception:
            lines.append(f"\n**Misconception.** {p.misconception}")
        if p.drill:
            lines.append(f"\n**Drill.** {p.drill}")
        # Representative examples.
        err_by_id = {e.error_id: e for e in errors}
        reps = [err_by_id[eid] for eid in p.representative_error_ids if eid in err_by_id]
        if reps:
            lines.append("\n**Example positions:**")
            for r in reps[:3]:
                lines.append(
                    f"- `{r.ctx.game_id}` move {r.ctx.move_number} "
                    f"({r.ctx.side.value}) — [{r.ctx.my_move_san}]({_lichess_link(r.ctx.fen_before)})"
                )
        lines.append("")

    lines.append("## Appendix — all flagged positions")
    lines.append("| Game | Move | Side | Played | Type | Severity (cp) | Link |")
    lines.append("|---|---|---|---|---|---|---|")
    for e in errors:
        sev = 0
        if e.type == ErrorType.PRUNING:
            sev = e.eval_gap_cp  # type: ignore[attr-defined]
        elif e.type == ErrorType.HORIZON:
            sev = e.horizon_drop_cp  # type: ignore[attr-defined]
        elif e.type == ErrorType.PLAN_DRIFT:
            sev = abs(e.eval_drift_cp)  # type: ignore[attr-defined]
        lines.append(
            f"| {e.ctx.game_id} | {e.ctx.move_number} | {e.ctx.side.value} "
            f"| {e.ctx.my_move_san} | {e.type.value} | {sev} "
            f"| [analyse]({_lichess_link(e.ctx.fen_before)}) |"
        )

    return "\n".join(lines) + "\n"
