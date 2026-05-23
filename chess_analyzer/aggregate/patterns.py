"""Pattern aggregation: group errors by recurring (dimension) tuples and surface
the top-N by severity-weighted frequency.
"""
from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Iterable

from chess_analyzer.aggregate.stats import errors_dataframe
from chess_analyzer.models import ErrorRecord, ErrorType, Pattern


# Each tuple is a slice axis-set. Patterns are produced per slice; we keep all
# of them and rank globally so the user sees both "structure × motif" and
# "phase × type" clusters when they're severe enough.
_SLICE_SETS: list[tuple[str, ...]] = [
    ("type", "structure"),
    ("type", "motif"),
    ("type", "phase"),
    ("type", "side"),
    ("type", "structure", "motif"),
    ("type", "phase", "motif"),
]

_HUMAN_NAMES = {
    "pruning": "Pruning errors",
    "horizon": "Horizon errors",
    "plan_drift": "Plan-drift",
}


def _human_label(dims: dict[str, str]) -> str:
    """Build a short human-readable name from dimension dict (filled in by
    Claude coaching layer later; this is the fallback)."""
    et = dims.get("type", "errors")
    bits = []
    if "structure" in dims and dims["structure"] != "unknown":
        bits.append(f"in {dims['structure'].replace('_', ' ').title()}")
    if "motif" in dims:
        if dims["motif"] == "none":
            bits.append("(non-tactical)")
        else:
            bits.append(f"via {dims['motif'].replace('_', ' ')}")
    if "phase" in dims:
        bits.append(f"({dims['phase']})")
    if "side" in dims:
        bits.append(f"as {dims['side']}")
    base = _HUMAN_NAMES.get(et, et)
    return base + (" " + " ".join(bits) if bits else "")


def _pattern_id(dims: dict[str, str]) -> str:
    raw = "|".join(f"{k}={v}" for k, v in sorted(dims.items()))
    return hashlib.sha1(raw.encode()).hexdigest()[:12]


_UNINFORMATIVE_VALUES = {"unknown", "none"}


def _dim_informativeness(dims: dict[str, str]) -> tuple[int, int]:
    """Sort key: more informative > less. Prefer (a) more non-trivial dims,
    (b) more total dims. So `{type, motif=pin}` beats `{type, structure=unknown,
    motif=pin}` (same informative count, fewer trivial), and both beat `{type}`
    alone."""
    informative = sum(
        1 for v in dims.values() if v not in _UNINFORMATIVE_VALUES
    )
    trivial = sum(1 for v in dims.values() if v in _UNINFORMATIVE_VALUES)
    # Higher first element wins; lower trivial wins (so negate).
    return (informative, -trivial)


def build_patterns(
    errors: Iterable[ErrorRecord],
    *,
    min_frequency: int = 2,
    top_n: int = 10,
) -> list[Pattern]:
    """Return up to `top_n` patterns ranked by frequency * mean_severity.

    Patterns are emitted across multiple slice-axis sets, then deduped by exact
    error-id membership. When two slices produce the same cluster, we keep the
    one whose dimensions are most informative (most non-trivial dim values).
    """
    df = errors_dataframe(errors)
    if df.empty:
        return []

    by_members: dict[frozenset[str], Pattern] = {}
    for axes in _SLICE_SETS:
        grouped = df.groupby(list(axes))
        for combo, gdf in grouped:
            if isinstance(combo, str):
                combo = (combo,)
            if len(gdf) < min_frequency:
                continue
            dims = dict(zip(axes, [str(v) for v in combo]))
            try:
                error_type = ErrorType(dims["type"])
            except ValueError:
                continue

            members = frozenset(gdf["error_id"].tolist())
            mean_sev = float(gdf["severity_cp"].mean())
            reps = (
                gdf.sort_values("severity_cp", ascending=False)["error_id"]
                .head(3)
                .tolist()
            )
            candidate = Pattern(
                pattern_id=_pattern_id(dims),
                name=_human_label(dims),
                error_type=error_type,
                frequency=int(len(gdf)),
                mean_severity_cp=mean_sev,
                representative_error_ids=reps,
                dimensions=dims,
            )

            existing = by_members.get(members)
            if existing is None or _dim_informativeness(
                candidate.dimensions
            ) > _dim_informativeness(existing.dimensions):
                by_members[members] = candidate

    ranked = sorted(
        by_members.values(),
        key=lambda p: (p.frequency * p.mean_severity_cp),
        reverse=True,
    )
    return ranked[:top_n]
