"""SQLite-backed cache for engine analysis.

Key:
    sha256(fen | depth | multipv | sf_version | nnue_net | options_hash)

Value: JSON-serialized list of `EngineLine` records (one per multipv).
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from chess_analyzer.models import EngineLine, PositionAnalysis

_SCHEMA = """
CREATE TABLE IF NOT EXISTS analysis_cache (
    key TEXT PRIMARY KEY,
    fen TEXT NOT NULL,
    depth INTEGER NOT NULL,
    multipv INTEGER NOT NULL,
    sf_version TEXT NOT NULL,
    nnue_net TEXT,
    lines_json TEXT NOT NULL,
    computed_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_cache_fen ON analysis_cache(fen);
"""


def _compute_key(
    fen: str,
    depth: int,
    multipv: int,
    sf_version: str,
    nnue_net: str | None,
    options: dict[str, str | int],
) -> str:
    payload = "|".join(
        [
            fen,
            str(depth),
            str(multipv),
            sf_version,
            nnue_net or "",
            json.dumps(options, sort_keys=True),
        ]
    )
    return hashlib.sha256(payload.encode()).hexdigest()


class AnalysisCache:
    def __init__(
        self,
        db_path: Path | str = Path("cache/engine.sqlite"),
        sf_version: str = "unknown",
        nnue_net: str | None = None,
        options: dict[str, str | int] | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.sf_version = sf_version
        self.nnue_net = nnue_net
        self.options = options or {}
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(
            self.db_path, check_same_thread=False, isolation_level=None
        )
        self._conn.executescript(_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _key(self, fen: str, depth: int, multipv: int) -> str:
        return _compute_key(
            fen, depth, multipv, self.sf_version, self.nnue_net, self.options
        )

    def get(
        self, fen: str, depth: int, multipv: int
    ) -> PositionAnalysis | None:
        key = self._key(fen, depth, multipv)
        with self._lock:
            row = self._conn.execute(
                "SELECT lines_json, computed_at FROM analysis_cache WHERE key=?",
                (key,),
            ).fetchone()
        if row is None:
            return None
        lines_data, computed_at = row
        lines = [EngineLine.model_validate(d) for d in json.loads(lines_data)]
        return PositionAnalysis(
            fen=fen,
            depth=depth,
            multipv=multipv,
            lines=lines,
            sf_version=self.sf_version,
            nnue_net=self.nnue_net,
            computed_at=datetime.fromisoformat(computed_at),
        )

    def put(self, analysis: PositionAnalysis) -> None:
        key = self._key(analysis.fen, analysis.depth, analysis.multipv)
        lines_json = json.dumps([line.model_dump() for line in analysis.lines])
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO analysis_cache "
                "(key, fen, depth, multipv, sf_version, nnue_net, lines_json, computed_at) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (
                    key,
                    analysis.fen,
                    analysis.depth,
                    analysis.multipv,
                    self.sf_version,
                    self.nnue_net,
                    lines_json,
                    analysis.computed_at.astimezone(timezone.utc).isoformat(),
                ),
            )

    def stats(self) -> dict[str, int]:
        with self._lock:
            (n,) = self._conn.execute(
                "SELECT COUNT(*) FROM analysis_cache"
            ).fetchone()
        return {"entries": n}
