"""In-process job queue for the web UI.

One background worker thread drains a FIFO queue and runs the full
ingest → detect → aggregate → coach → report pipeline. Per-job state is shared
with the FastAPI handlers via a dict + lock. SF and the cache are heavy enough
that running two analyses concurrently on a laptop would just thrash — single
worker by design.
"""
from __future__ import annotations

import json
import os
import threading
import time
import traceback
import uuid
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from pydantic import TypeAdapter

from chess_analyzer.aggregate import build_patterns, compute_scorecard, compute_stats
from chess_analyzer.coaching import OpenRouterClient, ResponseCache, coach_patterns
from chess_analyzer.coaching.ledger import append_run
from chess_analyzer.detectors import (
    detect_horizon_errors,
    detect_plan_drift_errors,
    detect_pruning_errors,
)
from chess_analyzer.engine.cache import AnalysisCache
from chess_analyzer.engine.pool import StockfishPool
from chess_analyzer.ingest import fetch_chesscom_games, fetch_lichess_games
from chess_analyzer.models import ErrorRecord, Pattern, Scorecard, Source
from chess_analyzer.report import render_markdown_report
from chess_analyzer.storage import write_games_parquet

Stage = Literal[
    "queued",
    "ingest",
    "engine_pool",
    "detect_pruning",
    "detect_horizon",
    "detect_plan",
    "aggregate",
    "coach",
    "render",
    "done",
    "error",
    "cancelled",
]

# Weights for overall progress estimation. Sums to 1.0.
_STAGE_WEIGHTS: dict[str, float] = {
    "ingest": 0.05,
    "engine_pool": 0.02,
    "detect_pruning": 0.55,
    "detect_horizon": 0.20,
    "detect_plan": 0.03,
    "aggregate": 0.02,
    "coach": 0.10,
    "render": 0.03,
}

_STAGE_LABELS: dict[str, str] = {
    "queued": "Queued",
    "ingest": "Fetching games",
    "engine_pool": "Starting engines",
    "detect_pruning": "Detecting pruning errors",
    "detect_horizon": "Detecting horizon errors",
    "detect_plan": "Detecting plan drift",
    "aggregate": "Aggregating patterns",
    "coach": "Coaching",
    "render": "Rendering report",
    "done": "Done",
    "error": "Failed",
    "cancelled": "Cancelled",
}


@dataclass
class JobRequest:
    source: str = "lichess"
    user: str = ""
    max_games: int = 30
    color: str | None = None
    time_class: str | None = None
    coach: bool = False
    openrouter_api_key: str | None = None
    openrouter_model: str | None = None


@dataclass
class JobState:
    job_id: str
    request: JobRequest
    stage: str = "queued"
    stage_progress: float = 0.0
    overall_progress: float = 0.0
    eta_sec: float | None = None
    error: str | None = None
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    started_at: str | None = None
    finished_at: str | None = None
    games_count: int = 0
    errors_count: int = 0
    patterns_count: int = 0
    scorecard: dict | None = None
    usage: dict | None = None
    workdir: str = ""
    cancel_requested: bool = False

    def label(self) -> str:
        return _STAGE_LABELS.get(self.stage, self.stage)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["request"] = asdict(self.request)
        d["stage_label"] = self.label()
        return d


class JobManager:
    def __init__(self, workdir: Path | str = Path("cache/jobs")) -> None:
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self._jobs: dict[str, JobState] = {}
        self._queue: deque[str] = deque()
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._shutdown = False
        self._hydrate_from_disk()
        self._worker = threading.Thread(
            target=self._worker_loop, daemon=True, name="job-worker"
        )
        self._worker.start()

    def _hydrate_from_disk(self) -> None:
        """Recreate JobState records for completed-on-disk jobs so server
        restarts don't lose access to old reports."""
        for d in self.workdir.iterdir():
            if not d.is_dir():
                continue
            meta_path = d / "meta.json"
            if meta_path.exists():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                req = JobRequest(**meta.get("request", {}))
            else:
                # Pre-meta jobs — synthesize a stub.
                req = JobRequest(source="unknown", user="(unknown)", max_games=0)
            errors_path = d / "errors.json"
            report_path = d / "report.md"
            patterns_path = d / "patterns.json"
            errors_count = 0
            if errors_path.exists():
                try:
                    errors_count = len(json.loads(errors_path.read_text(encoding="utf-8")))
                except Exception:
                    pass
            stage: str = "done" if report_path.exists() else "error"
            sc = None
            sc_path = d / "scorecard.json"
            if sc_path.exists():
                try:
                    sc = json.loads(sc_path.read_text(encoding="utf-8"))
                except Exception:
                    pass
            self._jobs[d.name] = JobState(
                job_id=d.name,
                request=req,
                stage=stage,
                stage_progress=1.0 if stage == "done" else 0.0,
                overall_progress=1.0 if stage == "done" else 0.0,
                workdir=str(d),
                games_count=int(meta.get("games_count", 0)) if meta_path.exists() else 0,
                errors_count=errors_count,
                patterns_count=(
                    len(json.loads(patterns_path.read_text(encoding="utf-8")))
                    if patterns_path.exists() else 0
                ),
                scorecard=sc,
                started_at=meta.get("started_at") if meta_path.exists() else None,
                finished_at=meta.get("finished_at") if meta_path.exists() else None,
            )

    # ---------- public API ----------

    def submit(self, req: JobRequest) -> str:
        job_id = uuid.uuid4().hex[:12]
        job_dir = self.workdir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        state = JobState(job_id=job_id, request=req, workdir=str(job_dir))
        with self._cv:
            self._jobs[job_id] = state
            self._queue.append(job_id)
            self._cv.notify()
        return job_id

    def get(self, job_id: str) -> JobState | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self) -> list[JobState]:
        with self._lock:
            return sorted(
                self._jobs.values(), key=lambda j: j.created_at, reverse=True
            )

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.stage in ("done", "error", "cancelled"):
                return False
            job.cancel_requested = True
            return True

    def shutdown(self) -> None:
        with self._cv:
            self._shutdown = True
            self._cv.notify_all()

    # ---------- worker ----------

    def _worker_loop(self) -> None:
        while True:
            with self._cv:
                while not self._queue and not self._shutdown:
                    self._cv.wait()
                if self._shutdown:
                    return
                job_id = self._queue.popleft()
                state = self._jobs[job_id]
            try:
                self._run_pipeline(state)
            except Exception as exc:
                tb = traceback.format_exc()
                self._update(
                    state,
                    stage="error",
                    stage_progress=0.0,
                    error=f"{exc.__class__.__name__}: {exc}\n{tb}",
                    finished_at=_now(),
                )

    def _update(self, state: JobState, **fields: Any) -> None:
        with self._lock:
            for k, v in fields.items():
                setattr(state, k, v)
            # Recompute overall progress.
            state.overall_progress = _overall_progress(state.stage, state.stage_progress)

    def _check_cancel(self, state: JobState) -> None:
        if state.cancel_requested:
            raise _Cancelled()

    def _run_pipeline(self, state: JobState) -> None:
        self._update(state, started_at=_now(), stage="ingest", stage_progress=0.0)
        req = state.request
        workdir = Path(state.workdir)

        # --- Stage 1: ingest ---
        if req.source == "lichess":
            games = fetch_lichess_games(
                req.user,
                max_games=req.max_games,
                color=req.color,
                perf_type=req.time_class,
            )
        elif req.source == "chesscom":
            games = fetch_chesscom_games(
                req.user,
                max_games=req.max_games,
                color=req.color,
                time_class=req.time_class,
            )
        else:
            raise ValueError(f"unknown source: {req.source}")
        self._check_cancel(state)
        if not games:
            raise RuntimeError(f"No games found for {req.user} on {req.source}")
        games_parquet = workdir / "games.parquet"
        write_games_parquet(games, games_parquet)
        self._update(
            state,
            games_count=len(games),
            stage_progress=1.0,
        )

        df = pd.read_parquet(games_parquet)

        # --- Stage 2: engine pool init ---
        self._update(state, stage="engine_pool", stage_progress=0.0)
        pool = StockfishPool()
        cache = AnalysisCache(sf_version=pool.engine_id_name)
        self._update(state, stage_progress=1.0)

        try:
            # --- Stage 3a: pruning ---
            self._update(state, stage="detect_pruning", stage_progress=0.0)
            def on_pruning(done: int, total: int) -> None:
                self._check_cancel(state)
                self._update(state, stage_progress=done / max(total, 1))
            pruning = detect_pruning_errors(
                df, pool, cache, show_progress=False, on_advance=on_pruning
            )

            # --- Stage 3b: horizon ---
            self._update(state, stage="detect_horizon", stage_progress=0.0)
            def on_horizon(done: int, total: int) -> None:
                self._check_cancel(state)
                self._update(state, stage_progress=done / max(total, 1))
            horizon = detect_horizon_errors(
                df, pool, cache, show_progress=False, on_advance=on_horizon
            )

            # --- Stage 3c: plan drift ---
            self._update(state, stage="detect_plan", stage_progress=0.0)
            plan = detect_plan_drift_errors(df, cache)
            self._update(state, stage_progress=1.0)
        finally:
            pool.close()

        all_errors: list[ErrorRecord] = list(pruning) + list(horizon) + list(plan)
        (workdir / "errors.json").write_text(
            json.dumps([e.model_dump(mode="json") for e in all_errors], indent=2, default=str),
            encoding="utf-8",
        )
        self._update(state, errors_count=len(all_errors))

        # --- Stage 4: aggregate ---
        self._update(state, stage="aggregate", stage_progress=0.0)
        patterns = build_patterns(all_errors, top_n=10)
        scorecard = compute_scorecard(df, all_errors)
        stats = compute_stats(df, all_errors)
        (workdir / "patterns.json").write_text(
            json.dumps([p.model_dump(mode="json") for p in patterns], indent=2),
            encoding="utf-8",
        )
        (workdir / "scorecard.json").write_text(
            json.dumps(scorecard.model_dump(mode="json"), indent=2), encoding="utf-8"
        )
        (workdir / "stats.json").write_text(
            json.dumps(stats, indent=2, default=str), encoding="utf-8"
        )
        self._update(
            state,
            stage_progress=1.0,
            patterns_count=len(patterns),
            scorecard=scorecard.model_dump(mode="json"),
        )

        # --- Stage 5: coach (optional) ---
        if req.coach:
            self._update(state, stage="coach", stage_progress=0.0)
            api_key = req.openrouter_api_key or os.environ.get("OPENROUTER_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "Coaching requested but OPENROUTER_API_KEY not set "
                    "(pass openrouter_api_key in the request or set env var)"
                )
            llm_cache = ResponseCache()
            client = OpenRouterClient(
                api_key=api_key, model=req.openrouter_model, cache=llm_cache
            )
            total = max(len(patterns), 1)
            done_count = [0]
            original_coach_one = coach_patterns

            # Patch on_advance via small wrapper.
            for p in patterns:
                coach_patterns([p], all_errors, client=client, on_error="skip")
                done_count[0] += 1
                self._check_cancel(state)
                self._update(state, stage_progress=done_count[0] / total)
            usage = client.usage.summary()
            (workdir / "patterns_coached.json").write_text(
                json.dumps([p.model_dump(mode="json") for p in patterns], indent=2),
                encoding="utf-8",
            )
            append_run(
                Path("cache/cost_ledger.json"),
                model=client.model,
                usage=usage,
                label=f"web:{state.job_id}",
            )
            self._update(state, usage=usage)
        else:
            self._update(state, stage="coach", stage_progress=1.0)

        # --- Stage 6: render ---
        self._update(state, stage="render", stage_progress=0.0)
        md = render_markdown_report(
            user=req.user,
            source=req.source,
            games_analyzed=len(games),
            scorecard=scorecard,
            patterns=patterns,
            errors=all_errors,
        )
        (workdir / "report.md").write_text(md, encoding="utf-8")
        self._update(
            state,
            stage="done",
            stage_progress=1.0,
            finished_at=_now(),
        )

        # Persist a small meta.json so server restarts can rehydrate this job.
        (workdir / "meta.json").write_text(
            json.dumps(
                {
                    "request": asdict(req),
                    "games_count": len(games),
                    "errors_count": len(all_errors),
                    "started_at": state.started_at,
                    "finished_at": state.finished_at,
                    "scorecard": state.scorecard,
                    "usage": state.usage,
                },
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )


class _Cancelled(Exception):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _overall_progress(stage: str, stage_progress: float) -> float:
    """Cumulative progress: sum weights of completed stages + fractional weight
    of current stage."""
    ordered = [
        "ingest",
        "engine_pool",
        "detect_pruning",
        "detect_horizon",
        "detect_plan",
        "aggregate",
        "coach",
        "render",
    ]
    if stage == "queued":
        return 0.0
    if stage in ("done", "error", "cancelled"):
        return 1.0 if stage == "done" else 0.0
    out = 0.0
    for s in ordered:
        if s == stage:
            out += _STAGE_WEIGHTS[s] * max(0.0, min(1.0, stage_progress))
            break
        out += _STAGE_WEIGHTS[s]
    return min(1.0, out)
