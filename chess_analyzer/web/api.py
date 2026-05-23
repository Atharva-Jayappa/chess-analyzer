"""FastAPI app. Single-process, single-job-at-a-time job runner.

Routes:
  GET  /                          → static index.html
  POST /api/analyze               → { job_id }
  GET  /api/jobs                  → [JobState]
  GET  /api/jobs/{id}             → JobState
  POST /api/jobs/{id}/cancel      → 204
  GET  /api/reports/{id}          → { scorecard, patterns, errors_count, ... }
  GET  /api/reports/{id}/markdown → text/markdown
  GET  /api/reports/{id}/errors   → [ErrorRecord]
  GET  /api/board                 → image/svg+xml  (?fen=...&move=...)
  GET  /api/cost                  → { runs, total_tokens, cost_usd }
"""
from __future__ import annotations

import json
from pathlib import Path

import chess
import chess.svg
from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from chess_analyzer.coaching.ledger import totals as ledger_totals
from chess_analyzer.web.jobs import JobManager, JobRequest

app = FastAPI(title="chess-analyzer", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
_manager = JobManager()
_static_dir = Path(__file__).parent / "static"


# ---------- request models ----------


class AnalyzeRequest(BaseModel):
    source: str = Field("lichess", pattern="^(lichess|chesscom)$")
    user: str
    max_games: int = Field(30, ge=1, le=500)
    color: str | None = Field(None, pattern="^(white|black)$")
    time_class: str | None = None
    coach: bool = False
    openrouter_api_key: str | None = None
    openrouter_model: str | None = None


# ---------- routes ----------


@app.post("/api/analyze")
def analyze(req: AnalyzeRequest) -> dict:
    job_id = _manager.submit(
        JobRequest(
            source=req.source,
            user=req.user,
            max_games=req.max_games,
            color=req.color,
            time_class=req.time_class,
            coach=req.coach,
            openrouter_api_key=req.openrouter_api_key,
            openrouter_model=req.openrouter_model,
        )
    )
    return {"job_id": job_id}


@app.get("/api/jobs")
def list_jobs() -> list[dict]:
    return [j.to_dict() for j in _manager.list()]


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    job = _manager.get(job_id)
    if job is None:
        raise HTTPException(404, "no such job")
    return job.to_dict()


@app.post("/api/jobs/{job_id}/cancel", status_code=204)
def cancel(job_id: str) -> Response:
    if not _manager.cancel(job_id):
        raise HTTPException(404, "no such job, or already finished")
    return Response(status_code=204)


@app.get("/api/reports/{job_id}/markdown", response_class=PlainTextResponse)
def report_markdown(job_id: str) -> PlainTextResponse:
    job = _manager.get(job_id)
    if job is None:
        raise HTTPException(404)
    p = Path(job.workdir) / "report.md"
    if not p.exists():
        raise HTTPException(404, "report not rendered yet")
    return PlainTextResponse(p.read_text(encoding="utf-8"), media_type="text/markdown")


@app.get("/api/reports/{job_id}")
def report_json(job_id: str) -> dict:
    job = _manager.get(job_id)
    if job is None:
        raise HTTPException(404)
    workdir = Path(job.workdir)
    coached = workdir / "patterns_coached.json"
    patterns_path = coached if coached.exists() else workdir / "patterns.json"
    if not patterns_path.exists():
        raise HTTPException(404, "report not ready")
    return {
        "job_id": job_id,
        "user": job.request.user,
        "source": job.request.source,
        "games_analyzed": job.games_count,
        "errors_count": job.errors_count,
        "patterns": json.loads(patterns_path.read_text(encoding="utf-8")),
        "scorecard": job.scorecard,
        "stats": json.loads((workdir / "stats.json").read_text(encoding="utf-8")),
        "usage": job.usage,
    }


@app.get("/api/reports/{job_id}/errors")
def report_errors(job_id: str) -> list[dict]:
    job = _manager.get(job_id)
    if job is None:
        raise HTTPException(404)
    p = Path(job.workdir) / "errors.json"
    if not p.exists():
        raise HTTPException(404)
    return json.loads(p.read_text(encoding="utf-8"))


@app.get("/api/board")
def board_svg(
    fen: str = Query(...),
    move: str | None = Query(None, description="UCI move for the played-move arrow"),
    best: str | None = Query(None, description="UCI move for the best-move arrow"),
    size: int = Query(360, ge=80, le=1024),
    flipped: bool = Query(False),
) -> Response:
    """Render the position. With `move`, draws a red arrow for the played
    move. With both `move` and `best`, draws red (played) and green (best) so
    the user can compare them on the same board."""
    try:
        board = chess.Board(fen)
    except Exception:
        raise HTTPException(400, "bad FEN")

    arrows: list[chess.svg.Arrow] = []
    last_for_highlight: chess.Move | None = None
    if move:
        try:
            mv = chess.Move.from_uci(move)
            arrows.append(chess.svg.Arrow(mv.from_square, mv.to_square, color="#e5534b"))
            last_for_highlight = mv
        except Exception:
            pass
    if best:
        try:
            bv = chess.Move.from_uci(best)
            arrows.append(chess.svg.Arrow(bv.from_square, bv.to_square, color="#3fb950"))
        except Exception:
            pass

    svg = chess.svg.board(
        board,
        arrows=arrows,
        lastmove=last_for_highlight if not arrows else None,
        size=size,
        orientation=chess.BLACK if flipped else chess.WHITE,
    )
    return Response(svg, media_type="image/svg+xml")


@app.post("/api/jobs/{job_id}/coach/retry")
def retry_coach(job_id: str) -> dict:
    """Re-run the LLM coaching only on patterns whose coaching_status != 'ok'.
    Requires OPENROUTER_API_KEY in environment (or whatever job was originally
    created with — we can't recover the original key here)."""
    job = _manager.get(job_id)
    if job is None:
        raise HTTPException(404, "no such job")
    workdir = Path(job.workdir)
    patterns_path = workdir / "patterns_coached.json"
    errors_path = workdir / "errors.json"
    if not patterns_path.exists() or not errors_path.exists():
        raise HTTPException(404, "report not ready")

    from pydantic import TypeAdapter
    from chess_analyzer.coaching import OpenRouterClient, ResponseCache, coach_patterns
    from chess_analyzer.coaching.ledger import append_run
    from chess_analyzer.models import ErrorRecord, Pattern

    raw_pats = json.loads(patterns_path.read_text(encoding="utf-8"))
    raw_errs = json.loads(errors_path.read_text(encoding="utf-8"))
    patterns = TypeAdapter(list[Pattern]).validate_python(raw_pats)
    errors = TypeAdapter(list[ErrorRecord]).validate_python(raw_errs)

    api_key = job.request.openrouter_api_key  # may be None
    try:
        client = OpenRouterClient(
            api_key=api_key,
            model=job.request.openrouter_model,
            cache=ResponseCache(),
        )
    except Exception as exc:
        raise HTTPException(400, str(exc))

    coach_patterns(patterns, errors, client=client, on_error="skip", only_failed=True)
    patterns_path.write_text(
        json.dumps([p.model_dump(mode="json") for p in patterns], indent=2),
        encoding="utf-8",
    )

    usage = client.usage.summary()
    append_run(
        Path("cache/cost_ledger.json"),
        model=client.model,
        usage=usage,
        label=f"web:{job_id}:retry",
    )
    counts: dict[str, int] = {}
    for p in patterns:
        counts[p.coaching_status] = counts.get(p.coaching_status, 0) + 1
    return {"usage": usage, "status_counts": counts}


@app.get("/api/cost")
def cost() -> dict:
    return ledger_totals(Path("cache/cost_ledger.json"))


@app.get("/api/health")
def health() -> dict:
    return {"ok": True}


# ---------- static mount (must be last) ----------


if _static_dir.exists():
    app.mount(
        "/",
        StaticFiles(directory=str(_static_dir), html=True),
        name="static",
    )
