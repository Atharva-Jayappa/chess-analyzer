"""Typer-based CLI. Phase 1: only `ingest` and `smoke-test` are wired."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from chess_analyzer.ingest import (
    fetch_chesscom_games,
    fetch_lichess_games,
)
from chess_analyzer.ingest.pgn_loader import load_pgn_file
from chess_analyzer.models import Game, Source
from chess_analyzer.storage import write_games_parquet

app = typer.Typer(no_args_is_help=True, add_completion=False)
console = Console()


def _ingest(
    source: Source,
    user: str,
    max_games: int,
    color: str | None,
    time_class: str | None,
    pgn_path: Path | None,
) -> list[Game]:
    if source == Source.LICHESS:
        return fetch_lichess_games(
            user, max_games=max_games, color=color, perf_type=time_class
        )
    if source == Source.CHESSCOM:
        return fetch_chesscom_games(
            user, max_games=max_games, color=color, time_class=time_class
        )
    if source == Source.PGN:
        if pgn_path is None:
            raise typer.BadParameter("--pgn-path is required for source=pgn")
        return load_pgn_file(pgn_path, me_username=user)[:max_games]
    raise typer.BadParameter(f"Unknown source: {source}")


@app.command()
def ingest(
    source: Source = typer.Option(..., "--source", "-s", help="lichess | chesscom | pgn"),
    user: str = typer.Option(..., "--user", "-u", help="Your username on the source"),
    max_games: int = typer.Option(50, "--max", "-n"),
    color: Optional[str] = typer.Option(None, "--color", help="white|black to filter"),
    time_class: Optional[str] = typer.Option(
        None, "--time-class", help="bullet|blitz|rapid|classical|daily"
    ),
    pgn_path: Optional[Path] = typer.Option(None, "--pgn-path", help="For source=pgn"),
    out: Path = typer.Option(Path("cache/games.parquet"), "--out", "-o"),
) -> None:
    """Fetch and parse games, write a one-row-per-move parquet to `out`."""
    console.print(
        f"[bold]Ingesting[/bold] from [cyan]{source.value}[/cyan] "
        f"user=[cyan]{user}[/cyan] max={max_games}"
    )
    games = _ingest(source, user, max_games, color, time_class, pgn_path)
    if not games:
        console.print("[red]No games found.[/red]")
        raise typer.Exit(code=1)

    path = write_games_parquet(games, out)
    _print_summary(games, path)


def _print_summary(games: list[Game], parquet_path: Path) -> None:
    total_moves = sum(len(g.moves) for g in games)
    my_moves = sum(sum(1 for m in g.moves if m.is_mine) for g in games)
    book_moves = sum(sum(1 for m in g.moves if m.is_book) for g in games)
    with_eval = sum(
        sum(1 for m in g.moves if m.lichess_eval_cp is not None) for g in games
    )
    with_clk = sum(
        sum(1 for m in g.moves if m.clock_sec is not None) for g in games
    )

    table = Table(title="Ingest summary")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Games", str(len(games)))
    table.add_row("Total plies", str(total_moves))
    table.add_row("My plies", str(my_moves))
    table.add_row("Book plies (ECO matched)", str(book_moves))
    table.add_row("Plies with [%eval]", str(with_eval))
    table.add_row("Plies with [%clk]", str(with_clk))
    table.add_row("Output", str(parquet_path))
    console.print(table)

    phases: dict[str, int] = {}
    for g in games:
        for m in g.moves:
            phases[m.phase] = phases.get(m.phase, 0) + 1
    console.print(f"[bold]Phase distribution:[/bold] {phases}")


@app.command(name="smoke-test")
def smoke_test() -> None:
    """Run end-to-end on the bundled sample PGN."""
    from importlib.resources import files

    sample = files("chess_analyzer.data").joinpath("sample.pgn").read_text(
        encoding="utf-8"
    )
    from chess_analyzer.ingest.pgn_loader import load_pgn_string

    games = load_pgn_string(sample, me_username="testuser")
    if not games:
        console.print("[red]Smoke test ingest produced 0 games[/red]")
        raise typer.Exit(code=1)
    path = write_games_parquet(games, Path("cache/smoke_games.parquet"))
    _print_summary(games, path)
    console.print("[green]Smoke test ingest OK.[/green]")


@app.command(name="setup-stockfish")
def setup_stockfish_cmd(
    variant: str = typer.Option(
        "avx2",
        "--variant",
        help="CPU variant: avx2 (default, works on most CPUs since 2013), "
        "bmi2, sse41-popcnt, vnni256, vnni512",
    ),
    version: Optional[str] = typer.Option(
        None, "--version", help="Specific release tag, e.g. 'sf_17.1'"
    ),
) -> None:
    """Download an official Stockfish Windows build into ./bin/stockfish/."""
    from chess_analyzer.engine.setup import install_stockfish

    exe = install_stockfish(variant=variant, version=version)
    console.print(f"[green]Stockfish ready at {exe}[/green]")


@app.command(name="analyze-cache")
def analyze_cache_cmd(
    games_parquet: Path = typer.Option(
        Path("cache/games.parquet"), "--games", "-g"
    ),
    depths: str = typer.Option("5,10,15,20", "--depths"),
    multipv: int = typer.Option(5, "--multipv"),
    only_mine: bool = typer.Option(True, "--only-mine/--all"),
    max_positions: Optional[int] = typer.Option(
        None, "--max-positions", help="Cap positions for a quick checkpoint"
    ),
) -> None:
    """Engine layer checkpoint: analyze every (or only my) move's `fen_before` at
    each requested depth with `multipv` lines. Cache-hits print fast on re-run."""
    import time

    import pandas as pd
    from rich.progress import (
        BarColumn,
        Progress,
        SpinnerColumn,
        TextColumn,
        TimeElapsedColumn,
    )

    from chess_analyzer.engine.cache import AnalysisCache
    from chess_analyzer.engine.multipv import analyse_multipv
    from chess_analyzer.engine.pool import StockfishPool

    df = pd.read_parquet(games_parquet)
    if only_mine:
        df = df[df["is_mine"]].copy()
    fens = df["fen_before"].drop_duplicates().tolist()
    if max_positions:
        fens = fens[:max_positions]
    depth_list = [int(d) for d in depths.split(",")]

    console.print(
        f"Analyzing [bold]{len(fens)}[/bold] unique positions × "
        f"{len(depth_list)} depths × multipv={multipv}"
    )

    pool = StockfishPool()
    console.print(f"  engine: [cyan]{pool.engine_id_name}[/cyan]  workers={pool.n_workers}")
    cache = AnalysisCache(sf_version=pool.engine_id_name)
    before = cache.stats()["entries"]

    jobs = [(fen, d) for fen in fens for d in depth_list]

    started = time.perf_counter()
    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total}"),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("engine", total=len(jobs))

            def work(engine, item):
                fen, d = item
                analyse_multipv(engine, cache, fen, depth=d, multipv=multipv)
                return True

            for _ in pool.map_jobs(work, jobs, on_progress=lambda: progress.advance(task)):
                pass
    finally:
        pool.close()

    elapsed = time.perf_counter() - started
    after = cache.stats()["entries"]
    console.print(
        f"[bold]Done[/bold] in {elapsed:.1f}s. "
        f"Cache: {before} → {after} entries (+{after-before})."
    )


@app.command()
def detect(
    games_parquet: Path = typer.Option(
        Path("cache/games.parquet"), "--games", "-g"
    ),
    out: Path = typer.Option(Path("cache/errors.json"), "--out", "-o"),
    skip_pruning: bool = typer.Option(False, "--skip-pruning"),
    skip_horizon: bool = typer.Option(False, "--skip-horizon"),
    skip_plan: bool = typer.Option(False, "--skip-plan"),
) -> None:
    """Run the three §4 detectors on a parquet of games and emit errors.json."""
    import json
    import time

    import pandas as pd

    from chess_analyzer.detectors import (
        detect_horizon_errors,
        detect_plan_drift_errors,
        detect_pruning_errors,
    )
    from chess_analyzer.engine.cache import AnalysisCache
    from chess_analyzer.engine.pool import StockfishPool

    df = pd.read_parquet(games_parquet)
    pool = StockfishPool()
    console.print(f"Engine: [cyan]{pool.engine_id_name}[/cyan]")
    cache = AnalysisCache(sf_version=pool.engine_id_name)

    all_errors: list[dict] = []
    try:
        if not skip_pruning:
            t = time.perf_counter()
            errs = detect_pruning_errors(df, pool, cache)
            console.print(
                f"[green]pruning[/green]: {len(errs)} errors in "
                f"{time.perf_counter()-t:.1f}s"
            )
            all_errors.extend(e.model_dump(mode="json") for e in errs)
        if not skip_horizon:
            t = time.perf_counter()
            errs = detect_horizon_errors(df, pool, cache)
            console.print(
                f"[green]horizon[/green]: {len(errs)} errors in "
                f"{time.perf_counter()-t:.1f}s"
            )
            all_errors.extend(e.model_dump(mode="json") for e in errs)
        if not skip_plan:
            t = time.perf_counter()
            errs = detect_plan_drift_errors(df, cache)
            console.print(
                f"[green]plan_drift[/green]: {len(errs)} errors in "
                f"{time.perf_counter()-t:.1f}s"
            )
            all_errors.extend(e.model_dump(mode="json") for e in errs)
    finally:
        pool.close()

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(all_errors, indent=2, default=str), encoding="utf-8")
    console.print(f"Wrote [bold]{len(all_errors)}[/bold] errors → {out}")


@app.command()
def aggregate(
    games_parquet: Path = typer.Option(Path("cache/games.parquet"), "--games", "-g"),
    errors_json: Path = typer.Option(Path("cache/errors.json"), "--errors", "-e"),
    out_dir: Path = typer.Option(Path("cache"), "--out-dir"),
    top_n: int = typer.Option(10, "--top-n"),
) -> None:
    """Aggregate detected errors into patterns + scorecard + stats."""
    import json

    import pandas as pd
    from pydantic import TypeAdapter

    from chess_analyzer.aggregate.patterns import build_patterns
    from chess_analyzer.aggregate.scorecard import compute_scorecard
    from chess_analyzer.aggregate.stats import compute_stats
    from chess_analyzer.models import ErrorRecord

    df = pd.read_parquet(games_parquet)
    raw = json.loads(errors_json.read_text(encoding="utf-8"))
    ta = TypeAdapter(list[ErrorRecord])
    errors = ta.validate_python(raw)

    patterns = build_patterns(errors, top_n=top_n)
    scorecard = compute_scorecard(df, errors)
    stats = compute_stats(df, errors)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "patterns.json").write_text(
        json.dumps([p.model_dump(mode="json") for p in patterns], indent=2),
        encoding="utf-8",
    )
    (out_dir / "scorecard.json").write_text(
        json.dumps(scorecard.model_dump(mode="json"), indent=2), encoding="utf-8"
    )
    (out_dir / "stats.json").write_text(
        json.dumps(stats, indent=2, default=str), encoding="utf-8"
    )

    table = Table(title="Scorecard (0-100, higher = better)")
    table.add_column("Dimension")
    table.add_column("Score", justify="right")
    sc = scorecard.model_dump()
    for k, v in sc.items():
        table.add_row(k.replace("_", " ").title(), f"{v:.0f}")
    console.print(table)

    table = Table(title=f"Top {len(patterns)} patterns")
    table.add_column("#", justify="right")
    table.add_column("Name")
    table.add_column("Type")
    table.add_column("Freq", justify="right")
    table.add_column("Mean sev (cp)", justify="right")
    for i, p in enumerate(patterns, 1):
        table.add_row(
            str(i), p.name, p.error_type.value, str(p.frequency), f"{p.mean_severity_cp:.0f}"
        )
    console.print(table)
    console.print(f"Wrote patterns / scorecard / stats → [bold]{out_dir}[/bold]")


@app.command()
def coach(
    patterns_json: Path = typer.Option(Path("cache/patterns.json"), "--patterns"),
    errors_json: Path = typer.Option(Path("cache/errors.json"), "--errors"),
    out: Path = typer.Option(Path("cache/patterns_coached.json"), "--out"),
    model: Optional[str] = typer.Option(
        None, "--model", help="Override OPENROUTER_MODEL"
    ),
    on_error: str = typer.Option(
        "skip", "--on-error", help="skip | raise on LLM failures"
    ),
) -> None:
    """Send each pattern's representative errors to the LLM and fill
    name/misconception/drill."""
    import json

    from pydantic import TypeAdapter

    from chess_analyzer.coaching import OpenRouterClient, ResponseCache, coach_patterns
    from chess_analyzer.models import ErrorRecord, Pattern

    raw_patterns = json.loads(patterns_json.read_text(encoding="utf-8"))
    raw_errors = json.loads(errors_json.read_text(encoding="utf-8"))
    pat_ta = TypeAdapter(list[Pattern])
    err_ta = TypeAdapter(list[ErrorRecord])
    patterns = pat_ta.validate_python(raw_patterns)
    errors = err_ta.validate_python(raw_errors)

    cache = ResponseCache()
    try:
        client = OpenRouterClient(model=model, cache=cache)
    except Exception as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1)
    console.print(
        f"Coaching {len(patterns)} patterns via [cyan]{client.model}[/cyan] "
        f"@ {client.base_url}"
    )

    coach_patterns(patterns, errors, client=client, on_error=on_error)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps([p.model_dump(mode="json") for p in patterns], indent=2),
        encoding="utf-8",
    )

    table = Table(title="Coached patterns")
    table.add_column("#", justify="right")
    table.add_column("Name")
    table.add_column("Misconception", overflow="fold")
    for i, p in enumerate(patterns, 1):
        table.add_row(str(i), p.name, p.misconception or "—")
    console.print(table)
    console.print(f"Wrote → [bold]{out}[/bold]")

    # Cost tracking.
    from chess_analyzer.coaching.ledger import append_run, totals

    usage = client.usage.summary()
    ut = Table(title="LLM usage this run")
    ut.add_column("metric")
    ut.add_column("value", justify="right")
    ut.add_row("Calls", str(usage["calls"]))
    ut.add_row("Cache hits", str(usage["cache_hits"]))
    ut.add_row("Input tokens", f"{usage['input_tokens']:,}")
    ut.add_row("Output tokens", f"{usage['output_tokens']:,}")
    ut.add_row("Total tokens", f"{usage['total_tokens']:,}")
    cost_str = (
        f"${usage['cost_usd']:.6f}"
        if usage["cost_known"]
        else f"${usage['cost_usd']:.6f} (partial — unknown model price)"
    )
    ut.add_row("Estimated cost", cost_str)
    console.print(ut)

    ledger_path = Path("cache/cost_ledger.json")
    append_run(ledger_path, model=client.model, usage=usage, label="coach")
    tot = totals(ledger_path)
    console.print(
        f"[dim]Cumulative across {tot['runs']} runs: "
        f"{tot['total_tokens']:,} tokens, ${tot['cost_usd']:.4f}[/dim]"
    )


@app.command()
def report(
    user: str = typer.Option(..., "--user", "-u"),
    source: str = typer.Option("lichess", "--source"),
    games_parquet: Path = typer.Option(Path("cache/games.parquet"), "--games"),
    errors_json: Path = typer.Option(Path("cache/errors.json"), "--errors"),
    patterns_json: Path = typer.Option(
        Path("cache/patterns_coached.json"),
        "--patterns",
        help="Use coached patterns if present; falls back to patterns.json",
    ),
    scorecard_json: Path = typer.Option(Path("cache/scorecard.json"), "--scorecard"),
    out: Path = typer.Option(Path("cache/report.md"), "--out"),
) -> None:
    """Render a Markdown report from the JSON outputs."""
    import json

    import pandas as pd
    from pydantic import TypeAdapter

    from chess_analyzer.models import ErrorRecord, Pattern, Scorecard
    from chess_analyzer.report import render_markdown_report

    df = pd.read_parquet(games_parquet)
    games_analyzed = df["game_id"].nunique()

    # Patterns: prefer coached, fall back to raw.
    if not patterns_json.exists() and Path("cache/patterns.json").exists():
        patterns_json = Path("cache/patterns.json")
    pats = TypeAdapter(list[Pattern]).validate_python(
        json.loads(patterns_json.read_text(encoding="utf-8"))
    )
    errs = TypeAdapter(list[ErrorRecord]).validate_python(
        json.loads(errors_json.read_text(encoding="utf-8"))
    )
    sc = Scorecard.model_validate(json.loads(scorecard_json.read_text(encoding="utf-8")))

    md = render_markdown_report(
        user=user,
        source=source,
        games_analyzed=games_analyzed,
        scorecard=sc,
        patterns=pats,
        errors=errs,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    console.print(f"Wrote Markdown report → [bold]{out}[/bold] ({len(md)} chars)")


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8000, "--port"),
) -> None:
    """Run the FastAPI web app (Phase 6)."""
    try:
        from chess_analyzer.web import api  # noqa: F401
    except ModuleNotFoundError:
        console.print(
            "[yellow]Web UI is not built yet (Phase 6 pending).[/yellow]\n"
            "For now use the CLI: [bold]ingest → detect → aggregate[/bold]."
        )
        raise typer.Exit(code=1)
    import uvicorn

    uvicorn.run("chess_analyzer.web.api:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
