# chess-analyzer

> Personal chess pattern analyzer. Finds the three classes of decision-making errors that generic engines won't surface, clusters them into recurring leak patterns, and (optionally) sends each cluster to an LLM coach for a misconception + drill recommendation.

Built around three custom detectors:

- **Pruning errors** — moves you likely *considered and dismissed* that were actually the best (capture/check/threat + top-shallow candidate set, verified at depth 18).
- **Horizon errors** — moves that looked good at shallow depth but tank deeper, with an explicit "trap depth" recovered from a 5/10/14/18 eval ladder.
- **Plan drift** — quiet middlegame windows where you shuffle pieces or miss the standard pawn break for the structure (Soltis-style taxonomy: IQP, Carlsbad, Maroczy, French chain, Stonewall, Hedgehog, KID chain, …).

What this is **not**: another single-game move annotator, accuracy %, opening explorer, or eval graph. Lichess and Chess.com already do those. This tool is for asking *which classes of mistakes do I repeat, in which positions, and what should I drill*.

## Quick start

### 1. Install

```bash
git clone https://github.com/Atharva-Jayappa/chess-analyzer.cd chess-analyzer
pip install -e .
```

Python 3.11+ required.

### 2. Get Stockfish

```bash
python -m chess_analyzer setup-stockfish
```

On Windows, downloads the latest official Stockfish AVX2 build (~77 MB) to `./bin/stockfish/`. On macOS/Linux, install via your package manager and either expose it on `PATH` or set `STOCKFISH_PATH`.

### 3. Run

**Web UI (recommended):**

```bash
chess-analyzer serve
# open http://127.0.0.1:8000
```

Enter your Lichess or Chess.com username, optionally tick "Add LLM coaching" with an OpenRouter key, hit Analyze. Status view shows live per-stage progress; report view has scorecard + collapsible pattern cards + an error appendix with both-arrow board comparisons. A **Story mode** button opens a Spotify-Wrapped-style slideshow through your top patterns.

**CLI (scripting / one-shot):**

```bash
chess-analyzer ingest   --source lichess --user YOUR_NAME --max 30
chess-analyzer detect
chess-analyzer aggregate
chess-analyzer coach              # optional, needs OPENROUTER_API_KEY
chess-analyzer report --user YOUR_NAME
# → cache/report.md
```

## LLM coaching (optional)

Set in your shell, or paste into the form's "Add LLM coaching" panel:

```bash
export OPENROUTER_API_KEY=sk-or-...
export OPENROUTER_MODEL=deepseek/deepseek-chat   # or any OpenRouter slug
```

Each top pattern gets ~1 short call; ~5–10 K tokens per full report. Cost is tracked per run and surfaced in the UI's top-right chip plus a persistent `cache/cost_ledger.json`. Auto-retries on the common `response_format: json_object` empty-content case; failed patterns are tagged with an explicit `coaching_status` and a one-click **Retry coaching** button only re-runs the misses (cache hits stay free).

## How it works

```
ingest/         Lichess / Chess.com / local PGN  → parquet (1 row per ply)
engine/         StockfishPool + SQLite analysis cache + mate-aware scoring
detectors/      pruning · horizon · plan       (parallel, hash-aware)
features/       threats · tactics motif tagger · pawn structure · phase
aggregate/      patterns (cross-slice clustering, membership-dedupe)
                stats   (time-bucket, color asymmetry, opening handoff)
                scorecard (6 normalized 0–100 scores)
coaching/       OpenRouter client · prompt cache · token usage + cost ledger
report/         Markdown renderer with Lichess analysis links
web/            FastAPI + jobs queue + vanilla-JS SPA + SVG board endpoint
```

The expensive part (Stockfish) is cached aggressively in SQLite keyed by `sha256(fen | depth | multipv | sf_version | options_hash)` so re-runs and incremental analyses are near-instant. A 60-game corpus is ~10–15 minutes cold on a modern laptop, seconds warm.

## Performance notes

- StockfishPool runs `cpu_count − 1` engines in parallel via a `ThreadPoolExecutor`; each worker holds one engine slot for the full pipeline of one position (so hash-table state stays useful).
- Pruning is two-pass: cheap depth-12 multipv-1 prefilter, then full depth-18 multipv-5 only on suspects with > 30 cp gap. Roughly 4× cheaper than the naive approach with no quality loss.
- Lichess `[%eval]` and `[%clk]` PGN annotations are reused where present, skipping Stockfish work.

## Tests

```bash
pip install pytest
python -m pytest
```

43 tests across phase classifier, threat enumeration, tactics motif tagger, pawn-structure classifier, mate-aware scoring, aggregation, coaching parser, and live-engine detectors. The engine-using tests skip cleanly if Stockfish isn't installed.

## License

[MIT](LICENSE).
