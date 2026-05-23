# Claude Code Prompt: Personal Chess Pattern Analyzer

> **How to use:** paste this entire file into Claude Code as your initial instruction. The phased plan tells CC how to build incrementally with checkpoints. Don't skip the "Research tasks" section — CC should run those before coding.

---

## 1. TL;DR (read this first)

Build me a **local CLI tool** in Python that ingests 30–100 of my chess games from Lichess or Chess.com and produces a structured report identifying **patterns in my decision-making errors** — not just "you blundered on move 23."

The output I care about is the **why**: which classes of mistakes I repeat, in which positions, and what to drill.

I am an AI Engineer. Write idiomatic, typed Python. Use pandas for aggregation, pydantic for data models. No web UI in v1 — Markdown + JSON reports only.

---

## 2. About me (player profile — bake this into prompts to the LLM layer)

- **Strength:** casual, decent on general principles
- **Weakness 1 — pruning errors (the BIG one):** I look at a move, dismiss it as bad, and only later realize it was the right move. Or the opposite — I play something I "saw" but didn't calculate deeply enough.
- **Weakness 2 — middlegame plans:** I survive the opening fine, then drift. No clear plan in non-tactical positions.
- **Weakness 3 — calculation horizon:** I evaluate shallow.

The whole tool exists to surface these three things at scale. Generic eval-drop analyzers don't.

---

## 3. What this tool is NOT (anti-goals)

Do not build any of these. Lichess and Chess.com already do them:

- ❌ Single-game move-by-move annotation
- ❌ "Accuracy score" per game
- ❌ Opening explorer / book deviation tracker as a primary feature
- ❌ Engine eval graph
- ❌ Pretty web frontend

If you find yourself building any of these, stop and re-read this section.

---

## 4. The three core detection algorithms

This is the heart of the tool. Each of my three weaknesses gets a dedicated detector. Implement them as separate modules.

### 4A. Pruning Error Detector  *(false negative — "I saw it and dismissed it")*

**Concept:** A move I likely considered but rejected, which was actually good.

**Algorithm per position:**
1. Run Stockfish at **depth 20, multipv=5** → ground truth top 5 moves with evals
2. Run Stockfish at **depth 6, multipv=5** → "what looks tempting at a glance"
3. Build the **candidate set** = union of:
   - All Captures, Checks, and Threats (use `python-chess` to enumerate; threats = moves that attack a piece of higher value than the attacker)
   - Top 5 shallow-depth moves
   - The move I actually played
4. For each move in the candidate set, get its true eval at depth 20
5. **Flag a pruning error if:**
   - `best_candidate_eval - played_move_eval > 0.5` (50 centipawns)
   - `best_candidate ≠ played_move`
   - `best_candidate` was in the candidate set (i.e., I "should have seen it")
6. **Severity** = eval gap; **"obviousness"** = how shallow Stockfish ranks the missed move (depth-6 rank 1 = very obvious miss, rank 5 = subtle)

Output per error: FEN, played move, missed move, eval gap, obviousness rank, move number, time spent.

### 4B. Horizon Error Detector  *(false positive — "I played it, didn't calc deep enough")*

**Concept:** A move that looks good shallow but is actually bad.

**Algorithm per position (only for moves I played):**
1. Eval my move at **depths 5, 10, 15, 20**
2. Compute `horizon_drop = eval_at_depth_5 - eval_at_depth_20`
3. **Flag a horizon error if `horizon_drop > 1.0`** (move looked +1 better shallow than it really is)
4. Record **`trap_depth`** — the depth at which the truth emerges (the first depth where eval drops below shallow_eval - 0.5)

Output: FEN, played move, eval-by-depth curve, trap depth, what the refutation was (extract from depth-20 PV after my move).

**Why this matters:** if my trap depth is consistently 8–10 ply, I need to train calculation to that depth specifically. That's actionable.

### 4C. Plan Coherence Detector  *(middlegame drift)*

**Concept:** In quiet middlegame positions, am I following a coherent plan or shuffling pieces?

**Algorithm:**
1. Identify **middlegame positions** = piece count 10–28, move number ≥ 10, no forced tactics (eval stable within ±0.5 over last 3 plies)
2. For each middlegame position, extract **pawn structure features:**
   - Pawn skeleton hash (file-by-file pawn presence per color)
   - Open/half-open/closed files
   - Isolated/doubled/passed/backward pawns
   - Pawn breaks available
3. Classify into known structure types — see Research Task R1 below
4. Build **piece-activity trajectory** over 5-move windows: are my pieces moving toward better squares (Stockfish's evaluation of piece placement) or shuffling?
5. **Flag plan-less play if:**
   - Same piece moves 2+ times in 5 moves without capture/check/threat
   - No pawn break attempted in 8+ moves while position calls for one (LLM layer judges this)
   - Eval drifts down 0.3+ over 5 moves with no tactical reason

Output: FEN of start of drift, structure type, what the "book plan" is for this structure, what I did instead.

---

## 5. Supporting analyses (build after the three above work)

Lower priority but useful. Implement as separate modules:

- **Time-blunder correlation:** are my errors clustered in <5s moves (autopilot) or >2min moves (calc breakdown)? Use clock data from PGN.
- **Tactical motif tagger:** for every blunder/horizon error, classify the missed/walked-into tactic using `python-chess` board introspection: hanging pieces, forks, pins, skewers, discovered attacks, back-rank, overloaded defenders. Aggregate to find my weakest motif.
- **Opening-to-middlegame handoff:** after my book moves end (use ECO depth), is the eval-loss per move higher than average? Identifies openings where I "know the moves but not the ideas."
- **Color asymmetry:** all of the above split by White vs Black.

---

## 6. Tech stack (use exactly this)

```
Python 3.11+
python-chess >= 1.999  # PGN parsing, board ops, engine UCI
stockfish  # binary, install via package manager; verify path
berserk    # Lichess API client (official)
httpx      # for Chess.com public API (no auth needed for public games)
pandas     # aggregation
pydantic v2  # data models
typer      # CLI
rich       # terminal output, progress bars
anthropic  # Claude API for the coaching layer (assume ANTHROPIC_API_KEY in env)
```

**Stockfish call pattern** (this is the gotcha — `engine.analyse` ignores multipv, use `engine.analysis`):

```python
import chess.engine
with chess.engine.SimpleEngine.popen_uci("stockfish") as engine:
    # WRONG — multipv silently ignored
    # info = engine.analyse(board, chess.engine.Limit(depth=20), multipv=5)
    
    # RIGHT — for multipv use the streaming API
    with engine.analysis(board, chess.engine.Limit(depth=20), multipv=5) as analysis:
        for info in analysis:
            if info.get("depth", 0) >= 20:
                break
        lines = analysis.multipv  # list of 5 lines
```

Verify this before writing the rest of the engine module.

---

## 7. Architecture

```
chess_analyzer/
├── ingest/
│   ├── lichess.py        # berserk wrapper, bulk export with evals+clocks
│   ├── chesscom.py       # httpx, public archives endpoint
│   └── pgn_loader.py     # local .pgn files
├── engine/
│   ├── stockfish_pool.py # process pool for parallel analysis (N workers)
│   ├── multidepth.py     # eval-by-depth curve for one position
│   └── multipv.py        # candidate enumeration
├── detectors/
│   ├── pruning.py        # §4A
│   ├── horizon.py        # §4B
│   └── plan.py           # §4C
├── features/
│   ├── pawn_structure.py # skeleton hash, structure classifier
│   ├── tactics.py        # motif tagger
│   └── phase.py          # opening/middle/endgame boundaries
├── aggregate/
│   ├── patterns.py       # cross-game grouping, frequency, severity
│   └── stats.py          # color split, time control split, etc.
├── coaching/
│   └── claude_layer.py   # send error clusters to Claude API, get drill recs
├── report/
│   ├── markdown.py
│   └── json_export.py
├── cli.py
├── models.py             # pydantic schemas (Game, Move, Error, Pattern)
└── cache/                # store engine analyses by position hash — expensive to redo
```

**Cache aggressively.** Engine analysis is the expensive part. Hash by (FEN, depth, multipv) and persist to SQLite. A 60-game corpus may be 5000 positions × 4 depth levels × 5 multipv = 100k engine calls. Without cache, this is hours; with cache, subsequent runs are seconds.

---

## 8. Phased build plan (do these in order, checkpoint after each)

### Phase 0 — Research (do BEFORE coding, see §10)

### Phase 1 — Ingest + parse
- Implement Lichess + Chess.com ingest
- Parse PGN with clocks and existing evals
- pydantic `Game` and `Move` models
- **Checkpoint:** `python -m chess_analyzer ingest --source lichess --user <me> --max 50` produces `games.parquet` with one row per move.

### Phase 2 — Engine layer
- Stockfish pool with N=cpu_count workers
- Verify multipv works (see §6 gotcha)
- SQLite cache keyed on `(fen, depth, multipv)`
- **Checkpoint:** analyze 50 games at depths {5, 10, 15, 20} multipv=5 in reasonable time; second run hits cache and finishes in <30s.

### Phase 3 — Detectors
- Build §4A, §4B, §4C one at a time
- For each: write a unit test on a hand-picked position where the error type is known
- **Checkpoint:** detectors emit `Error` records with FEN, type, severity, context.

### Phase 4 — Aggregation
- Group errors by: motif, opening, structure, phase, color, time-bucket
- Compute frequency, mean severity, trend over time
- **Checkpoint:** `patterns.json` listing top 10 recurring error patterns.

### Phase 5 — Coaching layer (Claude API)
- For each top-N pattern, send a cluster of 3–5 representative FENs + my moves + engine truth to Claude
- Prompt Claude to: (a) name the pattern in plain English, (b) explain the underlying misconception, (c) suggest a concrete drill or study topic
- **Checkpoint:** Markdown report reads like a coach wrote it, not a tool dumped JSON.

### Phase 6 — Report
- Markdown with: executive summary → top 5 patterns → drill plan → appendix of every error with FEN + Lichess analysis link
- JSON export for downstream tooling

---

## 9. Output spec (the Markdown report)

Section order:

1. **Headline numbers** — games analyzed, error count by type, accuracy by phase
2. **Your top 3 leak patterns** — name, frequency, example positions (FEN + Lichess link), the misconception
3. **Pruning error analysis** — what classes of moves I dismiss (e.g., "queen sacrifices for attack", "quiet positional moves", "backward retreats")
4. **Horizon error analysis** — my average trap depth, structure types where it's worst
5. **Middlegame plan analysis** — pawn structures I drift in
6. **Color asymmetry** — White vs Black differences
7. **Drill plan** — concrete: "Drill X tactical motif on Lichess puzzles", "Study structure Y in Chessable course Z", "Calculate to depth N on candidate moves before playing"
8. **Appendix** — every flagged position with FEN, my move, best move, eval, Lichess analysis URL

Keep prose tight. ADHD-friendly: short paragraphs, headers, bullets, no walls of text.

---

## 10. Research tasks (do these BEFORE / DURING coding)

CC: actually run these. Don't guess.

- **R1 — Pawn structure taxonomy:** find a citeable taxonomy of common middlegame pawn structures (IQP, Carlsbad, Maroczy, Boleslavsky hole, French chain, Stonewall, Hedgehog, etc.). For each, summarize the standard plans. Use this as a lookup table in `pawn_structure.py`. Look at Soltis "Pawn Structure Chess" or Andy Soltis's structure list as a starting reference.
- **R2 — Chess.com API:** confirm the public archives endpoint (`https://api.chess.com/pub/player/{user}/games/{YYYY}/{MM}`) — no auth, returns JSON with PGN per game. Check rate limits.
- **R3 — Lichess eval reuse:** Lichess returns `[%eval ...]` annotations in PGN if the game was server-analyzed. Reuse these to skip Stockfish where available — huge speedup.
- **R4 — Threat enumeration:** `python-chess` doesn't have a built-in "threats" generator. Implement one: for each legal move, check if the destination square attacks a piece of higher value than the moving piece, or attacks an undefended piece. Validate on a few tactical positions.
- **R5 — Stockfish version:** confirm Stockfish 16+ behavior on multipv at low depths; ensure depth 5 actually returns 5 lines and not fewer.
- **R6 — Cache invalidation:** if Stockfish version changes, cache is stale. Include engine version in cache key.

---

## 11. Quality bar

- All public functions typed with proper hints
- pydantic models for every data structure that crosses module boundaries
- Unit tests for each detector on at least 3 hand-picked positions
- A `--smoke-test` CLI flag that runs on 3 bundled sample games end-to-end in under 2 minutes
- No `print()` for user output — use `rich`

---

## 12. Final instruction to CC

Start by reading §10 research tasks. Then propose the data models (§7) and confirm with me before writing the ingest layer. Build phase-by-phase per §8, and stop at each checkpoint for verification.

Do not skip ahead to the report layer. The detectors in §4 are the entire point of this tool — if they don't work, nothing else matters.
