"""Find a usable Stockfish binary on this machine."""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path


def _candidate_paths() -> list[Path]:
    out: list[Path] = []
    env = os.environ.get("STOCKFISH_PATH")
    if env:
        out.append(Path(env))
    # Local install (preferred — installed by `chess-analyzer setup stockfish`).
    local = Path("bin") / "stockfish"
    if sys.platform.startswith("win"):
        out.append(local / "stockfish.exe")
        out.append(local / "stockfish-windows-x86-64-avx2.exe")
    else:
        out.append(local / "stockfish")
    # System PATH.
    which = shutil.which("stockfish")
    if which:
        out.append(Path(which))
    return out


def locate_stockfish() -> Path:
    for cand in _candidate_paths():
        if cand and cand.exists() and cand.is_file():
            return cand.resolve()
    raise FileNotFoundError(
        "Stockfish binary not found. Set STOCKFISH_PATH or run: "
        "`python -m chess_analyzer setup stockfish`"
    )
