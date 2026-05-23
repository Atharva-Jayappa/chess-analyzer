"""Long-lived Stockfish process pool.

We can't easily pickle `chess.engine.SimpleEngine` across processes, so the pool
holds one engine per worker *thread* and serializes calls per engine. CPU work
in Stockfish itself runs in subprocesses (the SF binary) so the GIL is not the
bottleneck — Python is just shovelling UCI lines.

For most analysis workloads this is plenty. If we ever want true multiprocess
parallelism we can switch to `concurrent.futures.ProcessPoolExecutor` with a
per-worker engine initializer.
"""
from __future__ import annotations

import os
import threading
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterable, Iterator, TypeVar

import chess
import chess.engine

from chess_analyzer.engine.locate import locate_stockfish

T = TypeVar("T")
R = TypeVar("R")
ItemT = TypeVar("ItemT")


class _EngineSlot:
    def __init__(self, binary_path: Path, options: dict[str, int | str]) -> None:
        self.engine = chess.engine.SimpleEngine.popen_uci(str(binary_path))
        if options:
            self.engine.configure({k: v for k, v in options.items()})
        self.lock = threading.Lock()
        self.id_name: str = self.engine.id.get("name", "unknown")

    def close(self) -> None:
        try:
            self.engine.quit()
        except Exception:
            pass


class StockfishPool:
    def __init__(
        self,
        n_workers: int | None = None,
        options: dict[str, int | str] | None = None,
        binary_path: Path | None = None,
    ) -> None:
        self.binary_path = binary_path or locate_stockfish()
        # Per-engine Threads option default 1; we get parallelism from the pool.
        opts: dict[str, int | str] = {"Threads": 1, "Hash": 64}
        if options:
            opts.update(options)
        self.options = opts
        self.n_workers = n_workers or max(1, (os.cpu_count() or 2) - 1)
        self._slots: list[_EngineSlot] = [
            _EngineSlot(self.binary_path, self.options) for _ in range(self.n_workers)
        ]
        self._available = list(range(self.n_workers))
        self._avail_cv = threading.Condition()
        self._executor = ThreadPoolExecutor(max_workers=self.n_workers)
        # Detect "id name" for cache versioning.
        self.engine_id_name = self._slots[0].id_name

    def close(self) -> None:
        self._executor.shutdown(wait=True)
        for s in self._slots:
            s.close()

    @contextmanager
    def _acquire_slot(self) -> Iterator[_EngineSlot]:
        with self._avail_cv:
            while not self._available:
                self._avail_cv.wait()
            idx = self._available.pop()
        try:
            yield self._slots[idx]
        finally:
            with self._avail_cv:
                self._available.append(idx)
                self._avail_cv.notify()

    def run(self, fn: Callable[[chess.engine.SimpleEngine], T]) -> T:
        """Run `fn(engine)` on the next free engine. Blocks until one is free."""
        with self._acquire_slot() as slot:
            with slot.lock:
                return fn(slot.engine)

    def submit(
        self, fn: Callable[[chess.engine.SimpleEngine], T]
    ) -> "Future[T]":
        return self._executor.submit(self.run, fn)

    def map_jobs(
        self,
        fn: Callable[[chess.engine.SimpleEngine, ItemT], R],
        items: Iterable[ItemT],
        *,
        on_progress: Callable[[], None] | None = None,
    ) -> Iterator[R]:
        """Run `fn(engine, item)` for each item across the pool in parallel.

        Each worker holds one engine slot for the duration of its `fn` call so
        all of a single item's UCI calls go to the same engine (search-tree
        warmup, hash table reuse). `on_progress` fires once per completed item.
        Yields results in completion order.
        """
        def worker(item: ItemT) -> R:
            return self.run(lambda engine: fn(engine, item))

        futures = [self._executor.submit(worker, it) for it in items]
        for fut in as_completed(futures):
            try:
                yield fut.result()
            finally:
                if on_progress is not None:
                    on_progress()

    def __enter__(self) -> "StockfishPool":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
