"""Session event log: every engine event is written as one JSON line with a session timestamp."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

Listener = Callable[[dict[str, Any]], None]


class EventLog:
    def __init__(self, path: Path | None, t0_ns: int | None = None):
        self.t0_ns = t0_ns if t0_ns is not None else time.monotonic_ns()
        self._f = open(path, "a", encoding="utf-8") if path else None
        self._listeners: list[Listener] = []

    def now(self) -> float:
        """Seconds since session start (monotonic clock)."""
        return (time.monotonic_ns() - self.t0_ns) / 1e9

    def subscribe(self, listener: Listener) -> None:
        self._listeners.append(listener)

    def emit(self, type_: str, **data: Any) -> dict[str, Any]:
        rec = {"t": round(self.now(), 4), "type": type_, **data}
        if self._f:
            self._f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self._f.flush()
        for listener in self._listeners:
            listener(rec)
        return rec

    def close(self) -> None:
        if self._f:
            self._f.close()
            self._f = None


def read_events(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
