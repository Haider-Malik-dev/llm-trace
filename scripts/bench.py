"""Time added per span: a traced no-op against a plain one, including the SQLite writes."""

from __future__ import annotations

import statistics
import tempfile
import time
from pathlib import Path

from llmtrace import Tracer

TRACES = 500
CHILDREN = 9
ROUNDS = 7


def plain() -> None:
    pass


def main() -> None:
    spans = TRACES * (CHILDREN + 1)
    per_span = []
    with tempfile.TemporaryDirectory() as folder:
        for i in range(ROUNDS):
            tracer = Tracer(Path(folder) / f"{i}.sqlite3")
            traced = tracer.trace(plain)
            started = time.perf_counter()
            for _ in range(TRACES):
                with tracer.span("root"):
                    for _ in range(CHILDREN):
                        traced()
            tracer.flush()
            with_tracing = time.perf_counter() - started
            tracer.close()

            started = time.perf_counter()
            for _ in range(spans):
                plain()
            without = time.perf_counter() - started
            per_span.append((with_tracing - without) / spans * 1e6)
    print(f"{spans:,} spans per round, {ROUNDS} rounds, {CHILDREN + 1} spans per trace")
    print(
        f"added per span: median {statistics.median(per_span):.0f} µs, "
        f"range {min(per_span):.0f} to {max(per_span):.0f} µs"
    )


if __name__ == "__main__":
    main()
