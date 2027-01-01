"""One SQLite table of finished spans."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterable
from contextlib import closing, suppress
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS spans (
    span_id     TEXT PRIMARY KEY,
    trace_id    TEXT NOT NULL,
    parent_id   TEXT,
    name        TEXT NOT NULL,
    kind        TEXT NOT NULL,
    start_ns    INTEGER NOT NULL,
    duration_ns INTEGER NOT NULL,
    error       TEXT,
    attributes  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS spans_by_trace ON spans (trace_id, start_ns);
CREATE INDEX IF NOT EXISTS roots_by_time ON spans (start_ns) WHERE parent_id IS NULL;
"""

# A write happens inside the traced app and holds it up. Spans that miss their turn are written
# with the next ones, so only the last write, on closing, is worth a longer wait.
WRITE_WAIT_MS = 100
CLOSE_WAIT_MS = 2_000

# The API counts the cached parts of a prompt apart from the rest.
PROMPT = ("input_tokens", "cache_read_tokens", "cache_write_tokens")

COLUMNS = "span_id, trace_id, parent_id, name, kind, start_ns, duration_ns, error, attributes"

# A streamed call is written when it opens and again when it ends.
WRITE = f"""
INSERT INTO spans ({COLUMNS}) VALUES (?,?,?,?,?,?,?,?,?)
ON CONFLICT (span_id) DO UPDATE SET
    duration_ns = excluded.duration_ns, error = excluded.error, attributes = excluded.attributes
"""


class TraceNotFound(LookupError):
    """No trace has this id, or the shortened id matches more than one."""


class Store:
    """Safe to share between threads: every use of the connection holds the lock."""

    def __init__(self, path: Path | str) -> None:
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False, timeout=10)
        self._db.row_factory = sqlite3.Row
        with self._lock, self._db:
            self._db.execute("PRAGMA journal_mode = WAL")
            self._db.execute("PRAGMA synchronous = NORMAL")
            self._db.executescript(SCHEMA)
        self.wait_for_lock(WRITE_WAIT_MS)

    def wait_for_lock(self, milliseconds: int) -> None:
        """How long a write may wait while another program writes to the file."""
        with self._lock:
            self._db.execute(f"PRAGMA busy_timeout = {milliseconds}")

    def write(self, rows: Iterable[tuple]) -> None:
        with self._lock, self._db:
            self._db.executemany(WRITE, rows)

    def _query(self, sql: str, *params: Any) -> list[dict]:
        with self._lock:
            rows = [dict(r) for r in self._db.execute(sql, params)]
        for row in rows:
            if "attributes" in row:
                row["attributes"] = json.loads(row["attributes"])
        return rows

    def traces(self, limit: int = 20) -> list[dict]:
        """The latest traces, newest first, with totals over all their spans.

        A run that is still going, or was killed, has no root span yet. Its first recorded span
        stands in for it, and ``finished`` is 0.
        """
        return self._query(
            f"""
            WITH ranked AS (
                SELECT rowid AS id, *, ROW_NUMBER() OVER (
                    PARTITION BY trace_id ORDER BY parent_id IS NOT NULL, start_ns, rowid
                ) AS place
                FROM spans
            )
            SELECT r.trace_id, r.name, r.start_ns, r.error, r.parent_id IS NULL AS finished,
                   CASE WHEN r.parent_id IS NULL THEN r.duration_ns
                        ELSE MAX(s.start_ns + s.duration_ns) - r.start_ns END AS duration_ns,
                   COUNT(*) AS spans,
                   SUM(s.error IS NOT NULL) AS failed_spans,
                   SUM(s.kind = 'llm') AS llm_calls,
                   {_sum(*PROMPT)} AS input_tokens,
                   {_sum("output_tokens")} AS output_tokens
            FROM ranked r JOIN spans s ON s.trace_id = r.trace_id
            WHERE r.place = 1
            GROUP BY r.id ORDER BY r.start_ns DESC, r.id DESC LIMIT ?
            """,
            limit,
        )

    def trace(self, trace_id: str) -> list[dict]:
        """Every span of one trace in tree order, each with its ``depth``.

        ``trace_id`` may be shortened as long as it matches one trace. ``latest`` works too.
        """
        if trace_id == "latest":
            found = self.traces(limit=1)
        else:
            found = self._query(
                "SELECT DISTINCT trace_id FROM spans WHERE substr(trace_id, 1, ?) = ? LIMIT 2",
                len(trace_id),
                trace_id,
            )
        if len(found) != 1 or not trace_id:
            raise TraceNotFound(f"{trace_id!r} matches {'several traces' if found else 'no trace'}")
        spans = self._query(
            f"SELECT {COLUMNS} FROM spans WHERE trace_id = ? ORDER BY start_ns, rowid",
            found[0]["trace_id"],
        )
        return _tree_order(spans)

    def stats(self, since_ns: int = 0) -> list[dict]:
        """Calls, failures, tokens and latency for every span name, for spans started since then."""
        rows = self._query(
            "SELECT name, kind, duration_ns, error, attributes FROM spans WHERE start_ns >= ?",
            since_ns,
        )
        groups: dict[tuple[str, str], list[dict]] = {}
        for row in rows:
            groups.setdefault((row["kind"], row["name"]), []).append(row)
        result = []
        for (kind, name), items in sorted(groups.items()):
            times = sorted(i["duration_ns"] for i in items)
            result.append(
                {
                    "kind": kind,
                    "name": name,
                    "calls": len(items),
                    "failed": sum(i["error"] is not None for i in items),
                    "p50_ns": percentile(times, 50),
                    "p95_ns": percentile(times, 95),
                    "input_tokens": sum(prompt_tokens(i["attributes"]) for i in items),
                    "output_tokens": sum(count(i["attributes"], "output_tokens") for i in items),
                }
            )
        return result

    def prune(self, before_ns: int) -> tuple[int, int]:
        """Delete the traces whose last span started before this time. Returns traces and spans.

        Deleted spans can hold prompts, so they are overwritten in the file and in the write-ahead
        log, not only marked as free space.
        """
        old = "SELECT trace_id FROM spans GROUP BY trace_id HAVING MAX(start_ns) < ?"
        self.wait_for_lock(CLOSE_WAIT_MS)
        try:
            with self._lock:
                self._db.execute("PRAGMA secure_delete = ON")
                with self._db:
                    self._db.execute("BEGIN IMMEDIATE")
                    (traces,) = self._db.execute(
                        f"SELECT COUNT(*) FROM ({old})", (before_ns,)
                    ).fetchone()
                    spans = self._db.execute(
                        f"DELETE FROM spans WHERE trace_id IN ({old})", (before_ns,)
                    ).rowcount
                with suppress(sqlite3.OperationalError):  # another program is reading the file
                    self._db.execute("VACUUM")
                self._db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        finally:
            self.wait_for_lock(WRITE_WAIT_MS)
        return traces, spans

    def close(self) -> None:
        with self._lock:
            self._db.close()


def is_trace_file(path: Path) -> bool:
    """Whether spans can be read from ``path``. Looking does not change the file."""
    try:
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=rw", uri=True)) as db:
            db.execute(f"SELECT {COLUMNS} FROM spans LIMIT 0")
    except sqlite3.DatabaseError:
        return False
    return True


def _sum(*names: str) -> str:
    counts = (f"CAST(json_extract(s.attributes, '$.{name}') AS INTEGER)" for name in names)
    return f"SUM({' + '.join(f'COALESCE({n}, 0)' for n in counts)})"


def count(attributes: dict, name: str) -> int:
    """A token count. An app that sets its own may set anything, so what is no number is 0."""
    try:
        return int(attributes.get(name) or 0)
    except (TypeError, ValueError):
        return 0


def prompt_tokens(attributes: dict) -> int:
    """The tokens of the whole prompt, with those read from and written to the prompt cache."""
    return sum(count(attributes, name) for name in PROMPT)


def percentile(ordered: list[int], p: int) -> int:
    """Nearest-rank percentile, so the answer is always a duration that happened."""
    rank = -(-p * len(ordered) // 100)
    return ordered[max(rank, 1) - 1]


def _tree_order(spans: list[dict]) -> list[dict]:
    children: dict[str | None, list[dict]] = {}
    known = {s["span_id"] for s in spans}
    for span in spans:
        # A parent that never finished (the process was killed) leaves its children behind.
        parent = span["parent_id"] if span["parent_id"] in known else None
        children.setdefault(parent, []).append(span)
    ordered, stack = [], [(s, 0) for s in reversed(children.get(None, []))]
    while stack:
        span, depth = stack.pop()
        ordered.append({**span, "depth": depth})
        stack += [(s, depth + 1) for s in reversed(children.get(span["span_id"], []))]
    return ordered
