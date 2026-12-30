"""Read a trace file."""

from __future__ import annotations

import sqlite3
import sys
import time
from pathlib import Path
from typing import Annotated

import typer

from llmtrace.render import as_html, as_text, duration, one_line, when
from llmtrace.store import Store, TraceNotFound, is_trace_file

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)

Db = Annotated[Path, typer.Option("--db", help="Trace file")]
TraceId = Annotated[str, typer.Argument(help="Trace id, its first characters, or latest")]
DEFAULT_DB = Path("traces.sqlite3")


@app.callback()
def _utf8_output() -> None:
    # Windows gives a pipe the local code page, which cannot hold every name.
    sys.stdout.reconfigure(encoding="utf-8")


def _open(path: Path) -> Store:
    if not path.exists():
        typer.echo(f"{path} not found", err=True)
        raise typer.Exit(2)
    if not is_trace_file(path):  # opening a Store would add its table to any database
        typer.echo(f"{path} is not a trace file", err=True)
        raise typer.Exit(2)
    return Store(path)


def _spans(path: Path, trace_id: str) -> list[dict]:
    try:
        return _open(path).trace(trace_id)
    except TraceNotFound as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error


@app.command(name="list")
def list_traces(db: Db = DEFAULT_DB, limit: int = 20) -> None:
    """The latest traces."""
    for t in _open(db).traces(limit):
        failed = f", {t['failed_spans']} failed" if t["failed_spans"] else ""
        unfinished = "" if t["finished"] else ", not finished"
        typer.echo(
            f"{t['trace_id'][:8]}  {when(t['start_ns'])}  {duration(t['duration_ns']):>8}  "
            f"{one_line(t['name'])}  ({t['spans']} spans, {t['llm_calls']} model calls, "
            f"{t['input_tokens']:,} in, {t['output_tokens']:,} out{failed}{unfinished})"
        )


@app.command()
def show(trace_id: TraceId = "latest", db: Db = DEFAULT_DB) -> None:
    """One trace as an indented tree."""
    typer.echo(as_text(_spans(db, trace_id)))


@app.command()
def html(
    trace_id: TraceId = "latest",
    db: Db = DEFAULT_DB,
    out: Annotated[Path, typer.Option("--out", "-o")] = Path("trace.html"),
) -> None:
    """One trace as a single HTML file."""
    page = as_html(_spans(db, trace_id))
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        # Captured text may be cut inside an emoji, and half of one has no UTF-8 form.
        out.write_text(page, encoding="utf-8", errors="replace")
    except OSError as error:
        typer.echo(f"cannot write {out}: {error}", err=True)
        raise typer.Exit(2) from error
    typer.echo(f"saved {out}")


@app.command()
def stats(
    db: Db = DEFAULT_DB,
    hours: Annotated[
        float | None, typer.Option(min=0, help="Only spans started in the last hours")
    ] = None,
) -> None:
    """Calls, failures, latency and tokens for every span name."""

    def number(tokens: int) -> str:
        return f"{tokens:,}" if tokens else ""  # tools and steps have none

    since = 0 if hours is None else time.time_ns() - int(hours * 3600 * 1e9)
    typer.echo(
        f"{'kind':<6}{'name':<28}{'calls':>7}{'failed':>8}{'p50':>10}{'p95':>10}{'in':>12}{'out':>11}"
    )
    for s in _open(db).stats(since):
        typer.echo(
            f"{one_line(s['kind']):<6}{one_line(s['name']):<28}{s['calls']:>7}{s['failed']:>8}"
            f"{duration(s['p50_ns']):>10}{duration(s['p95_ns']):>10}"
            f"{number(s['input_tokens']):>12}{number(s['output_tokens']):>11}".rstrip()
        )


@app.command()
def prune(
    older_than: Annotated[
        float, typer.Option(min=0, help="Days since the last span of a trace, 0 for all")
    ],
    db: Db = DEFAULT_DB,
) -> None:
    """Delete old traces for good, and shrink the file."""
    store = _open(db)
    try:
        traces, spans = store.prune(time.time_ns() - int(older_than * 86_400 * 1e9))
    except sqlite3.OperationalError as error:
        typer.echo(f"cannot prune {db}: {error}", err=True)
        raise typer.Exit(2) from error
    finally:
        store.close()
    typer.echo(f"deleted {traces} trace{'' if traces == 1 else 's'} ({spans} spans)")


if __name__ == "__main__":
    app()
