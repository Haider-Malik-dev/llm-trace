"""Spans: named, timed pieces of work that know which span they ran inside."""

from __future__ import annotations

import atexit
import functools
import inspect
import json
import logging
import secrets
import sqlite3
import threading
import time
from collections.abc import Callable, Coroutine, Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any

from llmtrace.store import CLOSE_WAIT_MS, Store

FLUSH_AT = 100
MAX_WAITING = 10_000
MAX_CONTENT = 20_000

log = logging.getLogger("llmtrace")


class Span:
    """The span a ``with`` block is recording. Use ``set`` to add attributes."""

    __slots__ = (
        "attributes",
        "error",
        "kind",
        "name",
        "parent_id",
        "span_id",
        "start_ns",
        "started",
        "trace_id",
    )

    def __init__(self, name: str, kind: str, parent: Span | None, attributes: dict) -> None:
        self.span_id = secrets.token_hex(8)
        self.trace_id = parent.trace_id if parent else secrets.token_hex(16)
        self.parent_id = parent.span_id if parent else None
        self.name = name
        self.kind = kind
        self.attributes = attributes
        self.error: str | None = None
        self.start_ns = time.time_ns()
        self.started = time.perf_counter_ns()

    def set(self, **attributes: Any) -> None:
        self.attributes.update(attributes)


class Tracer:
    """Records spans to a SQLite file.

    Prompts, tool arguments and results are only stored with ``capture_content=True``. They
    tend to hold customer data, and a trace file is easy to share by accident.
    """

    def __init__(self, path: Path | str = "traces.sqlite3", capture_content: bool = False) -> None:
        self.capture_content = capture_content
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.store = Store(path)
        self._current: ContextVar[Span | None] = ContextVar("llmtrace_span", default=None)
        self._buffer: list[tuple] = []
        self._lock = threading.Lock()
        self._closed = False
        atexit.register(self.close)

    @contextmanager
    def span(self, name: str, kind: str = "step", **attributes: Any) -> Iterator[Span]:
        """Record the ``with`` block. An exception is noted on the span and raised again."""
        span = Span(name, kind, self._current.get(), attributes)
        token = self._current.set(span)
        try:
            yield span
        except BaseException as error:
            span.error = _describe(error, self.capture_content)
            raise
        finally:
            duration = time.perf_counter_ns() - span.started
            # A web framework may resume a generator in another context than it started in. The
            # parent set there is out of reach then, and nothing in this context needs undoing.
            with suppress(ValueError):
                self._current.reset(token)
            self._record(span, duration)

    def extend(self, span: Span, error: BaseException | None = None) -> None:
        """Record a finished span again with what is known by now, for a stream that has ended."""
        if error is not None:
            span.error = _describe(error, self.capture_content)
        self._record(span, time.perf_counter_ns() - span.started, flush=True)

    def trace[F: Callable](self, name: str | F | None = None, kind: str = "step") -> F:
        """Decorator form of ``span`` for functions and coroutines."""
        if callable(name):
            return self.trace()(name)

        def decorate(fn: F) -> F:
            if inspect.isgeneratorfunction(fn) or inspect.isasyncgenfunction(fn):
                raise TypeError(f"{fn.__qualname__} is a generator, use tracer.span inside it")
            label = name or fn.__name__

            def before(span: Span, args: tuple, kwargs: dict) -> None:
                if self.capture_content:
                    span.set(input=content({"args": args, "kwargs": kwargs}))

            def after(span: Span, result: Any) -> None:
                if self.capture_content:
                    span.set(output=content(result))

            if inspect.iscoroutinefunction(fn):

                @functools.wraps(fn)
                async def wrapper(*args: Any, **kwargs: Any) -> Any:
                    with self.span(label, kind) as span:
                        before(span, args, kwargs)
                        result = await fn(*args, **kwargs)
                        after(span, result)
                        return result

            else:

                @functools.wraps(fn)
                def wrapper(*args: Any, **kwargs: Any) -> Any:
                    with self.span(label, kind) as span:
                        before(span, args, kwargs)
                        result = fn(*args, **kwargs)
                        if not inspect.iscoroutine(result):
                            after(span, result)
                            return result
                    # A lambda, or a method that passes on the call of an async client. The work
                    # has not started yet.
                    return self._finish(span, result, after)

            return wrapper

        return decorate

    async def _finish(self, span: Span, work: Coroutine, after: Callable[[Span, Any], None]) -> Any:
        """Await the coroutine a plain function returned, and record its span again at the end."""
        token = self._current.set(span)
        try:
            result = await work
            after(span, result)
        except BaseException as error:
            self.extend(span, error)
            raise
        finally:
            with suppress(ValueError):  # as in span
                self._current.reset(token)
        self.extend(span)
        return result

    def _record(self, span: Span, duration_ns: int, flush: bool = False) -> None:
        row = (
            span.span_id,
            span.trace_id,
            span.parent_id,
            _text(span.name),
            _text(span.kind),
            span.start_ns,
            duration_ns,
            None if span.error is None else _text(span.error),
            _attributes_json(span.attributes),
        )
        with self._lock:
            if self._closed:  # too late to store it, but not a reason to break the app
                return
            self._buffer.append(row)
            # A finished root means the trace is complete, so make it visible right away.
            due = flush or span.parent_id is None or len(self._buffer) % FLUSH_AT == 0
        if due:
            self.flush()

    def flush(self) -> None:
        """Write the finished spans. If the file is locked or full they wait for the next flush."""
        with self._lock:
            rows, self._buffer = self._buffer, []
        if not rows:
            return
        try:
            self.store.write(rows)
        except sqlite3.Error as error:
            with self._lock:
                self._buffer = (rows + self._buffer)[-MAX_WAITING:]
            log.warning("could not write %d spans: %s", len(rows), error)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self.store.wait_for_lock(CLOSE_WAIT_MS)
        self.flush()
        self.store.close()
        atexit.unregister(self.close)


def content(value: Any) -> str:
    """Text for a captured value, cut to a size SQLite and a browser can live with."""
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, default=_plain, ensure_ascii=False)
        except Exception:
            text = _repr(value)
    if len(text) > MAX_CONTENT:
        return f"{text[:MAX_CONTENT]}... [{len(text) - MAX_CONTENT} more characters]"
    return text


def _plain(value: Any) -> Any:
    """A value JSON has no form for, as its fields or else as text.

    Apps put the blocks of a reply, which are pydantic models, back into the next prompt.
    """
    if callable(dump := getattr(value, "model_dump", None)) and not isinstance(value, type):
        return dump(mode="json")
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: getattr(value, field.name) for field in fields(value)}
    return str(value)


def _attributes_json(attributes: dict) -> str:
    """The attributes as JSON. One that JSON has no form for does not cost us the others."""
    try:
        return json.dumps(attributes, default=str)
    except Exception:  # tuple keys, a dict that contains itself, a __str__ that raises
        return json.dumps({name: _storable(value) for name, value in attributes.items()})


def _storable(value: Any) -> Any:
    try:
        return json.loads(json.dumps(value, default=str))
    except Exception:
        return _repr(value)


def _repr(value: Any) -> str:
    try:
        return repr(value)
    except Exception:
        return f"<{type(value).__name__}>"


def _text(value: Any) -> str:
    """Text SQLite accepts. A string cut inside an emoji ends in half of one, which it refuses."""
    try:
        text = str(value)
    except Exception:
        text = f"<{type(value).__name__}>"
    return text.encode("utf-8", "replace").decode("utf-8")


def _describe(error: BaseException, with_message: bool) -> str:
    """The exception type. The message can quote user data, so it counts as content."""
    kind = type(error).__name__
    return f"{kind}: {_text(error)}"[:500] if with_message else kind
