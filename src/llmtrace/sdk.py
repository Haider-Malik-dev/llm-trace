"""Record the ``messages`` calls of an Anthropic client."""

from __future__ import annotations

import functools
import inspect
import logging
from collections.abc import Callable, Sized
from contextlib import suppress
from typing import Any

from llmtrace.streams import watch
from llmtrace.tracer import Span, Tracer, content

USAGE = {
    "input_tokens": "input_tokens",
    "output_tokens": "output_tokens",
    "cache_read_input_tokens": "cache_read_tokens",
    "cache_creation_input_tokens": "cache_write_tokens",
}


log = logging.getLogger("llmtrace")


def instrument[C](client: C, tracer: Tracer) -> C:
    """Patch this client, sync or async, and return it. Other clients are not affected.

    Covers ``create``, ``parse`` and ``stream`` of ``client.messages`` and
    ``client.beta.messages``, also on the clients that ``client.with_options()`` and
    ``client.copy()`` make from this one.
    """
    for resource in (client.messages, client.beta.messages):
        for name, wrap in (("create", _traced), ("parse", _traced), ("stream", _traced_helper)):
            method = getattr(resource, name, None)
            if method and not getattr(method, "__llmtrace__", False):
                setattr(resource, name, wrap(method, tracer))
    for name in ("with_options", "copy"):
        method = getattr(client, name, None)
        if method and not getattr(method, "__llmtrace__", False):
            setattr(client, name, _traced_copy(method, tracer))
    return client


def _traced_copy(copy: Callable, tracer: Tracer) -> Callable:
    @functools.wraps(copy)
    def traced(*args: Any, **kwargs: Any) -> Any:
        return instrument(copy(*args, **kwargs), tracer)

    traced.__llmtrace__ = True
    return traced


def _traced(create: Callable, tracer: Tracer) -> Callable:
    # The SDK wraps create in a plain function that checks required arguments, so the async
    # version is only recognisable underneath.
    if inspect.iscoroutinefunction(inspect.unwrap(create)):

        @functools.wraps(create)
        async def traced(*args: Any, **kwargs: Any) -> Any:
            with tracer.span(_label(kwargs), "llm") as span:
                _request(span, kwargs, tracer.capture_content)
                answer = message = await create(*args, **kwargs)
                if _is_raw(answer):
                    with suppress(Exception):
                        message = await answer.parse()
                _response(span, message, tracer.capture_content)
            _follow(answer, span, tracer)
            return answer

    else:

        @functools.wraps(create)
        def traced(*args: Any, **kwargs: Any) -> Any:
            with tracer.span(_label(kwargs), "llm") as span:
                _request(span, kwargs, tracer.capture_content)
                answer = message = create(*args, **kwargs)
                if _is_raw(answer):
                    with suppress(Exception):
                        message = answer.parse()
                _response(span, message, tracer.capture_content)
            _follow(answer, span, tracer)
            return answer

    traced.__llmtrace__ = True
    return traced


def _traced_helper(stream: Callable, tracer: Tracer) -> Callable:
    @functools.wraps(stream)
    def traced(*args: Any, **kwargs: Any) -> Any:
        return _StreamManager(stream(*args, **kwargs), tracer, kwargs)

    traced.__llmtrace__ = True
    return traced


class _StreamManager:
    """What ``messages.stream()`` returns. The request is sent on entering the ``with`` block."""

    def __init__(self, manager: Any, tracer: Tracer, kwargs: dict) -> None:
        self._manager = manager
        self._tracer = tracer
        self._kwargs = kwargs

    def __enter__(self) -> Any:
        with self._tracer.span(_label(self._kwargs), "llm", streamed=True) as span:
            _request(span, self._kwargs, self._tracer.capture_content)
            stream = self._manager.__enter__()
        _follow(getattr(stream, "_raw_stream", None), span, self._tracer)
        return stream

    def __exit__(self, *error: Any) -> Any:
        return self._manager.__exit__(*error)

    async def __aenter__(self) -> Any:
        with self._tracer.span(_label(self._kwargs), "llm", streamed=True) as span:
            _request(span, self._kwargs, self._tracer.capture_content)
            stream = await self._manager.__aenter__()
        _follow(getattr(stream, "_raw_stream", None), span, self._tracer)
        return stream

    async def __aexit__(self, *error: Any) -> Any:
        return await self._manager.__aexit__(*error)


def _is_raw(answer: Any) -> bool:
    """Whether ``with_raw_response`` was used and the body has arrived.

    Parsing it is safe then, and the SDK keeps the result for when the app does the same. The
    body of ``with_streaming_response`` is still open and belongs to the app.
    """
    return bool(getattr(getattr(answer, "http_response", None), "is_closed", False))


def _label(kwargs: dict) -> str:
    return str(kwargs.get("model", "messages.create"))


def _never_raises(record: Callable) -> Callable:
    """A call that was paid for must reach the app, whatever the tracer makes of it."""

    @functools.wraps(record)
    def guarded(*args: Any) -> None:
        try:
            record(*args)
        except Exception:
            log.warning("could not record all of a model call", exc_info=True)

    return guarded


@_never_raises
def _follow(answer: Any, span: Span, tracer: Tracer) -> None:
    """If the answer is a stream, record its span again once the last event has arrived."""

    def done(message: Any, error: BaseException | None) -> None:
        if message is not None:
            if message.stop_reason is None:  # cut short, so the count so far means nothing
                message.usage.output_tokens = None
            message._request_id = answer.response.headers.get("request-id")
            _response(span, message, tracer.capture_content)
        tracer.extend(span, error)

    watch(answer, done)


@_never_raises
def _request(span: Span, kwargs: dict, capture: bool) -> None:
    messages = kwargs.get("messages")
    if isinstance(messages, Sized):  # a generator is left alone, the SDK has yet to read it
        span.set(messages=len(messages))
    span.set(max_tokens=kwargs.get("max_tokens"))
    if capture:
        if isinstance(system := kwargs.get("system"), str | list):  # not the SDK's "omitted"
            span.set(system=content(system))
        span.set(input=content(messages))


@_never_raises
def _response(span: Span, message: Any, capture: bool) -> None:
    usage = getattr(message, "usage", None)
    if usage is None:  # a stream has no tokens yet
        span.set(streamed=True)
        return
    span.set(model=message.model, stop_reason=message.stop_reason)
    if request_id := getattr(message, "_request_id", None):
        span.set(request_id=request_id)
    span.set(**{ours: n for theirs, ours in USAGE.items() if (n := getattr(usage, theirs, None))})
    if tools := [b.name for b in message.content if b.type == "tool_use"]:
        span.set(tools_called=tools)
    if capture:
        span.set(output=content([b.model_dump(mode="json") for b in message.content]))
