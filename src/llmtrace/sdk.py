"""Record every ``messages.create`` call of an Anthropic client."""

from __future__ import annotations

import functools
import inspect
import logging
from collections.abc import Callable, Sized
from typing import Any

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

    Covers ``client.messages.create`` and ``client.beta.messages.create``.
    """
    for resource in (client.messages, client.beta.messages):
        if not getattr(resource.create, "__llmtrace__", False):
            resource.create = _traced(resource.create, tracer)
    return client


def _traced(create: Callable, tracer: Tracer) -> Callable:
    # The SDK wraps create in a plain function that checks required arguments, so the async
    # version is only recognisable underneath.
    if inspect.iscoroutinefunction(inspect.unwrap(create)):

        @functools.wraps(create)
        async def traced(*args: Any, **kwargs: Any) -> Any:
            with tracer.span(_label(kwargs), "llm") as span:
                _request(span, kwargs, tracer.capture_content)
                message = await create(*args, **kwargs)
                _response(span, message, tracer.capture_content)
                return message

    else:

        @functools.wraps(create)
        def traced(*args: Any, **kwargs: Any) -> Any:
            with tracer.span(_label(kwargs), "llm") as span:
                _request(span, kwargs, tracer.capture_content)
                message = create(*args, **kwargs)
                _response(span, message, tracer.capture_content)
                return message

    traced.__llmtrace__ = True
    return traced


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
def _request(span: Span, kwargs: dict, capture: bool) -> None:
    messages = kwargs.get("messages")
    if isinstance(messages, Sized):  # a generator is left alone, the SDK has yet to read it
        span.set(messages=len(messages))
    span.set(max_tokens=kwargs.get("max_tokens"))
    if capture:
        span.set(input=content(messages))


@_never_raises
def _response(span: Span, message: Any, capture: bool) -> None:
    usage = getattr(message, "usage", None)
    if usage is None:  # stream=True returns before any tokens exist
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
