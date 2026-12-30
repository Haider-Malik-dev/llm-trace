"""Follow a streamed model call to its end."""

from __future__ import annotations

import functools
import json
import logging
from collections.abc import Callable
from contextlib import suppress
from typing import Any

TEXT_DELTAS = {"text_delta": "text", "thinking_delta": "thinking"}

log = logging.getLogger("llmtrace")


def watch(stream: Any, done: Callable[[Any, BaseException | None], None]) -> None:
    """Call ``done`` once, with the message and any error, when ``stream`` ends or is closed.

    The SDK's streams read their events from ``_iterator``. An SDK that does it another way is
    left as it is, and the call stays recorded without tokens.
    """
    if not hasattr(stream, "_iterator"):
        return
    events = _Events(stream._iterator, done)
    close = stream.close

    if hasattr(stream, "__aiter__"):

        @functools.wraps(close)
        async def closing() -> None:
            try:
                await close()
            finally:
                events.finish()

    else:

        @functools.wraps(close)
        def closing() -> None:
            try:
                close()
            finally:
                events.finish()

    stream._iterator = events
    stream.close = closing


class _Events:
    """Hands events to the app as they arrive and builds the message from them on the way."""

    def __init__(self, events: Any, done: Callable) -> None:
        self._events = events
        self._done: Callable | None = done
        self._message: Any = None
        self._inputs: dict[int, list[str]] = {}

    def __iter__(self) -> _Events:
        return self

    def __next__(self) -> Any:
        try:
            event = next(self._events)
        except StopIteration:
            self.finish()
            raise
        except BaseException as error:
            self.finish(error)
            raise
        self._see(event)
        return event

    def __aiter__(self) -> _Events:
        return self

    async def __anext__(self) -> Any:
        try:
            event = await anext(self._events)
        except StopAsyncIteration:
            self.finish()
            raise
        except BaseException as error:
            self.finish(error)
            raise
        self._see(event)
        return event

    def finish(self, error: BaseException | None = None) -> None:
        done, self._done = self._done, None
        if done is None:
            return
        try:
            for index, parts in self._inputs.items():
                with suppress(ValueError):  # cut off, so there is no whole input to show
                    self._message.content[index].input = json.loads("".join(parts) or "{}")
            done(self._message, error)
        except Exception:
            log.warning("could not record the end of a stream", exc_info=True)

    def _see(self, event: Any) -> None:
        try:
            if event.type == "message_stop":  # many apps stop here and never ask for more
                self.finish()
            else:
                self._add(event)
        except Exception:
            log.debug("could not read a stream event", exc_info=True)

    def _add(self, event: Any) -> None:
        if event.type == "message_start":
            self._message = event.message.model_copy(deep=True)  # the event is the app's
        elif event.type == "content_block_start":
            self._message.content.append(event.content_block.model_copy(deep=True))
        elif event.type == "content_block_delta":
            if event.delta.type == "input_json_delta":
                self._inputs.setdefault(event.index, []).append(event.delta.partial_json)
            elif field := TEXT_DELTAS.get(event.delta.type):
                block = self._message.content[event.index]
                setattr(block, field, getattr(block, field) + getattr(event.delta, field))
        elif event.type == "message_delta":
            self._message.stop_reason = event.delta.stop_reason
            for name, count in event.usage:  # totals so far, not additions
                if count is not None:
                    setattr(self._message.usage, name, count)
