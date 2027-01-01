import asyncio
import contextvars
import json
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date

import pytest

from llmtrace import Store, Tracer
from llmtrace.tracer import MAX_CONTENT, content


def shape(spans):
    return [(s["depth"], s["name"]) for s in spans]


def test_nesting_follows_the_calls(tracer):
    @tracer.trace(kind="tool")
    def lookup():
        with tracer.span("query"):
            pass

    with tracer.span("root"):
        lookup()
        lookup()
    spans = tracer.store.trace("latest")
    assert shape(spans) == [(0, "root"), (1, "lookup"), (2, "query"), (1, "lookup"), (2, "query")]
    assert spans[1]["kind"] == "tool"


def test_each_root_starts_its_own_trace(tracer):
    for name in ("first", "second"):
        with tracer.span(name):
            pass
    assert [t["name"] for t in tracer.store.traces()] == ["second", "first"]


def test_exception_is_recorded_and_raised(tracer):
    with pytest.raises(ValueError, match="secret"), tracer.span("root"), tracer.span("child"):
        raise ValueError("secret detail")
    root, child = tracer.store.trace("latest")
    assert root["error"] == child["error"] == "ValueError"
    with tracer.span("after"):
        pass
    assert tracer.store.trace("latest")[0]["parent_id"] is None


def test_async_tasks_keep_their_own_parent(tracer):
    @tracer.trace
    async def inner():
        await asyncio.sleep(0.001)

    async def branch(name):
        with tracer.span(name):
            await inner()

    async def main():
        with tracer.span("root"):
            await asyncio.gather(branch("a"), branch("b"))

    asyncio.run(main())
    spans = tracer.store.trace("latest")
    parents = {s["span_id"]: s["name"] for s in spans}
    inners = [s for s in spans if s["name"] == "inner"]
    assert {parents[s["parent_id"]] for s in inners} == {"a", "b"}


def test_a_plain_function_that_returns_a_coroutine_is_timed_to_its_end(tmp_path):
    tracer = Tracer(tmp_path / "coroutine.sqlite3", capture_content=True)

    async def fetch(url):
        with tracer.span("connect"):
            await asyncio.sleep(0.05)
        if url == "bad":
            raise ConnectionError("refused")
        return {"status": 200}

    get = tracer.trace("get")(lambda url: fetch(url))

    async def main():
        with tracer.span("root"):
            assert await get("good") == {"status": 200}
            with pytest.raises(ConnectionError):
                await get("bad")
            with tracer.span("after"):
                pass

    asyncio.run(main())
    spans = tracer.store.trace("latest")
    tracer.close()
    assert shape(spans) == [
        (0, "root"), (1, "get"), (2, "connect"), (1, "get"), (2, "connect"), (1, "after")
    ]  # fmt: skip
    good, bad = spans[1], spans[3]
    assert min(good["duration_ns"], bad["duration_ns"]) > 40_000_000
    assert json.loads(good["attributes"]["output"]) == {"status": 200}
    assert (good["error"], bad["error"]) == (None, "ConnectionError: refused")


def test_threads_join_the_trace_with_a_copied_context(tracer):
    @tracer.trace
    def work():
        pass

    with tracer.span("root"), ThreadPoolExecutor(4) as pool:
        contexts = [contextvars.copy_context() for _ in range(20)]
        list(pool.map(lambda c: c.run(work), contexts))
    assert len(tracer.store.trace("latest")) == 21


def test_content_is_off_by_default(tracer):
    @tracer.trace
    def greet(name):
        return f"hello {name}"

    assert greet("Priya") == "hello Priya"
    assert tracer.store.trace("latest")[0]["attributes"] == {}


def test_content_when_asked_for(tmp_path):
    tracer = Tracer(tmp_path / "c.sqlite3", capture_content=True)

    @tracer.trace
    def greet(name):
        return f"hello {name}"

    greet("Priya")
    attributes = tracer.store.trace("latest")[0]["attributes"]
    assert "Priya" in attributes["input"]
    assert attributes["output"] == "hello Priya"
    tracer.close()


def test_a_dataclass_is_stored_with_its_fields():
    @dataclass
    class Policy:
        number: str
        starts: date

    assert json.loads(content([Policy("MOT-1", date(2026, 3, 1))])) == [
        {"number": "MOT-1", "starts": "2026-03-01"}
    ]
    assert content([Policy]).startswith('["<class')  # the class itself has no values


def test_long_content_is_cut():
    text = content("x" * (MAX_CONTENT + 5))
    assert text.endswith("[5 more characters]")


def test_unusual_attribute_values_do_not_break_the_app(tracer):
    with tracer.span("root", thing=object()):
        pass
    assert "object" in tracer.store.trace("latest")[0]["attributes"]["thing"]


def test_attributes_json_cannot_encode_do_not_break_the_app(tracer):
    class Detached:
        def __repr__(self):
            raise RuntimeError("not bound to a session")

    loop = {}
    loop["self"] = loop
    with tracer.span("root", rows=3, costs={("LHR", "JFK"): 410}, loop=loop, order=Detached()):
        pass
    attributes = tracer.store.trace("latest")[0]["attributes"]
    assert attributes["rows"] == 3
    assert attributes["costs"] == "{('LHR', 'JFK'): 410}"
    assert attributes["loop"] == "{'self': {...}}"
    assert attributes["order"] == "<Detached>"


def test_captured_arguments_json_cannot_encode_do_not_stop_the_call(tmp_path):
    tracer = Tracer(tmp_path / "c.sqlite3", capture_content=True)

    @tracer.trace
    def cheapest(costs):
        return min(costs, key=costs.get)

    assert cheapest({("LHR", "JFK"): 410, ("LGW", "JFK"): 350}) == ("LGW", "JFK")
    assert "('LGW', 'JFK'): 350" in tracer.store.trace("latest")[0]["attributes"]["input"]
    tracer.close()


class Unprintable(Exception):
    def __str__(self):
        raise RuntimeError("not bound to a session")


@pytest.mark.parametrize(
    ("error", "recorded"),
    [
        (LookupError("cut inside an emoji: \ud83d"), "LookupError: cut inside an emoji: ?"),
        (Unprintable(), "Unprintable: <Unprintable>"),
    ],
)
def test_the_app_gets_its_own_error_back(tmp_path, error, recorded):
    tracer = Tracer(tmp_path / "c.sqlite3", capture_content=True)
    with pytest.raises(type(error)) as caught, tracer.span("root"):
        raise error
    assert caught.value is error
    assert tracer.store.trace("latest")[0]["error"] == recorded
    tracer.close()


@pytest.mark.parametrize("name", [None, Unprintable(), "cut inside an emoji: \ud83d"])
def test_a_name_that_is_not_text_does_not_block_later_spans(tracer, name):
    with tracer.span(name, kind=name):
        pass
    with tracer.span("later"):
        pass
    assert tracer.store.traces()[0]["name"] == "later"
    assert len(tracer.store.traces()) == 2


def test_a_generator_may_be_resumed_in_another_context(tracer):
    # What a web framework does with the body of a streamed response.
    def body():
        with tracer.span("stream reply"):
            yield "a"
            yield "b"

    chunks = body()
    received = [contextvars.copy_context().run(next, chunks, None) for _ in range(3)]
    assert received == ["a", "b", None]
    assert tracer.store.trace("latest")[0]["name"] == "stream reply"


def test_generators_are_refused(tracer):
    with pytest.raises(TypeError, match="generator"):

        @tracer.trace
        def numbers():
            yield 1


def test_closing_early_keeps_finished_spans_and_ignores_late_ones(tmp_path):
    tracer = Tracer(tmp_path / "x.sqlite3")
    with tracer.span("root") as root:
        with tracer.span("finished child"):
            pass
        tracer.close()
        tracer.close()
    store = Store(tmp_path / "x.sqlite3")
    assert shape(store.trace(root.trace_id)) == [(0, "finished child")]
    store.close()


def test_a_locked_file_does_not_break_the_app_or_lose_spans(tracer, tmp_path, caplog):
    @tracer.trace
    def answer():
        return "the answer"

    other = sqlite3.connect(tmp_path / "t.sqlite3", isolation_level=None)
    other.execute("BEGIN IMMEDIATE")
    started = time.perf_counter()
    assert answer() == "the answer"
    assert time.perf_counter() - started < 2  # it used to wait ten seconds, in every run
    assert "could not write 1 spans: database is locked" in caplog.text
    other.execute("ROLLBACK")
    other.close()
    answer()
    assert [t["name"] for t in tracer.store.traces()] == ["answer", "answer"]


def test_closing_waits_longer_for_a_locked_file(tmp_path):
    tracer = Tracer(tmp_path / "x.sqlite3")
    other = sqlite3.connect(tmp_path / "x.sqlite3", isolation_level=None, check_same_thread=False)
    other.execute("BEGIN IMMEDIATE")
    with tracer.span("last run"):
        pass
    release = threading.Timer(0.5, other.execute, ["ROLLBACK"])
    release.start()
    tracer.close()  # the last chance to store the span
    release.join()
    other.close()
    store = Store(tmp_path / "x.sqlite3")
    assert [t["name"] for t in store.traces()] == ["last run"]
    store.close()


def test_a_file_that_stays_locked_is_not_retried_for_every_span(tracer, monkeypatch):
    attempts = []

    def locked(rows):
        attempts.append(len(rows))
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(tracer.store, "write", locked)
    with tracer.span("root"):
        for _ in range(250):
            with tracer.span("step"):
                pass
        assert attempts == [100, 200]
    monkeypatch.undo()
    tracer.flush()
    assert len(tracer.store.trace("latest")) == 251
