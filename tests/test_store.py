import time

import pytest

from llmtrace.store import TraceNotFound, percentile


def test_percentile_is_a_value_that_happened():
    times = list(range(1, 101))
    assert percentile(times, 50) == 50
    assert percentile(times, 95) == 95
    assert percentile([7], 95) == 7
    assert percentile([1, 9], 50) == 1


def test_short_ids(tracer):
    for _ in range(40):  # more traces than hex digits, so one character is ambiguous
        with tracer.span("root"):
            pass
    full = tracer.store.traces(1)[0]["trace_id"]
    assert tracer.store.trace(full[:12])[0]["trace_id"] == full
    counts = {}
    for t in tracer.store.traces(40):
        counts[t["trace_id"][0]] = counts.get(t["trace_id"][0], 0) + 1
    shared = max(counts, key=counts.get)
    with pytest.raises(TraceNotFound, match="several"):
        tracer.store.trace(shared)
    for bad in ("zzz", "%", ""):
        with pytest.raises(TraceNotFound):
            tracer.store.trace(bad)


def test_totals_and_stats(tracer):
    with tracer.span("root"):
        with tracer.span("m", "llm", input_tokens=10, output_tokens=2):
            pass
        with pytest.raises(KeyError), tracer.span("m", "llm", input_tokens=5, output_tokens=1):
            raise KeyError
    (trace,) = tracer.store.traces()
    assert (trace["spans"], trace["llm_calls"], trace["failed_spans"]) == (3, 2, 1)
    assert (trace["input_tokens"], trace["output_tokens"]) == (15, 3)
    model = next(s for s in tracer.store.stats() if s["name"] == "m")
    assert (model["calls"], model["failed"], model["input_tokens"]) == (2, 1, 15)


def test_order_when_the_clock_has_not_moved(tracer, monkeypatch):
    # Python 3.12 on Windows reads a clock that ticks 64 times a second.
    monkeypatch.setattr(time, "time_ns", lambda: 1_700_000_000_000_000_000)
    for run in ("first run", "second run"):
        with tracer.span(run):
            for name in ("plan", "search", "answer"):
                with tracer.span(name):
                    pass
    assert [t["name"] for t in tracer.store.traces()] == ["second run", "first run"]
    names = [s["name"] for s in tracer.store.trace("latest")]
    assert names == ["second run", "plan", "search", "answer"]


def test_a_run_that_never_finished_is_listed(tracer):
    with tracer.span("finished run"):
        pass
    killed = tracer.span("killed run")
    killed.__enter__()
    for name in ("plan", "search"):
        with tracer.span(name):
            pass
    tracer.flush()  # what a long run writes every 100 spans
    unfinished, finished = tracer.store.traces()
    assert (finished["name"], finished["finished"], finished["spans"]) == ("finished run", 1, 1)
    assert (unfinished["name"], unfinished["finished"], unfinished["spans"]) == ("plan", 0, 2)
    assert [s["name"] for s in tracer.store.trace("latest")] == ["plan", "search"]
    assert unfinished["duration_ns"] >= sum(s["duration_ns"] for s in tracer.store.trace("latest"))
    killed.__exit__(None, None, None)
    assert tracer.store.traces()[0]["name"] == "killed run"
    assert tracer.store.traces()[0]["finished"] == 1
