import asyncio
import json

import anthropic
import httpx2
import pytest

from llmtrace import Tracer, instrument

REPLY = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-opus-5-5",
    "content": [
        {"type": "text", "text": "Looking up Priya."},
        {"type": "tool_use", "id": "toolu_1", "name": "find_policy", "input": {"n": 1}},
    ],
    "stop_reason": "tool_use",
    "stop_sequence": None,
    "usage": {"input_tokens": 120, "output_tokens": 30, "cache_read_input_tokens": 900},
}
ASK = {
    "model": "claude-opus-5-5",
    "max_tokens": 100,
    "messages": [{"role": "user", "content": "I am Priya"}],
}


def transport(status=200, body=REPLY):
    return httpx2.MockTransport(
        lambda request: httpx2.Response(status, json=body, headers={"request-id": "req_9"})
    )


def make(tracer, **kwargs):
    http = httpx2.Client(transport=transport(**kwargs))
    client = anthropic.Anthropic(
        api_key="k", base_url="https://api.example", http_client=http, max_retries=0
    )
    return instrument(client, tracer)


def test_call_is_recorded_without_content(tracer):
    message = make(tracer).messages.create(**ASK)
    assert message.content[0].text == "Looking up Priya."
    (span,) = tracer.store.trace("latest")
    assert (span["name"], span["kind"]) == ("claude-opus-5-5", "llm")
    assert span["attributes"] == {
        "messages": 1,
        "max_tokens": 100,
        "model": "claude-opus-5-5",
        "stop_reason": "tool_use",
        "request_id": "req_9",
        "input_tokens": 120,
        "output_tokens": 30,
        "cache_read_tokens": 900,
        "tools_called": ["find_policy"],
    }


def test_messages_may_be_any_iterable(tracer):
    # The SDK takes a generator, which has no length and can be read only once.
    sent = []

    def handle(request):
        sent.append(json.loads(request.content)["messages"])
        return httpx2.Response(200, json=REPLY)

    http = httpx2.Client(transport=httpx2.MockTransport(handle))
    client = anthropic.Anthropic(api_key="k", base_url="https://api.example", http_client=http)
    instrument(client, tracer).messages.create(**{**ASK, "messages": iter(ASK["messages"])})
    assert sent == [ASK["messages"]]
    assert tracer.store.trace("latest")[0]["attributes"]["output_tokens"] == 30


def test_an_answer_the_tracer_cannot_read_still_reaches_the_app(tracer):
    odd = {**REPLY, "content": None}
    assert make(tracer, body=odd).messages.create(**ASK).content is None
    assert tracer.store.trace("latest")[0]["attributes"]["output_tokens"] == 30


def test_parse_is_recorded(tracer):
    make(tracer).messages.parse(**ASK)
    make(tracer).beta.messages.parse(**ASK)
    for run in tracer.store.traces():
        (span,) = tracer.store.trace(run["trace_id"])
        assert (span["name"], span["kind"]) == ("claude-opus-5-5", "llm")
        assert span["attributes"]["output_tokens"] == 30
    assert len(tracer.store.traces()) == 2


def test_the_beta_tool_runner_is_recorded(tracer):
    @anthropic.beta_tool
    def find_policy(n: int) -> str:
        """Find a policy."""
        return "active"

    done = {**REPLY, "content": [{"type": "text", "text": "Done."}], "stop_reason": "end_turn"}
    replies = iter([REPLY, done])
    http = httpx2.Client(
        transport=httpx2.MockTransport(lambda _: httpx2.Response(200, json=next(replies)))
    )
    client = anthropic.Anthropic(api_key="k", base_url="https://api.example", http_client=http)
    runner = instrument(client, tracer).beta.messages.tool_runner(**ASK, tools=[find_policy])
    assert runner.until_done().content[0].text == "Done."
    assert [t["output_tokens"] for t in tracer.store.traces()] == [30, 30]


def test_raw_responses_are_recorded_with_tokens(tracer):
    raw = make(tracer).messages.with_raw_response.create(**ASK)
    (span,) = tracer.store.trace("latest")
    assert (span["attributes"]["input_tokens"], span["attributes"]["output_tokens"]) == (120, 30)
    assert span["attributes"]["request_id"] == "req_9"
    assert raw.headers["request-id"] == "req_9"
    assert raw.parse().usage.output_tokens == 30


def test_a_response_the_app_wants_to_read_itself_is_left_unread(tracer):
    body = json.dumps(REPLY).encode()
    http = httpx2.Client(  # a body that arrives in pieces, as over a network
        transport=httpx2.MockTransport(
            lambda _: httpx2.Response(200, content=(body[i : i + 50] for i in range(0, 999, 50)))
        )
    )
    client = anthropic.Anthropic(api_key="k", base_url="https://api.example", http_client=http)
    with instrument(client, tracer).messages.with_streaming_response.create(**ASK) as response:
        (span,) = tracer.store.trace("latest")
        assert "".join(response.iter_text()) == body.decode()
    assert span["attributes"] == {"messages": 1, "max_tokens": 100, "streamed": True}


def test_beta_calls_are_recorded_too(tracer):
    make(tracer).beta.messages.create(**ASK)
    (span,) = tracer.store.trace("latest")
    assert span["attributes"]["output_tokens"] == 30


def test_streams_are_marked_because_usage_is_unknown(tracer):
    make(tracer).messages.create(**ASK, stream=True).close()
    (span,) = tracer.store.trace("latest")
    assert span["attributes"] == {"messages": 1, "max_tokens": 100, "streamed": True}


def test_content_when_asked_for(tmp_path):
    tracer = Tracer(tmp_path / "c.sqlite3", capture_content=True)
    make(tracer).messages.create(**ASK)
    attributes = tracer.store.trace("latest")[0]["attributes"]
    assert "I am Priya" in attributes["input"]
    assert json.loads(attributes["output"])[1]["name"] == "find_policy"
    tracer.close()


def test_api_error_is_recorded_and_raised(tracer):
    error = {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}
    with pytest.raises(anthropic.APIStatusError):
        make(tracer, status=529, body=error).messages.create(**ASK)
    (span,) = tracer.store.trace("latest")
    assert span["error"]
    assert "input_tokens" not in span["attributes"]


def test_async_client(tracer):
    async def main():
        http = httpx2.AsyncClient(transport=transport())
        client = anthropic.AsyncAnthropic(
            api_key="k", base_url="https://api.example", http_client=http
        )
        instrument(client, tracer)
        with tracer.span("root"):
            await client.messages.create(**ASK)
            await client.messages.parse(**ASK)
            raw = await client.messages.with_raw_response.create(**ASK)
            assert (await raw.parse()).usage.output_tokens == 30

    asyncio.run(main())
    root, *calls = tracer.store.trace("latest")
    assert len(calls) == 3
    for call in calls:
        assert call["parent_id"] == root["span_id"]
        assert call["attributes"]["output_tokens"] == 30


def test_instrumenting_twice_records_once(tracer):
    client = instrument(make(tracer), tracer)
    client.messages.create(**ASK)
    assert len(tracer.store.trace("latest")) == 1


def test_other_clients_are_untouched(tracer):
    make(tracer)
    other = anthropic.Anthropic(
        api_key="k",
        base_url="https://api.example",
        http_client=httpx2.Client(transport=transport()),
    )
    other.messages.create(**ASK)
    assert tracer.store.traces() == []
