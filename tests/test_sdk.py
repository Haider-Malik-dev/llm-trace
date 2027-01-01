import asyncio
import json
import time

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


def test_a_reply_that_goes_back_into_the_prompt_is_stored_as_json(tmp_path):
    tracer = Tracer(tmp_path / "x.sqlite3", capture_content=True)
    client = make(tracer)
    first = client.messages.create(**ASK)
    client.messages.create(
        **{**ASK, "messages": [*ASK["messages"], {"role": "assistant", "content": first.content}]}
    )
    (span,) = tracer.store.trace("latest")
    (_, answer) = json.loads(span["attributes"]["input"])
    text, tool = answer["content"]
    assert (text["type"], text["text"]) == ("text", "Looking up Priya.")
    assert (tool["name"], tool["input"]) == ("find_policy", {"n": 1})
    tracer.close()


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


START = {**REPLY, "content": [], "stop_reason": None}
START["usage"] = {"input_tokens": 120, "output_tokens": 1, "cache_read_input_tokens": 900}
EVENTS = [
    {"type": "message_start", "message": START},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": "Looking up"},
    },
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": " Priya."}},
    {"type": "content_block_stop", "index": 0},
    {
        "type": "content_block_start",
        "index": 1,
        "content_block": {"type": "tool_use", "id": "toolu_1", "name": "find_policy", "input": {}},
    },
    {
        "type": "content_block_delta",
        "index": 1,
        "delta": {"type": "input_json_delta", "partial_json": '{"n"'},
    },
    {
        "type": "content_block_delta",
        "index": 1,
        "delta": {"type": "input_json_delta", "partial_json": ": 1}"},
    },
    {"type": "content_block_stop", "index": 1},
    {
        "type": "message_delta",
        "delta": {"stop_reason": "tool_use", "stop_sequence": None},
        "usage": {"output_tokens": 30},
    },
    {"type": "message_stop"},
]
STREAMED = {
    "messages": 1,
    "max_tokens": 100,
    "streamed": True,
    "model": "claude-opus-5-5",
    "stop_reason": "tool_use",
    "request_id": "req_9",
    "input_tokens": 120,
    "output_tokens": 30,
    "cache_read_tokens": 900,
    "tools_called": ["find_policy"],
}


def event_stream(events=EVENTS, wait=0.0):
    def body():
        for event in events:
            time.sleep(wait)
            yield f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()

    headers = {"content-type": "text/event-stream", "request-id": "req_9"}
    return httpx2.MockTransport(lambda _: httpx2.Response(200, headers=headers, content=body()))


def make_streaming(tracer, **kwargs):
    http = httpx2.Client(transport=event_stream(**kwargs))
    client = anthropic.Anthropic(
        api_key="k", base_url="https://api.example", http_client=http, max_retries=0
    )
    return instrument(client, tracer)


def test_a_stream_is_recorded_with_its_tokens(tracer):
    stream = make_streaming(tracer, wait=0.01).messages.create(**ASK, stream=True)
    assert isinstance(stream, anthropic.Stream)
    assert [event.type for event in stream] == [e["type"] for e in EVENTS]
    (span,) = tracer.store.trace("latest")
    assert (span["name"], span["error"]) == ("claude-opus-5-5", None)
    assert span["attributes"] == STREAMED
    assert span["duration_ns"] > 80_000_000  # until the last event, not until the first


def test_the_stream_helper_is_recorded(tracer):
    client = make_streaming(tracer)
    for messages in (client.messages, client.beta.messages):
        with messages.stream(**ASK) as stream:
            assert "".join(stream.text_stream) == "Looking up Priya."
            assert stream.get_final_message().usage.output_tokens == 30
        (span,) = tracer.store.trace("latest")
        assert span["attributes"] == STREAMED
    assert len(tracer.store.traces()) == 2


def test_streamed_content_when_asked_for(tmp_path):
    tracer = Tracer(tmp_path / "c.sqlite3", capture_content=True)
    with make_streaming(tracer).messages.stream(**ASK) as stream:
        stream.until_done()
    text, tool = json.loads(tracer.store.trace("latest")[0]["attributes"]["output"])
    assert text["text"] == "Looking up Priya."
    assert (tool["name"], tool["input"]) == ("find_policy", {"n": 1})
    tracer.close()


def test_a_stream_the_app_stops_reading(tracer):
    with make_streaming(tracer).messages.create(**ASK, stream=True) as stream:
        next(stream)
    (span,) = tracer.store.trace("latest")
    # How many tokens were written is only known at the end.
    assert span["attributes"]["input_tokens"] == 120
    assert "output_tokens" not in span["attributes"]
    make_streaming(tracer).messages.create(**ASK, stream=True)  # neither read nor closed
    assert len(tracer.store.traces()) == 2


def test_a_stream_that_breaks(tracer):
    overloaded = {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}
    client = make_streaming(tracer, events=[*EVENTS[:3], overloaded])
    with (
        pytest.raises(anthropic.APIStatusError),
        client.messages.stream(**ASK) as stream,
    ):
        stream.until_done()
    (span,) = tracer.store.trace("latest")
    assert span["error"]
    assert span["attributes"]["input_tokens"] == 120


def test_a_stream_belongs_to_the_span_it_was_opened_in(tracer):
    client = make_streaming(tracer)
    with (
        tracer.span("root"),
        client.messages.stream(**ASK) as stream,
        tracer.span("while streaming"),
    ):
        stream.until_done()
    shape = [(s["depth"], s["name"]) for s in tracer.store.trace("latest")]
    assert shape == [(0, "root"), (1, "claude-opus-5-5"), (1, "while streaming")]


def test_async_streams(tracer):
    class Body(httpx2.AsyncByteStream):
        async def __aiter__(self):
            for event in EVENTS:
                yield f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()

    headers = {"content-type": "text/event-stream", "request-id": "req_9"}
    transport = httpx2.MockTransport(lambda _: httpx2.Response(200, headers=headers, stream=Body()))

    async def main():
        client = anthropic.AsyncAnthropic(
            api_key="k",
            base_url="https://api.example",
            http_client=httpx2.AsyncClient(transport=transport),
        )
        instrument(client, tracer)
        with tracer.span("root"):
            async for _ in await client.messages.create(**ASK, stream=True):
                pass
            async with client.messages.stream(**ASK) as stream:
                assert await stream.get_final_text() == "Looking up Priya."

    asyncio.run(main())
    _, *calls = tracer.store.trace("latest")
    assert [call["attributes"] for call in calls] == [STREAMED, STREAMED]


def test_content_when_asked_for(tmp_path):
    tracer = Tracer(tmp_path / "c.sqlite3", capture_content=True)
    make(tracer).messages.create(**ASK)
    attributes = tracer.store.trace("latest")[0]["attributes"]
    assert "I am Priya" in attributes["input"]
    assert json.loads(attributes["output"])[1]["name"] == "find_policy"
    tracer.close()


def test_the_system_prompt_is_part_of_the_prompt(tracer, tmp_path):
    blocks = [{"type": "text", "text": "You answer Priya's questions."}]
    full = Tracer(tmp_path / "c.sqlite3", capture_content=True)
    for recorder in (tracer, full):
        client = make(recorder)
        with recorder.span("root"):
            client.messages.create(**ASK, system="You are a claims assistant.")
            client.messages.create(**ASK, system=blocks)
            client.messages.create(**ASK, system=anthropic.omit)
    _, *plain = tracer.store.trace("latest")
    assert not any("system" in call["attributes"] for call in plain)
    _, text, listed, omitted = full.store.trace("latest")
    assert text["attributes"]["system"] == "You are a claims assistant."
    assert json.loads(listed["attributes"]["system"]) == blocks
    assert "system" not in omitted["attributes"]
    full.close()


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


@pytest.mark.parametrize("name", ["with_options", "copy"])
def test_clients_made_from_a_traced_one_are_traced(tracer, name):
    client = make(tracer)
    with tracer.span("root"):
        patient = getattr(client, name)(timeout=60)
        patient.messages.create(**ASK)
        patient.with_options(max_retries=1).beta.messages.create(**ASK)
        client.messages.create(**ASK)
    assert patient.timeout == 60
    assert [s["kind"] for s in tracer.store.trace("latest")] == ["step", "llm", "llm", "llm"]


def test_other_clients_are_untouched(tracer):
    make(tracer)
    other = anthropic.Anthropic(
        api_key="k",
        base_url="https://api.example",
        http_client=httpx2.Client(transport=transport()),
    )
    other.messages.create(**ASK)
    assert tracer.store.traces() == []
