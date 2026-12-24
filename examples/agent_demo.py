"""A claims agent with two tools, traced end to end.

The replies are scripted: the real Anthropic SDK talks to a mock transport, so this runs
without an API key. Waiting times and token counts are made up. Everything the tracer does
with them is real.

    python examples/agent_demo.py
    llmtrace show
    llmtrace html
"""

from __future__ import annotations

import json
import time

import anthropic
import httpx2

from llmtrace import Tracer, instrument

MODEL = "claude-opus-5-5"
SCRIPT = [
    (0.42, (812, 64), [("find_policy", {"number": "MOT-20418"})]),
    (
        0.35,
        (934, 71),
        [("list_claims", {"policy": "MOT-20418"}), ("find_policy", {"number": "MOT-2"})],
    ),
    (0.61, (1310, 118), "MOT-20418 has one open claim, CLM-771, waiting for a repair invoice."),
]


def scripted_api() -> httpx2.MockTransport:
    replies = iter(SCRIPT)

    def handle(request: httpx2.Request) -> httpx2.Response:
        wait, (tokens_in, tokens_out), reply = next(replies)
        time.sleep(wait)
        if isinstance(reply, str):
            blocks = [{"type": "text", "text": reply}]
        else:
            blocks = [
                {"type": "tool_use", "id": f"toolu_{i}", "name": name, "input": args}
                for i, (name, args) in enumerate(reply)
            ]
        body = {
            "id": "msg_demo",
            "type": "message",
            "role": "assistant",
            "model": MODEL,
            "content": blocks,
            "stop_reason": "end_turn" if isinstance(reply, str) else "tool_use",
            "stop_sequence": None,
            "usage": {"input_tokens": tokens_in, "output_tokens": tokens_out},
        }
        return httpx2.Response(200, json=body, headers={"request-id": "req_demo"})

    return httpx2.MockTransport(handle)


tracer = Tracer()
client = instrument(
    anthropic.Anthropic(
        api_key="not-a-key",
        base_url="https://api.example",
        http_client=httpx2.Client(transport=scripted_api()),
    ),
    tracer,
)


@tracer.trace(kind="tool")
def find_policy(number: str) -> dict:
    time.sleep(0.08)
    if number != "MOT-20418":
        raise LookupError(f"no policy {number}")
    return {"number": number, "holder": "A. Example", "status": "active"}


@tracer.trace(kind="tool")
def list_claims(policy: str) -> list[dict]:
    with tracer.span("claims query", rows=1):
        time.sleep(0.15)
    return [{"id": "CLM-771", "status": "open", "waiting_for": "repair invoice"}]


TOOLS = {"find_policy": find_policy, "list_claims": list_claims}


@tracer.trace("answer question")
def answer(question: str) -> str:
    messages: list[dict] = [{"role": "user", "content": question}]
    while True:
        message = client.messages.create(model=MODEL, max_tokens=1024, messages=messages)
        if message.stop_reason != "tool_use":
            return "".join(b.text for b in message.content if b.type == "text")
        messages.append({"role": "assistant", "content": message.content})
        results = []
        for block in message.content:
            if block.type != "tool_use":
                continue
            result = {"type": "tool_result", "tool_use_id": block.id}
            try:
                result["content"] = json.dumps(TOOLS[block.name](**block.input))
            except LookupError as error:
                result |= {"content": str(error), "is_error": True}
            results.append(result)
        messages.append({"role": "user", "content": results})


if __name__ == "__main__":
    print(answer("Is anything outstanding on policy MOT-20418?"))
    tracer.close()
