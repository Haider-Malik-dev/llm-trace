# llm-trace

![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

Local tracing for LLM apps. It records model calls, tool calls and your own functions as nested spans
in one SQLite file, and shows a run as a tree in the terminal or as an HTML timeline.

When an agent takes twelve seconds or gives a strange answer, the first question is what it did. Hosted
tracing tools answer that well, but they need an account and receive your prompts. This is the small
version for a laptop or a single server: no service, no account, and prompts are not stored unless you
ask.

![Timeline of a claims agent: three model calls, three tool calls, one of them failed](docs/timeline.png)

## Usage

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

```python
import anthropic
from llmtrace import Tracer, instrument

tracer = Tracer("traces.sqlite3")
client = instrument(anthropic.Anthropic(), tracer)  # sync or async client


@tracer.trace(kind="tool")
def find_policy(number: str) -> dict: ...


with tracer.span("answer question"):
    client.messages.create(...)
    find_policy("MOT-20418")
```

Then look at it:

```console
$ llmtrace show
answer question    step     1.90 s
  claude-opus-5-5  llm      615 ms  812 in, 64 out
  find_policy      tool      82 ms
  claude-opus-5-5  llm      356 ms  934 in, 71 out
  list_claims      tool     154 ms
    claims query   step     154 ms
  find_policy      tool      81 ms    failed: LookupError
  claude-opus-5-5  llm      614 ms  1,310 in, 118 out
```

`llmtrace list` shows the latest runs, and `llmtrace html` writes the timeline as one file with no
scripts and no outside requests. `llmtrace stats` adds up all runs, or with `--hours 24` only the last
day: calls, failures, median and 95th percentile, and tokens in and out. Tokens in are the whole
prompt, the part that came from the prompt cache included; `show` also says how large that part was.

```console
$ llmtrace stats
kind  name                          calls  failed       p50       p95          in        out
llm   claude-opus-5-5                   3       0    643 ms    761 ms       3,056        253
step  answer question                   1       0    2.09 s    2.09 s
step  claims query                      1       0    151 ms    151 ms
tool  find_policy                       2       1     81 ms     86 ms
tool  list_claims                       1       0    151 ms    151 ms
```

The file grows with every run. `llmtrace prune --older-than 30` deletes the traces that had no new span
for 30 days and shrinks the file. The app can keep running. Deleted text is overwritten, not only
marked as free, because with `capture_content=True` it can be someone's data.

The output above and the picture come from `python examples/agent_demo.py`, which runs without an API
key. The replies in it are scripted: the real SDK talks to a mock transport, and the waiting times and
token counts are invented.

## What is recorded

| | Default | With `capture_content=True` |
| --- | --- | --- |
| Name, kind, start, duration, parent | yes | yes |
| Model, stop reason, request id, tools called | yes | yes |
| Input, output and cache tokens | yes | yes |
| Exception | type only | type and message |
| Prompts (system prompt included), replies, function arguments and results | no | yes, up to 20,000 characters each |

Content is off by default because prompts tend to hold customer data, and a trace file is easy to
attach to a ticket without thinking. The exception message counts as content for the same reason:
`no policy for jane@example.com` is personal data too.

## Overhead

Between 56 and 126 µs per span, SQLite writes included, depending on what else the computer was doing.
Those are the medians of five runs of `scripts/bench.py` on a laptop with a Core i5-4300M, each with
seven rounds of 5,000 spans and ten spans per trace. A model call takes hundreds of milliseconds, so
this does not show.

## How it works

| Module | Responsibility |
| --- | --- |
| `tracer.py` | Spans, the decorator, buffering, what counts as content |
| `sdk.py` | Wraps `messages.create`, `parse` and `stream` of one client, beta endpoint included |
| `streams.py` | Follows a streamed reply to its last event |
| `store.py` | The SQLite table, tree order, totals and percentiles |
| `render.py` | The text tree and the HTML page |

- **Nesting follows `contextvars`.** Parallel `asyncio` tasks each keep their own parent. Threads do
  not inherit context, so hand it over with `contextvars.copy_context().run(work)`.
- **One client is patched, not the library.** Other clients in the same process are untouched, except
  those made from it with `client.with_options()` or `client.copy()`, which are traced too.
- **Spans are written when a run finishes**, or every 100 spans. If the process is killed, up to 99
  finished spans of the current run are lost. Children whose parent never finished are still shown,
  and `llmtrace list` marks the run as not finished.
- **Tracing does not break the app.** If recording fails, the app still gets its own answer
  or its own exception. A value that cannot be stored as JSON is stored as text, and a span
  that ends after `close()` is dropped. If the file is locked or the disk is full, spans wait in
  memory (up to 10,000) for the next write and a warning is logged. Each write waits 0.1 s for a
  locked file, and the last one, when the program ends, 2 s.
- **Everything in the HTML is escaped**, because names and errors can contain text from outside. In
  the terminal a line break in them becomes a space, and a control character is shown (`\x1b`)
  instead of sent, so they cannot clear the screen or add lines of their own.

## Limits

- A streamed call is recorded when it opens and again when it ends, with its tokens and the time up
  to the last event. If the app leaves a stream without closing it, only the first record is there:
  no tokens, and a duration that ends when the stream opened. Raw responses that are streamed
  (`with_streaming_response`, or `with_raw_response` with `stream=True`) are always recorded like
  that.
- Tokens, but no cost. Prices change, and
  [llm-gateway](https://github.com/Haider-Malik-dev/llm-gateway) already keeps a cost log.
- One machine. There is no export to OpenTelemetry.

## License

MIT
