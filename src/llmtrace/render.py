"""Show one trace as text or as a single HTML file."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from html import escape
from typing import Any

from llmtrace.store import PROMPT, count, prompt_tokens

# Characters that move the cursor, change the terminal or turn the text around.
CONTROL = re.compile("[\x00-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")


def one_line(text: str) -> str:
    """Text for one line of a terminal. A name or an error can hold what a model or a user wrote."""
    text = " ".join(text.splitlines())
    return CONTROL.sub(lambda m: m.group().encode("unicode_escape").decode(), text)


def duration(ns: int) -> str:
    if ns < 1_000_000:
        return f"{ns / 1000:.0f} µs"
    if ns < 1_000_000_000:
        return f"{ns / 1e6:.0f} ms"
    return f"{ns / 1e9:.2f} s"


def when(ns: int) -> str:
    return datetime.fromtimestamp(ns / 1e9, UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


def tokens(attributes: dict) -> str:
    if attributes.get("output_tokens") is None:
        return ""
    cached = count(attributes, "cache_read_tokens")
    note = f" ({cached:,} cached)" if cached else ""
    return f"{prompt_tokens(attributes):,} in{note}, {count(attributes, 'output_tokens'):,} out"


def as_text(spans: list[dict]) -> str:
    names = [f"{'  ' * s['depth']}{one_line(s['name'])}" for s in spans]
    width = max(map(len, names))
    lines = []
    for name, span in zip(names, spans, strict=True):
        kind = one_line(span["kind"])
        parts = [f"{name:<{width}}", f"{kind:<5}", f"{duration(span['duration_ns']):>8}"]
        parts += [tokens(span["attributes"])]
        parts += [f"failed: {one_line(span['error'])}"] if span["error"] else []
        lines.append("  ".join(parts).rstrip())
    return "\n".join(lines)


STYLE = """
:root { color-scheme: light dark; --ink: #1c2430; --dim: #5b6675; --line: #dfe3e8; --bg: #fff;
  --llm: #3f6fb5; --tool: #2f8f6b; --step: #8a94a3; --bad: #b3362b; }
@media (prefers-color-scheme: dark) { :root { --ink: #e6e9ee; --dim: #9aa5b4; --line: #333c48;
  --bg: #161b22; --llm: #7ea6e0; --tool: #5fbd98; --step: #7b8696; --bad: #ef8a80; } }
* { box-sizing: border-box; }
body { margin: 0 auto; max-width: 1080px; padding: 32px 24px; background: var(--bg);
  color: var(--ink); font: 15px/1.45 system-ui, sans-serif; }
h1 { font-size: 22px; margin: 0 0 4px; overflow-wrap: anywhere; }
p { margin: 0 0 24px; color: var(--dim); }
details { border-top: 1px solid var(--line); }
details:last-of-type { border-bottom: 1px solid var(--line); }
summary { display: grid; grid-template-columns: minmax(180px, 34%) 1fr 74px; gap: 16px;
  align-items: center; padding: 8px 0; cursor: pointer; list-style: none; }
summary::-webkit-details-marker { display: none; }
summary:focus-visible { outline: 2px solid var(--llm); outline-offset: 2px; }
.name { overflow-wrap: anywhere; }
.name small { display: block; color: var(--dim); font-size: 13px; }
.track { position: relative; height: 14px; }
.bar { position: absolute; top: 0; height: 14px; min-width: 2px; border-radius: 2px;
  background: var(--step); }
.llm .bar { background: var(--llm); }
.tool .bar { background: var(--tool); }
.failed .bar { background: var(--bad); }
.failed small { color: var(--bad); }
.time { text-align: right; font-variant-numeric: tabular-nums; }
dl { margin: 0; padding: 4px 0 16px; display: grid; grid-template-columns: max-content 1fr;
  gap: 4px 16px; font-size: 14px; }
dt { color: var(--dim); }
dd { margin: 0; white-space: pre-wrap; overflow-wrap: anywhere; }
@media (max-width: 640px) { summary { grid-template-columns: 1fr 74px; }
  .track { grid-row: 2; grid-column: 1 / -1; } }
"""


def as_html(spans: list[dict]) -> str:
    """A page with no scripts and no outside requests. Every value is escaped."""
    root = spans[0]
    begin = min(s["start_ns"] for s in spans)
    total = max(max(s["start_ns"] + s["duration_ns"] for s in spans) - begin, 1)
    llm = [s for s in spans if s["kind"] == "llm"]
    used = tokens(
        {key: sum(count(s["attributes"], key) for s in llm) for key in (*PROMPT, "output_tokens")}
    )
    title = escape(root["name"])
    calls = f"{len(llm)} model call{'' if len(llm) == 1 else 's'}"
    summary = f"{when(begin)}. {duration(total)}, {len(spans)} spans, {calls}, tokens {used}."
    rows = "\n".join(_row(s, begin, total) for s in spans)
    return (
        f'<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        f'<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{title}</title>\n<style>{STYLE}</style>\n</head>\n<body>\n"
        f"<h1>{title}</h1>\n<p>{escape(summary)}</p>\n{rows}\n</body>\n</html>\n"
    )


def _shown(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _row(span: dict, begin: int, total: int) -> str:
    left = (span["start_ns"] - begin) / total * 100
    width = min(span["duration_ns"] / total * 100, 100 - left)
    kind = span["kind"] if span["kind"] in ("llm", "tool") else "step"
    note = f"failed: {span['error']}" if span["error"] else tokens(span["attributes"])
    small = f"<small>{escape(note)}</small>" if note else ""
    fields = {"kind": span["kind"], "started": when(span["start_ns"]), **span["attributes"]}
    details = "".join(
        f"<dt>{escape(str(k))}</dt><dd>{escape(_shown(v))}</dd>" for k, v in fields.items()
    )
    return (
        f'<details class="{kind}{" failed" if span["error"] else ""}"><summary>'
        f'<span class="name" style="padding-left:{span["depth"] * 18}px">'
        f"{escape(span['name'])}{small}</span>"
        f'<span class="track"><span class="bar" style="left:{left:.3f}%;width:{width:.3f}%">'
        f'</span></span><span class="time">{duration(span["duration_ns"])}</span></summary>'
        f"<dl>{details}</dl></details>"
    )
