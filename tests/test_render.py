import os
import re
import subprocess
import sys

from typer.testing import CliRunner

from llmtrace import Tracer
from llmtrace.cli import app
from llmtrace.render import as_html, as_text, duration

runner = CliRunner()


def test_duration_units():
    assert [duration(n) for n in (1_500, 42_000_000, 1_234_000_000)] == ["2 µs", "42 ms", "1.23 s"]


def test_text_tree(tracer):
    with tracer.span("root"), tracer.span("claude", "llm", input_tokens=1200, output_tokens=40):
        pass
    first, second = as_text(tracer.store.trace("latest")).splitlines()
    assert first.startswith("root ")
    assert second.startswith("  claude")
    assert second.endswith("1,200 in, 40 out")


def test_html_escapes_everything(tmp_path):
    tracer = Tracer(tmp_path / "x.sqlite3")
    bad = "<script>alert(1)</script>"
    with tracer.span(bad, bad, **{bad: bad, "list": [bad]}):
        pass
    page = as_html(tracer.store.trace("latest"))
    assert "<script" not in page
    assert page.count("&lt;script&gt;") >= 5
    tracer.close()


def test_html_loads_nothing_from_outside(tracer):
    with tracer.span("root"):
        pass
    page = as_html(tracer.store.trace("latest"))
    assert not re.search(r"https?://|src=|@import|url\(", page)


def test_bars_stay_inside_the_track(tracer):
    with tracer.span("root"):
        for _ in range(5):
            with tracer.span("child"):
                pass
    page = as_html(tracer.store.trace("latest"))
    for left, width in re.findall(r"left:([\d.]+)%;width:([\d.]+)%", page):
        assert float(left) + float(width) <= 100.01


def test_token_counts_that_are_missing_or_not_numbers(tracer):
    with tracer.span("root"):
        with tracer.span("claude", "llm", input_tokens=None, output_tokens=40):
            pass
        with tracer.span("claude", "llm", input_tokens="12", output_tokens=None):
            pass
        with tracer.span("claude", "llm", input_tokens="many", output_tokens=2):
            pass
    spans = tracer.store.trace("latest")
    _, first, second, third = as_text(spans).splitlines()
    assert first.endswith("0 in, 40 out")
    assert "out" not in second
    assert third.endswith("0 in, 2 out")
    assert "tokens 12 in, 42 out" in as_html(spans)
    (model,) = [s for s in tracer.store.stats() if s["name"] == "claude"]
    assert (model["input_tokens"], model["output_tokens"]) == (12, 42)
    (run,) = tracer.store.traces()
    assert f"{run['input_tokens']} {run['output_tokens']}" == "12 42"


def test_html_shows_other_alphabets_as_they_are(tracer):
    with tracer.span("root", cities=["Zürich", "كراچی"]):
        pass
    page = as_html(tracer.store.trace("latest"))
    assert "Zürich" in page and "كراچی" in page


def test_cli_output_that_a_windows_code_page_cannot_hold(tmp_path):
    db = tmp_path / "t.sqlite3"
    tracer = Tracer(db)
    with tracer.span("検索", note="cut inside an emoji: \ud83d"):
        pass
    tracer.close()
    # What a pipe gets on Windows.
    env = {**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0"}
    for command in ("list", "show", "stats"):
        result = subprocess.run(
            [sys.executable, "-m", "llmtrace.cli", command, "--db", str(db)],
            capture_output=True,
            env=env,
        )
        assert result.returncode == 0, result.stderr.decode()
        assert "検索" in result.stdout.decode("utf-8")
    out = tmp_path / "t.html"
    assert runner.invoke(app, ["html", "--db", str(db), "-o", str(out)]).exit_code == 0
    assert "cut inside an emoji: ?" in out.read_text(encoding="utf-8")


def test_cli(tmp_path):
    db = tmp_path / "t.sqlite3"
    tracer = Tracer(db)
    with tracer.span("answer question"):
        pass
    tracer.close()
    assert "not finished" not in runner.invoke(app, ["list", "--db", str(db)]).output
    for command in ("list", "show", "stats"):
        result = runner.invoke(app, [command, "--db", str(db)])
        assert result.exit_code == 0, result.output
        assert "answer question" in result.output
    out = tmp_path / "t.html"
    assert runner.invoke(app, ["html", "--db", str(db), "-o", str(out)]).exit_code == 0
    assert out.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")
    assert runner.invoke(app, ["show", "nope", "--db", str(db)]).exit_code == 1
    assert runner.invoke(app, ["list", "--db", str(tmp_path / "no.sqlite3")]).exit_code == 2


def test_cli_marks_a_run_that_never_finished(tmp_path):
    db = tmp_path / "t.sqlite3"
    tracer = Tracer(db)
    with tracer.span("nightly run"):
        with tracer.span("step"):
            pass
        tracer.close()
    result = runner.invoke(app, ["list", "--db", str(db)])
    assert "step  (1 spans" in result.output
    assert result.output.rstrip().endswith("not finished)")
    assert runner.invoke(app, ["show", "--db", str(db)]).exit_code == 0
