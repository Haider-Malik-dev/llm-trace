import contextlib
import os
import re
import sqlite3
import subprocess
import sys
import time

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


def test_the_cached_part_of_a_prompt_counts(tracer):
    with tracer.span("root"):
        cached = {"cache_read_tokens": 50_000, "cache_write_tokens": 300}
        with tracer.span("claude", "llm", input_tokens=12, output_tokens=5, **cached):
            pass
        with tracer.span("claude", "llm", input_tokens=100, output_tokens=7):
            pass
    spans = tracer.store.trace("latest")
    _, first, second = as_text(spans).splitlines()
    assert first.endswith("50,312 in (50,000 cached), 5 out")
    assert second.endswith("100 in, 7 out")
    assert "tokens 50,412 in (50,000 cached), 12 out" in as_html(spans)
    (model,) = [s for s in tracer.store.stats() if s["name"] == "claude"]
    assert model["input_tokens"] == 50_412
    (run,) = tracer.store.traces()
    assert (run["input_tokens"], run["output_tokens"]) == (50_412, 12)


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


def test_cli_leaves_other_files_alone(tmp_path):
    notes = tmp_path / "notes.txt"
    notes.write_text("not a database, but longer than the header of one " * 10, encoding="utf-8")
    other = tmp_path / "customers.sqlite3"
    db = sqlite3.connect(other)
    db.execute("CREATE TABLE customers (id)")
    db.commit()
    db.close()
    before = other.read_bytes()
    for path in (notes, other, tmp_path):
        for command in ("list", "show", "stats", "html"):
            result = runner.invoke(app, [command, "--db", str(path)])
            assert result.exit_code == 2, result.output
            assert "is not a trace file" in result.output
    assert other.read_bytes() == before


def test_cli_reads_a_trace_file_while_the_app_writes_to_it(tmp_path):
    db = tmp_path / "t.sqlite3"
    tracer = Tracer(db)
    with tracer.span("first run"):
        pass
    app_writing = sqlite3.connect(db, isolation_level=None)
    app_writing.execute("BEGIN IMMEDIATE")
    result = runner.invoke(app, ["list", "--db", str(db)])
    assert result.exit_code == 0 and "first run" in result.output
    app_writing.close()
    tracer.close()


def test_control_characters_do_not_reach_the_terminal(tmp_path):
    db = tmp_path / "t.sqlite3"
    tracer = Tracer(db, capture_content=True)
    with contextlib.suppress(ValueError), tracer.span("read\x1b[2J mail\r\nall good", "to\bol"):
        raise ValueError("no \u202etxt.exe\nroot  step  1 ms")
    tracer.close()
    for command, lines in (("list", 1), ("show", 1), ("stats", 2)):
        shown = runner.invoke(app, [command, "--db", str(db)], color=True).stdout
        assert "read\\x1b[2J mail all good" in shown
        assert not re.search("[\x00-\x08\x0b-\x1f\u202e]", shown.replace("\r\n", "\n"))
        assert len(shown.splitlines()) == lines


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


def test_missing_folders_are_created(tmp_path):
    db, page = tmp_path / "logs" / "app" / "t.sqlite3", tmp_path / "out" / "run.html"
    with contextlib.closing(Tracer(db)) as tracer, tracer.span("first run"):
        pass
    assert runner.invoke(app, ["html", "--db", str(db), "-o", str(page)]).exit_code == 0
    assert "first run" in page.read_text(encoding="utf-8")
    result = runner.invoke(app, ["html", "--db", str(db), "-o", str(page.parent)])
    assert (result.exit_code, "cannot write" in result.stderr) == (2, True)


def test_cli_stats_of_the_last_hours(tmp_path, monkeypatch):
    db = tmp_path / "t.sqlite3"
    now = time.time_ns()
    with contextlib.closing(Tracer(db)) as tracer:
        for hours, tokens in ((30, 5_000), (2, 1_200)):
            monkeypatch.setattr("time.time_ns", lambda hours=hours: now - hours * 3600 * 10**9)
            with tracer.span("claude", "llm", input_tokens=tokens, output_tokens=40):
                pass
    monkeypatch.undo()

    def rows(*args):
        return runner.invoke(app, ["stats", "--db", str(db), *args]).output.splitlines()[1:]

    ((kind, name, calls, *_, tokens_in, tokens_out),) = map(str.split, rows())
    assert (kind, name, calls, tokens_in, tokens_out) == ("llm", "claude", "2", "6,200", "80")
    ((_, _, calls, *_, tokens_in, _),) = map(str.split, rows("--hours", "24"))
    assert (calls, tokens_in) == ("1", "1,200")
    assert rows("--hours", "1") == []


def test_cli_prunes_old_traces_for_good(tmp_path, monkeypatch):
    db = tmp_path / "t.sqlite3"
    tracer = Tracer(db)
    now = time.time_ns()
    day = 86_400 * 10**9
    for name, days in (("old secret", 40), ("long run", 31), ("new", 1)):
        monkeypatch.setattr("time.time_ns", lambda days=days: now - days * day)
        with tracer.span(name, note=f"{name} content " * 400):
            if name == "long run":  # still going 20 days ago
                monkeypatch.setattr("time.time_ns", lambda: now - 20 * day)
                with tracer.span("step"):
                    pass
    monkeypatch.undo()
    assert b"old secret content" in _bytes(tmp_path)

    result = runner.invoke(app, ["prune", "--older-than", "30", "--db", str(db)])
    assert (result.exit_code, result.output) == (0, "deleted 1 trace (1 spans)\n")
    assert [t["name"] for t in tracer.store.traces()] == ["new", "long run"]
    assert b"old secret content" not in _bytes(tmp_path)

    with tracer.span("after"):  # the app that has the file open goes on
        pass
    result = runner.invoke(app, ["prune", "--older-than", "0", "--db", str(db)])
    assert result.output == "deleted 3 traces (4 spans)\n"
    tracer.close()


def test_prune_on_a_file_that_is_in_use(tmp_path, monkeypatch):
    monkeypatch.setattr("llmtrace.store.CLOSE_WAIT_MS", 20)
    db = tmp_path / "t.sqlite3"
    with contextlib.closing(Tracer(db)) as tracer, tracer.span("first run"):
        pass
    with contextlib.closing(sqlite3.connect(db, isolation_level=None)) as writing:
        writing.execute("BEGIN IMMEDIATE")
        result = runner.invoke(app, ["prune", "--older-than", "0", "--db", str(db)])
    assert (result.exit_code, "locked" in result.stderr) == (2, True)


def _bytes(folder):
    return b"".join(path.read_bytes() for path in folder.iterdir())
