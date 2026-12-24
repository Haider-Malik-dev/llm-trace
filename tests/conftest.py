import pytest

from llmtrace import Tracer


@pytest.fixture
def tracer(tmp_path):
    tracer = Tracer(tmp_path / "t.sqlite3")
    yield tracer
    tracer.close()
