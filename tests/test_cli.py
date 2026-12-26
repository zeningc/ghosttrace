import json
from pathlib import Path

import pytest

from ghosttrace import Localizer, load_traces, save_traces
from ghosttrace.cli import main
from ghosttrace.content import HashingEncoder

EXAMPLES = Path(__file__).parents[1] / "examples" / "traces"


@pytest.fixture
def model(corpus, tmp_path):
    path = tmp_path / "model.pt"
    Localizer("ghosttrace", HashingEncoder(32)).fit(corpus, variants=1).save(path)
    return str(path)


def test_localize(model, capsys):
    assert main(["localize", str(EXAMPLES / "museum_lossy.jsonl"), "--model", model]) == 0
    assert "suspect spans" in capsys.readouterr().out
    main(["localize", str(EXAMPLES / "museum_lossy.jsonl"), "--model", model, "--json"])
    assert len(json.loads(capsys.readouterr().out)["spans"]) == 7


def test_inspect(capsys):
    assert main(["inspect", str(EXAMPLES / "museum_otlp.json")]) == 0
    assert "1 missing spans recovered" in capsys.readouterr().out


def test_evaluate(model, corpus, tmp_path, capsys):
    save_traces(corpus, tmp_path / "runs.jsonl")
    main(["evaluate", str(tmp_path / "runs.jsonl"), "--model", model, "--loss", "0.3"])
    assert "hit3" in capsys.readouterr().out


def test_convert(tmp_path):
    target = tmp_path / "out.jsonl"
    assert main(["convert", str(EXAMPLES / "museum_chat.json"), "-o", str(target)]) == 0
    assert len(load_traces(target)[0]) == 7


def test_errors_are_reported(tmp_path, capsys):
    assert main(["inspect", str(tmp_path / "missing.json")]) == 1
    assert "ghosttrace:" in capsys.readouterr().err


def test_methods(capsys):
    main(["methods"])
    assert "ghosttrace" in capsys.readouterr().out.split()
