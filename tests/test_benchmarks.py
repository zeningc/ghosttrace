import json

import numpy as np
import pytest

pytest.importorskip("benchmarks", reason="needs a source checkout")

from benchmarks.datasets import traceelephant, whowhen, whowhen_pro
from benchmarks.protocol import CONDITIONS, FAMILIES, assign_folds, branch_donors

from .conftest import make_chain


def test_conditions_and_families():
    assert len(CONDITIONS) == 22
    assert sorted(c for family in FAMILIES.values() for c in family) == sorted(CONDITIONS)


def test_folds_are_disjoint_by_task():
    traces = []
    for i in range(60):
        trace = make_chain(6, f"run-{i}", 2, seed=i)
        trace.metadata = {"dataset": ("WW-AG", "Pro-Mag")[i % 2], "group": f"task-{i // 3}"}
        traces.append(trace)
    folds = assign_folds(traces)
    by_task = {}
    for trace, fold in zip(traces, folds, strict=True):
        assert by_task.setdefault(trace.metadata["group"], fold) == fold
    assert np.bincount(folds).min() > 0
    donors = branch_donors(traces, folds)
    assert sum(map(len, donors.values())) == len(traces)


def test_whowhen_loader(tmp_path):
    record = {
        "question": "How many?",
        "mistake_step": "1",
        "mistake_agent": "WebSurfer",
        "history": [
            {"role": "Orchestrator (-> WebSurfer)", "content": "Search."},
            {"role": "WebSurfer", "content": "Seven."},
        ],
    }
    for name in ("Algorithm-Generated", "Hand-Crafted"):
        folder = tmp_path / "Who&When" / name
        folder.mkdir(parents=True)
        (folder / "1.json").write_text(json.dumps(record))
    first, second = whowhen.load(tmp_path)
    assert (first.id, second.id) == ("WW-AG_1", "WW-HC_1")
    assert first["s0"].agent == "Orchestrator" and first["s0"].delegates_to == "(-> WebSurfer)"
    assert first.failure.spans == ("s1",) and first.failure.agents == ("WebSurfer",)


def test_traceelephant_loader(tmp_path):
    folder = tmp_path / "data" / "swe-agent" / "a"
    folder.mkdir(parents=True)
    meta = {"system_name": "swe-agent", "task_instruction": "Fix it.", "mistake_step": 2}
    message = {"content": "ls", "tool_calls": [{"function": {"name": "bash", "arguments": "{}"}}]}
    steps = [
        {
            "step_id": 1,
            "agent_name": "main",
            "output": "plain",
            "input": "[{'content': 'Fix it.'}]",
        },
        {"step_id": 2, "agent_name": "main", "output": str({"choices": [{"message": message}]})},
    ]
    (folder / "trace_metadata.json").write_text(json.dumps(meta))
    (folder / "step_records.json").write_text(json.dumps(steps))
    (trace,) = traceelephant.load(tmp_path)
    assert trace.failure.spans == ("s1",)
    assert trace["s1"].content == "ls\n[tool_call] bash {}"
    assert "Fix it." in trace["s0"].observation


def test_whowhen_pro_loader(tmp_path):
    turns = [
        [{"agent_id": f"A{k}", "output": f"{r}{k}", "is_injected": r == k == 1} for k in range(3)]
        for r in range(2)
    ]
    record = {
        "id": "x",
        "framework": "debate",
        "task": json.dumps({"query": "Who?"}),
        "trajectory": json.dumps([{"kind": "user"}, *({"turns": t} for t in turns)]),
        "ground_truth": json.dumps({"mode": "R1"}),
    }
    (tmp_path / "text.jsonl").write_text(json.dumps(record) + "\n")
    (trace,) = whowhen_pro.load(tmp_path)
    assert trace.layered and len(trace) == 6
    assert trace.failure.spans == ("s4",) and trace.failure.agents == ("A1",)
    assert trace.metadata["error_family"] == "R"
    assert not any("inject" in str(s.to_dict()) for s in trace)
