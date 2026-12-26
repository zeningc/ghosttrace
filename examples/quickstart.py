"""Diagnose a failed run whose first search record never reached the collector."""

from pathlib import Path

from ghosttrace import Localizer, load_traces

trace = load_traces(Path(__file__).parent / "traces" / "museum_lossy.jsonl")[0]
diagnosis = Localizer.pretrained().localize(trace)

print(diagnosis.render())
print()
print("missing:", [s.span_id for s in diagnosis.spans if s.missing])
