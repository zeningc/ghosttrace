"""Train a localizer on your own annotated runs.

python examples/train_custom.py runs.jsonl model.pt

Each trace needs a ``failure`` entry that names its decisive span, see docs/trace-format.md. A fifth
of the traces is held out to measure accuracy with and without lost records.
"""

import sys

import numpy as np

from ghosttrace import FaultConfig, Localizer, load_traces

source, target = sys.argv[1:]
traces = load_traces(source)
order = np.random.default_rng(0).permutation(len(traces))
split = len(traces) // 5
held_out, training = [[traces[i] for i in ids] for ids in (order[:split], order[split:])]

localizer = Localizer("ghosttrace").fit(training)
for name, faults in {"complete": None, "30% loss": FaultConfig(loss=0.3)}.items():
    result = localizer.evaluate(held_out, faults, draws=1 if faults is None else 3)
    print(name, {metric: round(result[metric], 3) for metric in ("step", "agent", "hit3")})
localizer.save(target)
