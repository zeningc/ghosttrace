"""Record a concurrent run with causal stamps, lose some records and recover their positions."""

from concurrent.futures import ThreadPoolExecutor

from ghosttrace import Tracer, reconstruct

tracer = Tracer(task="Compare the two offers")

with tracer.span("Orchestrator") as span:
    span.output = "Plan: read both offers in parallel, then compare the totals."

offers = tracer.fork(2)


def read(branch, name, total):
    with branch.span("Browser", role="tool") as span:
        span.output = f"Opened the offer of {name}."
    with branch.span(f"Reader-{name}") as span:
        span.output = f"The total of {name} is {total} EUR."


with ThreadPoolExecutor(2) as pool:
    for future in [
        pool.submit(read, offers[0], "north", 1240),
        pool.submit(read, offers[1], "south", 1180),
    ]:
        future.result()

tracer.join(*offers)
with tracer.span("Orchestrator") as span:
    span.output = "Final answer: the offer of south is 60 EUR cheaper."

trace = tracer.trace()
survivors = [s for s in trace if s.stamp not in {(1, 1), (2, 0)}]

for node in reconstruct(trace.with_spans(survivors)):
    label = "missing" if node.ghost else node.span.agent
    parents = [tuple(p.stamp) for p in node.parents]
    print(f"lane {node.stamp.lane} hop {node.stamp.hop}  {label:<14} parents {parents}")
