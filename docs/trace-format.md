# Trace format

A trace is one failed run. It holds the span records that reached the collector, in the order in
which they arrived. Files contain one JSON object per line (`.jsonl`) or a single object (`.json`).

```json
{
  "trace_id": "museum",
  "task": "In which year did the museum open?",
  "topology": "lanes",
  "roster": ["Orchestrator", "WebSearcher"],
  "spans": [
    {"id": "s0", "agent": "Orchestrator", "role": "orchestrator", "lane": 0, "hop": 0,
     "parents": [], "content": "Plan: ...", "delegates_to": "WebSearcher"},
    {"id": "s2", "agent": "Orchestrator", "role": "orchestrator", "lane": 0, "hop": 2,
     "parents": [{"id": "s1", "lane": 0, "hop": 1}], "content": "The museum opened in 1931."}
  ],
  "failure": {"spans": ["s1"], "agents": ["WebSearcher"]}
}
```

Span `s1` has no record in this example. Its position is still known, because `s2` names it as its
parent.

## Trace fields

| Field | Required | Meaning |
|---|---|---|
| `spans` | yes | List of span records |
| `trace_id` | no | Identifier, defaults to the file name |
| `task` | no | The request that the run had to solve. Used to tell given facts from new ones |
| `framework` | no | Name of the agent framework |
| `topology` | no | `lanes` for forked and joined branches, `layers` for synchronous rounds in which every agent reads the whole previous round, `auto` (default) to detect layers |
| `roster` | no | Agents of the team. Needed for agents that may have lost all of their records, since a missing span can only be attributed to a known agent |
| `failure` | for training | `spans`: ids of the decisive spans. `agents`: responsible agents, derived from the spans if omitted |
| `metadata` | no | Free-form |

## Span fields

| Field | Required | Meaning |
|---|---|---|
| `id` | yes | Unique within the trace |
| `agent` | yes | Agent or tool that produced the span |
| `content` | no | Output text. `null` or absent marks a lost payload |
| `role` | no | `human`, `orchestrator`, `tool` or `worker`. Guessed from the agent name if omitted |
| `parents` | no | Causal parents: ids, or objects with `id`, `lane` and `hop` |
| `lane`, `hop` | recommended | Causal stamp, see below |
| `forked_from` | no | `[lane, hop]` of the span at which the lane was forked |
| `observation` | no | Last input that the agent received |
| `delegates_to` | no | Agent that the span hands over to |

## Causal stamps

A stamp consists of the concurrency lane and the number of earlier spans in that lane. It is assigned
when a span starts and travels with the call context. Two kinds of evidence reveal a missing record:

1. a surviving span names a parent that has no record,
2. the hop count of a lane has a gap.

Spans at the end of a lane that have no surviving descendant leave no trace and cannot be recovered.

What can be recovered depends on what the records contain:

| Records contain | Recovered |
|---|---|
| ids, parents, lane and hop | every missing span with a surviving descendant |
| ids and parents only | missing spans that a survivor names directly |
| recorded order only | nothing, the log is read as a complete sequence |

In the experiments on random loss, parent ids alone revealed 93%, 77% and 61% of the recoverable
spans at loss rates of 10%, 30% and 50%.

## Writing stamps

`ghosttrace.Tracer` records runs with stamps and has no dependencies:

```python
from ghosttrace import Tracer

tracer = Tracer(task="Compare the two offers")
with tracer.span("Orchestrator") as span:
    span.output = plan()

left, right = tracer.fork(2)  # one lane per concurrent branch
...
tracer.join(left, right)  # the next span depends on both
trace = tracer.trace()
```

A branch that continues in another process sends `branch.carrier()` along with the request. The
receiver calls `Branch.resume(carrier, sink)`.

Existing OpenTelemetry instrumentation can attach the same information to its spans:

```python
from ghosttrace.io.otlp import to_attributes

otel_span.set_attributes(to_attributes(span))
```

## OpenTelemetry exports

`load_traces` accepts OTLP/JSON files. Agent names, operations and messages follow the GenAI semantic
conventions (`gen_ai.agent.name`, `gen_ai.operation.name`, `gen_ai.output.messages`). The corresponding
attributes of OpenInference and OpenLLMetry are read as fallbacks. Spans that only enclose other
operations are dropped, and their agent name is passed on to the enclosed spans.

If the spans carry no `ghosttrace.*` attributes, causal links are derived from start and end times. The
resulting graph is suitable for localization, but missing records remain invisible.

## Chat logs

Lists of messages are read as sequential traces. The agent is taken from `name`, `agent`, `agent_name`,
`source`, `sender` or `role`, in this order. A log can be wrapped as
`{"task": "...", "messages": [...]}`.
