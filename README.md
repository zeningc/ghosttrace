# GhostTrace

GhostTrace finds the step that caused a multi-agent run to fail, and the agent that is responsible for
it. It works on the traces that production systems actually deliver: with missing records, concurrent
branches and failed attempts.

Most methods for this task read the execution log as a complete sequence and pick one of the recorded
steps. If the decisive record was dropped by an exporter, they cannot name it. GhostTrace infers the
position of missing spans from the causal context of the surviving ones, adds them to the execution
graph as *ghosts*, and lets them compete for the blame.

![Overview](docs/assets/overview.png)

The package contains

- a framework-neutral trace format with importers for OpenTelemetry (OTLP/JSON) and chat logs,
- a small tracer that writes the causal context needed for recovery,
- exact recovery of missing spans that have a surviving descendant,
- injection of telemetry faults for training and stress tests,
- the GhostTrace model with trained weights (68k parameters, runs on a CPU),
- twelve other localization methods behind the same interface,
- the full benchmark: 1,356 annotated failures under 22 telemetry conditions.

## Installation

Python 3.10 or later. From a clone of this repository:

```bash
pip install -e ".[text]"      # localizer with the default sentence encoder
pip install -e ".[all]"       # additionally the baselines and benchmark dependencies
```

The first call downloads the sentence encoder `all-MiniLM-L6-v2` (about 90 MB).

## Quick start

`examples/traces/museum_lossy.jsonl` is a failed run of five agents. The web searcher made up a year in
step 1, and the record of that step is missing.

```bash
ghosttrace localize examples/traces/museum_lossy.jsonl
```

```
trace museum-lossy

  suspect spans
  1.  40.0%  s3 lane 0 hop 3  ArchiveReader
             The city archive lists the inauguration of the annex on 12 May 1974. Source: https://...
  2.  30.6%  s1 lane 0 hop 1  WebSearcher (32%)  [record missing]
  3.  13.2%  s4 lane 0 hop 4  Coder
             ```python print(1974 - 1931) ```

  responsible agent
      47.2%  ArchiveReader
      20.9%  Orchestrator
      14.8%  Coder

  evidence loss 30.6%
  propagation   s3 -> s6
```

The missing step is ranked second, and 31% of the blame falls on a record that was never collected. This
is a sign to retrieve the record before acting on the top suspect. With the complete trace
(`museum.jsonl`), step 1 receives 90%.

The same in Python:

```python
from ghosttrace import Localizer, load_traces

localizer = Localizer.pretrained()
for trace in load_traces("runs.jsonl"):
    diagnosis = localizer.localize(trace)
    print(diagnosis.agent, diagnosis.decisive.span_id, diagnosis.evidence_loss)
```

`ghosttrace inspect <file>` prints the reconstructed graph without running a model.

## Your own traces

`load_traces` detects three formats: the native one, OTLP/JSON exports that follow the OpenTelemetry
GenAI conventions, and plain message lists such as `[{"name": "Coder", "content": "..."}]`.

Recovery needs a *causal stamp* on every span: the concurrency lane and the hop count inside the lane.
The built-in tracer writes it:

```python
from ghosttrace import Tracer

tracer = Tracer(task="Compare the two offers")
with tracer.span("Orchestrator") as span:
    span.output = "Read both offers in parallel."

north, south = tracer.fork(2)
with north.span("Reader") as span:
    span.output = "The total is 1240 EUR."
with south.span("Reader") as span:
    span.output = "The total is 1180 EUR."
tracer.join(north, south)

with tracer.span("Orchestrator") as span:
    span.output = "The second offer is cheaper."

trace = tracer.trace()
```

Existing OpenTelemetry spans can carry the stamp as attributes. Traces without stamps can be localized as
well, but only missing spans that a survivor names as its parent are recovered. See
[docs/trace-format.md](docs/trace-format.md).

## Training

The shipped weights were trained on the three public benchmarks listed below. They transfer poorly to
systems that differ from the training data (see [Results](#results)), so a new system should be trained
on its own annotated failures. An annotation is the id of the decisive span:

```json
{"trace_id": "run-17", "task": "...", "spans": [...], "failure": {"spans": ["s4"]}}
```

```bash
ghosttrace train runs.jsonl -o model.pt
ghosttrace evaluate held_out.jsonl --model model.pt --loss 0.3 --draws 3
ghosttrace localize new.jsonl --model model.pt
```

Training expands every run into faulted copies, so the annotated traces themselves should be complete. A
model for 1,000 traces trains in about 15 seconds on one CPU core, once the texts are encoded.

## Methods

Every method reads the same graphs and is selected by name, for example `Localizer("gat-ghost")`.

| Name | Input | Description |
|---|---|---|
| `ghosttrace` | recorded and missing spans | Evidence propagation with a null parent |
| `gat-ghost` | recorded and missing spans | Multi-head graph attention on the inputs of `ghosttrace` |
| `stemp-trace` | recorded and missing spans | Graph transformer with structural and logical-time bias |
| `dcsem-trace` | recorded and missing spans | Residuals of a structural equation model |
| `eigf-trace` | recorded and missing spans | Fusion of gradient boosting and GraphSAGE |
| `gat`, `gcn` | recorded spans | Graph networks on the causal graph |
| `gat-evidence` | recorded spans | `gat-ghost` without ghosts |
| `bilstm`, `mlp`, `lightgbm` | recorded order | Sequence and span classifiers |
| `pagerank`, `agenttrace` | recorded spans | Heuristics without training |

`stemp-trace`, `dcsem-trace` and `eigf-trace` transfer the central mechanism of methods from other
fields. They are adaptations, not reproductions of the original systems.
[docs/extending.md](docs/extending.md) shows how to add a method, an encoder or a data source.

## Results

Macro average over five trace collections from Who&When, TraceElephant and Who&When Pro. Five folds that
are disjoint by task, five training seeds (one for `lightgbm`). Step is the accuracy of the top-ranked span, Hit@3 the share
of runs whose decisive span is among the first three. All values in percent.

| Method | Complete: step | Hit@3 | Span loss: step | Hit@3 | Fan-out: step | Hit@3 | Combined: step | Hit@3 |
|---|---|---|---|---|---|---|---|---|
| `pagerank` | 14.3 | 32.9 | 13.9 | 33.1 | 14.5 | 29.3 | 10.5 | 23.2 |
| `agenttrace` | 14.8 | 35.6 | 13.6 | 33.4 | 9.9 | 25.4 | 7.1 | 20.2 |
| `lightgbm` | 30.2 | 62.3 | 26.6 | 51.7 | 24.0 | 46.5 | 20.2 | 39.2 |
| `mlp` | 35.4 | 64.2 | 30.0 | 53.1 | 28.7 | 52.9 | 22.7 | 42.1 |
| `bilstm` | 38.0 | 66.6 | 31.2 | 54.3 | 28.8 | 51.9 | 23.6 | 41.4 |
| `gat` | 37.4 | 66.6 | 31.2 | 54.3 | 33.4 | 59.1 | 27.7 | 48.0 |
| `stemp-trace` | 40.4 | 64.7 | 32.5 | 56.9 | 39.2 | 61.5 | 30.1 | 51.0 |
| `dcsem-trace` | 38.1 | 65.0 | 31.3 | 57.1 | 37.8 | 60.8 | 29.1 | 50.0 |
| `eigf-trace` | 40.0 | 66.9 | 31.4 | 57.5 | 38.3 | 62.2 | 27.6 | 48.8 |
| `ghosttrace` | 42.0 | 70.0 | 34.2 | **60.8** | 40.5 | 67.0 | **31.6** | 55.0 |
| `gat-ghost` | **42.9** | **70.4** | **34.3** | 60.6 | **41.0** | **68.0** | 31.5 | **55.7** |

On identical inputs, `ghosttrace` and `gat-ghost` do not differ significantly in accuracy. The gain over
the other methods stems from the ghost nodes, the dependency features and the training with injected
faults. The propagation layer of `ghosttrace` reaches this accuracy at about a quarter of the training
time.

If 30% of the spans are lost at random, all missing spans with a surviving descendant are recovered
without false positives. If the decisive record is among the lost ones, it is still listed among the
first three candidates in 55.5% of the runs. Methods restricted to recorded spans cannot list it at all.

The numbers above hold for systems that are represented in the training data. Training on the other
benchmarks only and testing on an unseen one gives much lower values (step accuracy / Hit@3, complete
traces, without the framework indicator that is used in the table above):

| Target | Trained on all benchmarks | Trained on the other benchmarks |
|---|---|---|
| Who&When, algorithm-generated | 39.4 / 76.3 | 16.2 / 51.3 |
| Who&When, hand-crafted | 19.7 / 47.9 | 2.4 / 27.9 |
| TraceElephant | 20.8 / 47.1 | 14.4 / 37.2 |
| Who&When Pro, Magentic-One | 50.1 / 82.0 | 26.7 / 53.9 |
| Who&When Pro, parallel systems | 80.8 / 96.5 | 31.2 / 64.2 |

All tables with confidence intervals are in [`benchmarks/results`](benchmarks/results).
[docs/reproduction.md](docs/reproduction.md) describes the protocol and the commands.

## Limitations

- A missing span is only visible if a later span survives. Losses at the end of a branch go unnoticed.
- Ghosts have no payload. The model infers their role from the context, and the agent of a ghost is a
  distribution rather than a fact.
- The faults in the benchmark are injected into recorded traces. Annotated failures with naturally
  defective telemetry are not publicly available.
- On complete human-annotated logs, multi-call LLM pipelines have reported higher step accuracy. The
  strengths of this approach are defective telemetry and cost.

## Repository layout

```
src/ghosttrace/    package: schema, io, tracing, recovery, faults, graph, models, localizer, cli
benchmarks/        data loaders, protocol, cross-validation, tables
docs/              trace format, method, extension guide, reproduction
examples/          quick start, live tracing, training on own data
tests/             test suite
```

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
```

## License

[Apache License 2.0](LICENSE). The benchmark datasets are not part of this repository and have their own
licenses. The shipped weights were trained on
[Who&When](https://github.com/mingyin1/Agents_Failure_Attribution) (MIT),
[TraceElephant](https://huggingface.co/datasets/TraceElephant/TraceElephant) (CC BY 4.0) and
[Who&When Pro](https://huggingface.co/datasets/Leoxx/whowhen_pro) (CC BY 4.0).
