# Method

![Overview](assets/overview.png)

## 1. Recovery

`ghosttrace.recovery.recover` receives the stamps of the surviving records and of their parents. It
returns the stamps of missing spans and the links between them. A missing span becomes a *ghost*: a
node without payload that can be blamed like any other span. The function never sees a dropped record.

The agent of a ghost is unknown. It is represented by a distribution over the agents of the trace,
which is computed from hand-over counts (`graph._identify`). In a concurrent round, agents that
already occupy another span of the round are ruled out.

## 2. Features

`graph.build_graph` describes every node by 67 features (`NODE_FEATURES`) and a sentence embedding. The
groups are listed in `FEATURE_GROUPS`:

- `lexical`: length, code, links, and cues such as errors, hedging and inability
- `role`, `framework`, `position`
- `dependency`: relations to causal ancestors and descendants

The central dependency features are *novelty*, the share of the tokens of a span that occur neither in
the task nor in any ancestor, and *reuse*, the share of these new tokens that a descendant repeats. A
span that introduces an unsupported fact on which later spans build scores high on both. All dependency
features follow causal order, so they do not change when concurrent branches are interleaved
differently.

Every node has up to eight candidate dependencies: its causal parents, the latest earlier span of the
same agent, and the ancestors whose content it repeats most. Edges carry 13 features
(`EDGE_FEATURES`).

## 3. Propagation

`models.ghosttrace.GhostTraceNet` weights the candidate dependencies of a node with a softmax that
includes a learned null parent. The weights of a node therefore sum to less than one, and the remainder
is the degree to which its state does not stem from any parent. One bidirectional update combines a node
with its parents and children. Two linear heads score recorded spans and ghosts, and a softmax over all
nodes gives the blame distribution.

## 4. Training

Annotated traces with defective telemetry do not exist. `faults.inject` creates them from complete
traces: lost records (random, bursts, outages of an agent), lost payloads, failed attempts and
concurrent branches. One variant per trace is drawn in every epoch. If the decisive span was dropped,
its ghost is the training target. If it cannot be recovered, the variant is skipped.

## Outputs

`Diagnosis` contains

- `spans`: all candidates with their probabilities, including missing ones
- `agents`: blame per agent
- `evidence_loss`: total probability of ghosts. High values indicate that the decisive record is
  probably missing and that more telemetry should be collected before acting on the result
- `path`: the chain of dependencies with the largest product of weights from the top suspect to the
  last span
