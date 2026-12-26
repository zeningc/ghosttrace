# Extending the framework

## A new localization method

A method assigns a probability to every node of an `ExecutionGraph`. Register it under a name and it
is available in the API, the command line and the benchmark runner.

```python
import numpy as np
from ghosttrace import Localizer
from ghosttrace.models import register
from ghosttrace.models.heuristics import HeuristicScorer


@register("first-hedge")
class FirstHedge(HeuristicScorer):
    """Blames the first span that contains hedging language."""

    view = "contracted"  # "ghost", "contracted" or "sequence"

    def score(self, graph):
        weight = graph.feature("has_hedge") * np.exp(-np.arange(len(graph))) + 1e-6
        return weight / weight.sum()


Localizer("first-hedge").localize(trace)
```

Neural methods derive from `NetworkScorer` and implement `build()`, which returns a module that maps a
`Batch` to log-probabilities. Training, batching, saving and loading are inherited.

```python
from torch import nn
from ghosttrace.models import NetworkScorer, register
from ghosttrace.models.layers import NodeEncoder, log_posterior


class Net(nn.Module):
    def __init__(self, hidden=64, embedding_dim=384):
        super().__init__()
        self.encoder = NodeEncoder(hidden, embedding_dim)
        self.score = nn.Linear(hidden, 1)

    def forward(self, batch):
        return log_posterior(self.score(self.encoder(batch)).squeeze(-1), batch.mask)


@register("encoder-only")
class EncoderOnly(NetworkScorer):
    def build(self):
        return Net(**self.options)
```

The view determines the input. `ghost` contains recorded spans and recovered ghosts, `contracted` only
recorded spans with bridged gaps, and `sequence` the recorded order without causal links.

## Another text encoder

Any object with `name`, `dim` and `encode(texts) -> array` works. Vectors should have unit length.

```python
Localizer("ghosttrace", encoder=MyEncoder()).fit(traces)
```

`HashingEncoder` needs no model download. The shipped weights require the default encoder.

## Another trace source

Convert the source to `Trace` and `Span` objects, or write the [native format](trace-format.md).
`benchmarks/datasets` contains three complete loaders.
