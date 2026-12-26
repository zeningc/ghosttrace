# Reproducing the experiments

The study covers 1,356 failed runs from three public benchmarks under 22 telemetry conditions, with
five task-disjoint folds and five training seeds.

## Data

| Benchmark | Source | License |
|---|---|---|
| Who&When | https://github.com/mingyin1/Agents_Failure_Attribution | MIT |
| TraceElephant | https://huggingface.co/datasets/TraceElephant/TraceElephant | CC BY 4.0 |
| Who&When Pro | https://huggingface.co/datasets/Leoxx/whowhen_pro | CC BY 4.0 |

Arrange the files as follows. The repository does not redistribute them.

```
data/
  whowhen/Who&When/Algorithm-Generated/*.json
  whowhen/Who&When/Hand-Crafted/*.json
  traceelephant/data/<system>/<trace>/trace_metadata.json
  traceelephant/data/<system>/<trace>/step_records.json
  whowhen_pro/text.jsonl
```

For TraceElephant, unpack `data.zip`. For Who&When Pro, copy `data/text.jsonl`.

## Run

```bash
pip install -e ".[all]"
python -m benchmarks.prepare --data data --cache cache

for seed in 10 11 12 13 14; do
  for method in ghosttrace ghosttrace-no-ghosts ghosttrace-no-evidence ghosttrace-no-propagation \
                mlp bilstm gcn gat gat-evidence gat-ghost stemp-trace dcsem-trace eigf-trace; do
    python -m benchmarks.run $method --seed $seed
  done
  for method in ghosttrace mlp bilstm gat; do
    python -m benchmarks.run $method --seed $seed --complete-only
  done
done
for method in uniform last-span pagerank agenttrace; do python -m benchmarks.run $method; done
python -m benchmarks.run lightgbm --seed 0

python -m benchmarks.summarize --runs runs --output tables
python -m benchmarks.efficiency --data data --cache cache
python -m benchmarks.transfer --cache cache
```

No GPU is needed. `prepare` takes about 25 minutes on two cores, most of it for sentence embeddings.
One seed of `ghosttrace` takes a little over a minute, one seed of `stemp-trace` about nine minutes, and
one seed of `eigf-trace` about 40 minutes on a single core, because it fits two boosting models per fold.
The cache occupies 1.6 GB.

A full run of `ghosttrace` from the raw data matches the published macro averages within 0.1 points.
Methods that were run with a single seed, in particular `lightgbm`, vary more: its step accuracy on
complete traces lies between 27% and 32%, depending on the seed.

## Conditions

| Name | Fault |
|---|---|
| `complete` | none |
| `random-10` ... `random-50` | spans dropped independently |
| `burst-10`, `-30`, `-50` | contiguous runs of spans dropped |
| `outage-10`, `-30`, `-50` | records of one agent after another disappear from a random onset |
| `payload-10`, `-30`, `-50` | record kept, content lost |
| `retry-20`, `-40`, `-60` | failed attempts before worker and tool spans |
| `fanout-1`, `-2`, `-3` | benign concurrent branches |
| `stress` | 30% random loss, 30% retries and two branches |

Faults are drawn from fixed seeds and are identical for all methods. Every faulted condition uses three
draws per trace. Folds are disjoint by task across all benchmarks, because the benchmarks share source
questions.

## Reference results

`benchmarks/results` holds the published numbers:

| File | Content |
|---|---|
| `complete.csv` | step and agent accuracy per benchmark on complete traces |
| `families.csv` | macro averages per fault family |
| `conditions.csv` | every method, condition and benchmark |
| `paired_gain.csv` | paired differences to GhostTrace with 95% confidence intervals and Holm-adjusted p-values, for all, human-annotated and injected failures |
| `lost_decisive_span.csv` | Hit@3 when the decisive record is lost or kept, and the quality of the evidence-loss alarm |
| `efficiency.csv` | parameters, training time and latency on one core |
| `transfer.csv` | accuracy on benchmarks that were excluded from training |
