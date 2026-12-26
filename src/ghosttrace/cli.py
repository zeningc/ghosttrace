"""Command line interface."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .faults import LOSS_MODES, FaultConfig
from .io import load_traces, save_traces
from .recovery import reconstruct
from .schema import Trace, TraceError


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return args.run(args)
    except (TraceError, FileNotFoundError, ImportError) as error:
        print(f"ghosttrace: {error}", file=sys.stderr)
        return 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ghosttrace", description="Failure localization for multi-agent execution traces."
    )
    parser.add_argument("--version", action="version", version=f"ghosttrace {__version__}")
    commands = parser.add_subparsers(required=True, metavar="command")

    p = commands.add_parser("localize", help="rank the suspect spans and agents of failed runs")
    p.add_argument("traces", type=Path)
    p.add_argument("--model", type=Path, help="trained model, default: the shipped one")
    p.add_argument("--top", type=int, default=3, metavar="K")
    p.add_argument("--json", action="store_true", help="print one JSON object per trace")
    p.set_defaults(run=_localize)

    p = commands.add_parser("inspect", help="show the execution graph and the missing spans")
    p.add_argument("traces", type=Path)
    p.set_defaults(run=_inspect)

    p = commands.add_parser("train", help="train a localizer on annotated traces")
    p.add_argument("traces", type=Path, nargs="+")
    p.add_argument("-o", "--output", type=Path, required=True)
    p.add_argument("--method", default="ghosttrace")
    p.add_argument("--variants", type=int, default=7, help="fault variants per trace")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(run=_train)

    p = commands.add_parser("evaluate", help="measure accuracy on annotated traces")
    p.add_argument("traces", type=Path, nargs="+")
    p.add_argument("--model", type=Path)
    p.add_argument("--loss", type=float, default=0.0, metavar="RATE")
    p.add_argument("--mode", choices=LOSS_MODES, default="random")
    p.add_argument("--retry", type=float, default=0.0, metavar="RATE")
    p.add_argument("--fan-out", type=int, default=0, metavar="N")
    p.add_argument("--draws", type=int, default=1, help="fault draws per trace")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(run=_evaluate)

    p = commands.add_parser(
        "convert", help="convert OTLP exports or chat logs to the native format"
    )
    p.add_argument("traces", type=Path)
    p.add_argument("-o", "--output", type=Path, required=True)
    p.set_defaults(run=_convert)

    p = commands.add_parser("methods", help="list the available localization methods")
    p.set_defaults(run=_methods)
    return parser


def _load_model(path: Path | None):
    from .localizer import Localizer

    return Localizer.pretrained() if path is None else Localizer.load(path)


def _read(paths: Sequence[Path]) -> list[Trace]:
    return [trace for path in paths for trace in load_traces(path)]


def _localize(args) -> int:
    diagnoses = _load_model(args.model).localize_all(load_traces(args.traces))
    if args.json:
        for d in diagnoses:
            print(json.dumps(d.to_dict(), ensure_ascii=False))
    else:
        print("\n\n".join(d.render(args.top) for d in diagnoses))
    return 0


def _inspect(args) -> int:
    for trace in load_traces(args.traces):
        nodes = reconstruct(trace)
        ghosts = [n for n in nodes if n.ghost]
        print(f"trace {trace.id}: {len(trace)} records, {len(ghosts)} missing spans recovered")
        for node in nodes:
            place = "-" if node.stamp is None else f"{node.stamp.lane}:{node.stamp.hop}"
            label = "? missing" if node.ghost else node.span.agent
            parents = ", ".join(p.id for p in node.parents) or "-"
            print(f"  {place:>6}  {node.id:<20} {label:<20} <- {parents}")
        if not trace.stamped:
            print(
                "  note: records carry no hop count, only directly referenced spans are recovered"
            )
    return 0


def _train(args) -> int:
    from .localizer import Localizer

    traces = _read(args.traces)
    localizer = Localizer(args.method).fit(traces, variants=args.variants, seed=args.seed)
    localizer.save(args.output)
    print(f"trained {args.method} on {len(traces)} traces, saved to {args.output}")
    return 0


def _evaluate(args) -> int:
    traces = [t for t in _read(args.traces) if t.failure is not None]
    if not traces:
        raise TraceError("no trace carries a 'failure' annotation")
    faults = FaultConfig(args.loss, args.mode, args.retry, args.fan_out, args.fan_out > 0)
    result = _load_model(args.model).evaluate(traces, faults, draws=args.draws, seed=args.seed)
    print(f"{len(traces)} traces, {args.draws} draw(s)")
    for name, value in result.items():
        print(f"  {name:<16} {value:6.1%}")
    return 0


def _convert(args) -> int:
    traces = load_traces(args.traces)
    save_traces(traces, args.output)
    print(f"wrote {len(traces)} trace(s) to {args.output}")
    return 0


def _methods(args) -> int:
    from .models import available

    print("\n".join(available()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
