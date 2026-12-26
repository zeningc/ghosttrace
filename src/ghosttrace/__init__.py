"""Failure localization for multi-agent systems from incomplete execution traces."""

from .faults import FaultConfig, Telemetry, inject
from .io import from_messages, from_otlp, load_traces, save_traces
from .localizer import Diagnosis, Localizer, Suspect
from .recovery import reconstruct, recover
from .schema import Failure, ParentRef, Span, Stamp, Trace, TraceError
from .tracing import Branch, Tracer

__version__ = "0.1.0"

__all__ = [
    "Branch",
    "Diagnosis",
    "Failure",
    "FaultConfig",
    "Localizer",
    "ParentRef",
    "Span",
    "Stamp",
    "Suspect",
    "Telemetry",
    "Trace",
    "TraceError",
    "Tracer",
    "from_messages",
    "from_otlp",
    "inject",
    "load_traces",
    "reconstruct",
    "recover",
    "save_traces",
]
