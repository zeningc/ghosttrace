"""Payload representation: lexical cues, evidence tokens and sentence embeddings."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import NamedTuple, Protocol, runtime_checkable

import numpy as np

from .schema import Span, Trace

CUES: dict[str, re.Pattern[str]] = {
    "error": re.compile(
        r"error|exception|traceback|failed|failure|timed? ?out|exitcode: 1|captcha|not found|denied"
        r"|refused|unavailable|invalid|\b40[0-9]\b|\b50[0-9]\b|\b429\b",
        re.I,
    ),
    "transient": re.compile(
        r"timed? ?out|connection (reset|error)|\b429\b|\b503\b|memoryerror|jsondecodeerror"
        r"|too many requests|service unavailable",
        re.I,
    ),
    "hedge": re.compile(
        r"\b(assum\w*|likely|probably|perhaps|maybe|approximate\w*|estimate\w*|hypothetical\w*"
        r"|appears?|seems?|might|suppose|typical\w*|simulat\w*|placeholder|example data)\b",
        re.I,
    ),
    "unable": re.compile(
        r"unable|cannot|can't|could not|couldn't|sorry|did not find"
        r"|no (relevant |direct )?(results|information)|not (available|provided|contain|visible)"
        r"|however|unfortunately",
        re.I,
    ),
    "verify": re.compile(r"verif\w*|check\w*|confirm\w*|validat\w*|double-check|correct", re.I),
    "final": re.compile(
        r"final answer|terminate|\\boxed|## answer|answer is|in conclusion|therefore", re.I
    ),
    "plan": re.compile(r"\bplan\b|step 1|first,|let's|next step|we need to", re.I),
    "loop": re.compile(r"progress|loop|repeat|again|stuck|continue|scroll", re.I),
}

LEXICAL_FEATURES: tuple[str, ...] = (
    "log_chars",
    "log_words",
    *(f"{kind}_{cue}" for cue in CUES for kind in ("has", "rate")),
    "has_code_block",
    "has_tool_call",
    "digit_density",
    "url_density",
    "has_question",
    "is_short",
    "is_json",
    "observation_error",
    "observation_unable",
    "observation_length",
)

_EVIDENCE = re.compile(
    r"https?://[^\s\)\]\"']+"  # links
    r"|\d[\d,\.]*\d|\d"  # numbers
    r"|[A-Z][A-Za-z\-']{2,}"  # names
    r"|[a-z_]+_[a-z_]+"  # identifiers
    r"|[a-z]{7,}"  # long words
)
_MAX_TOKENS = 400


def lexical_cues(content: str, observation: str = "") -> np.ndarray:
    """Content statistics and cue indicators, aligned with ``LEXICAL_FEATURES``."""
    chars, words = len(content), max(1, len(content.split()))
    values = [np.log1p(chars) / 10, np.log1p(words) / 8]
    for pattern in CUES.values():
        hits = len(pattern.findall(content))
        values += [float(hits > 0), min(3.0, 100.0 * hits / words) / 3]
    values += [
        float("```" in content),
        float("tool_call" in content),
        min(1.0, sum(c.isdigit() for c in content) / max(1, chars) * 5),
        min(1.0, content.count("http") / 5),
        float("?" in content),
        float(chars < 40),
        float(content.strip().startswith("{")),
        float(bool(CUES["error"].search(observation))),
        float(bool(CUES["unable"].search(observation))),
        np.log1p(len(observation)) / 10,
    ]
    return np.array(values, dtype=np.float32)


def evidence_tokens(text: str) -> tuple[str, ...]:
    """Distinct tokens that can carry evidence: links, numbers, names, identifiers, long words."""
    return tuple(dict.fromkeys(_EVIDENCE.findall(text)))[:_MAX_TOKENS]


@runtime_checkable
class Encoder(Protocol):
    """Maps texts to L2-normalized vectors."""

    name: str
    dim: int

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


class SentenceEncoder:
    """Sentence-transformers model, loaded on first use."""

    def __init__(
        self,
        name: str = "sentence-transformers/all-MiniLM-L6-v2",
        dim: int = 384,
        max_length: int = 192,
        batch_size: int = 32,
        device: str | None = None,
    ) -> None:
        self.name, self.dim = name, dim
        self.max_length, self.batch_size, self.device = max_length, batch_size, device
        self._model = None

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as error:
                raise ImportError(
                    "SentenceEncoder needs sentence-transformers: pip install 'ghosttrace[text]'"
                ) from error
            self._model = SentenceTransformer(self.name, device=self.device)
            self._model.max_seq_length = self.max_length
        return self._model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)


class HashingEncoder:
    """Signed feature hashing of words and character trigrams.

    It needs no model download and is deterministic, which suits tests and air-gapped machines.
    It captures lexical overlap only.
    """

    def __init__(self, dim: int = 384) -> None:
        self.name, self.dim = f"hashing-{dim}", dim

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in zip(out, texts, strict=True):
            for word in re.findall(r"\w+", text.lower()):
                pieces = [word, *(word[i : i + 3] for i in range(len(word) - 2))]
                for piece in pieces:
                    digest = hashlib.blake2b(piece.encode(), digest_size=8).digest()
                    value = int.from_bytes(digest, "little")
                    row[value % self.dim] += 1.0 if value >> 63 else -1.0
        norm = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norm, 1e-12)


def make_encoder(name: str) -> Encoder:
    if name.startswith("hashing"):
        return HashingEncoder(int(name.partition("-")[2] or 384))
    return SentenceEncoder(name)


class SpanContent(NamedTuple):
    cues: np.ndarray
    tokens: tuple[str, ...]
    row: int


@dataclass(slots=True, eq=False)
class EmbeddingTable:
    """Embeddings shared by all graphs of a content store. Row -1 is the zero vector."""

    array: np.ndarray


class ContentStore:
    """Caches the representation of every distinct payload.

    Fault variants of a trace repeat the same payloads many times. The store encodes each of them
    once and hands out row numbers of a shared embedding table.
    """

    def __init__(self, encoder: Encoder) -> None:
        self.encoder = encoder
        self.table = EmbeddingTable(np.zeros((1, encoder.dim), dtype=np.float32))
        self._rows: dict[str, int] = {}
        self._cache: dict[tuple[str, str], SpanContent] = {}

    def add(self, traces: Iterable[Trace], texts: Iterable[str] = ()) -> None:
        wanted = [clip(t) for t in texts]
        for trace in traces:
            wanted.append(clip(trace.task))
            wanted.extend(clip(s.content) for s in trace.spans if not s.payload_missing)
        new = [t for t in dict.fromkeys(wanted) if t not in self._rows]
        if not new:
            return
        order = sorted(range(len(new)), key=lambda i: -len(new[i]))
        vectors = np.empty((len(new), self.encoder.dim), dtype=np.float32)
        vectors[order] = self.encoder.encode([new[i] for i in order])
        self.insert(new, vectors)

    def insert(self, texts: Sequence[str], vectors: np.ndarray) -> None:
        """Register precomputed embeddings of clipped texts."""
        start = len(self.table.array) - 1
        self._rows.update((text, start + i) for i, text in enumerate(texts))
        self.table.array = np.vstack([self.table.array[:-1], vectors, self.table.array[-1:]])

    def span(self, span: Span) -> SpanContent:
        key = (span.content, span.observation)
        entry = self._cache.get(key)
        if entry is None:
            entry = SpanContent(
                lexical_cues(span.content, span.observation),
                evidence_tokens(span.content),
                self._row(span.content),
            )
            self._cache[key] = entry
        return entry

    def vector(self, text: str) -> np.ndarray:
        row = self._row(text)  # may replace the table
        return self.table.array[row]

    def _row(self, text: str) -> int:
        text = clip(text)
        if text not in self._rows:
            self.insert([text], self.encoder.encode([text]))
        return self._rows[text]


def clip(text: str, head: int = 520, tail: int = 260) -> str:
    """Keep the beginning and the end of long payloads."""
    text = text or " "
    return text if len(text) <= head + tail else text[:head] + " ... " + text[-tail:]
