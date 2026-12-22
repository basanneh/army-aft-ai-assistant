"""Experimental semantic chunking (AFT-015 step 5 pilot; not production).

Chunks stay inside AFT-007 sections and tile them exactly (no text omitted,
nothing truncated, sections never merged). Within a section:

1. **Units.** The section is cut into paragraph units at ``"\\n\\n"`` (each
   unit keeps its trailing separator, so units tile the section). A unit
   longer than ``max_chars``, or whose contextual embedding input would exceed
   the token budget, is split with the existing ``recursive_ranges`` (halving
   the size until it fits).
2. **Boundary signal.** Each unit's bare text is embedded with the pinned
   model (boundary embeddings only: never stored, never used for retrieval).
   The cosine distance between consecutive units of a section is a candidate
   boundary score.
3. **Threshold.** One threshold per document: the ``boundary_percentile`` of
   all consecutive-unit distances (deterministic for a given model and text).
4. **Merge.** Units are merged greedily in order. A new chunk starts before a
   unit when (a) the distance to it is at least the threshold and the current
   chunk has ``min_chars``, or (b) adding it would exceed ``max_chars`` or the
   token budget.

**Token budget.** The real embedding input is the contextual text (document,
chapter and heading lines) plus the chunk, normalized (version 1), with special
tokens; the model limit is 512. During merging the budget is checked against
the section's own heading path with a safety margin (the contextual path may
add a drill-group line); after contextual enrichment every chunk's exact input
is counted and any excess raises (``SemanticChunkingError``), never truncates.

The resulting ``ChunkedDocument`` goes through the existing chunking (spans,
ids) and contextual enrichment code via ``chunk_document``'s experiment hook.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field

import numpy as np

from backend.embeddings import EmbeddingService
from backend.embeddings.inputs import document_input
from backend.ingestion.chunking import ChunkedSection, ChunkingSource, chunk_document
from backend.ingestion.chunking_strategies import (
    DEFAULT_SEPARATORS,
    ChunkingConfig,
    _pieces,
    recursive_ranges,
)
from backend.ingestion.contextual import (
    ChapterRef,
    ContextualDocument,
    ContextualSource,
    build_embedding_text,
    contextualize_document,
)
from backend.ingestion.segmentation import SegmentedDocument

UNIT_SEPARATOR = "\n\n"


class SemanticChunkingError(RuntimeError):
    """A semantic chunk would exceed the model's input limit, or ranges do
    not tile a section (a bug): nothing is truncated or dropped."""


@dataclass(frozen=True, slots=True)
class SemanticChunkingConfig:
    max_chars: int = 1000
    min_chars: int = 200
    boundary_percentile: float = 80.0
    token_margin: int = 24
    """Tokens kept free for contextual lines not known at merge time."""
    version: str = "aft-015-semantic-pilot/1"

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def config_id(self) -> str:
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()[:32]

    @property
    def name(self) -> str:
        return f"semantic-{self.max_chars}-p{self.boundary_percentile:g}"


@dataclass(frozen=True, slots=True)
class _Section:
    units: tuple[tuple[int, int], ...]
    distances: tuple[float, ...]
    """distances[i] = cosine distance between unit i and unit i + 1."""
    prefix: str


@dataclass(slots=True)
class SemanticPlan:
    config: SemanticChunkingConfig
    sections: dict[str, _Section] = field(default_factory=dict)
    threshold: float = 0.0
    units: int = 0
    boundary_seconds: float = 0.0


def _prefix(document, section: ChunkedSection) -> str:
    chapter = (
        None
        if section.chapter is None
        else ChapterRef(section.chapter.number, section.chapter.title)
    )
    full = build_embedding_text(
        publication_number=document.publication_number,
        title=document.title,
        chapter=chapter,
        heading_path=section.heading_path,
        text="\x00",
    )
    return full[: full.index("\x00")]


class SemanticChunker:
    def __init__(self, service: EmbeddingService, config: SemanticChunkingConfig):
        self.service = service
        self.config = config
        self._budget = service.seq_len - config.token_margin

    def _fits(self, prefix: str, text: str) -> bool:
        return self.service.count_tokens(prefix + text) <= self._budget

    def unit_ranges(self, text: str, prefix: str) -> list[tuple[int, int]]:
        """Paragraph units tiling ``text``; long units split by ``recursive_ranges``."""
        units: list[tuple[int, int]] = []
        for start, end in _pieces(text, 0, len(text), UNIT_SEPARATOR):
            units.extend(self._split(text, start, end, prefix, self.config.max_chars))
        return units

    def _split(
        self, text: str, start: int, end: int, prefix: str, size: int
    ) -> list[tuple[int, int]]:
        if end - start <= size and self._fits(prefix, text[start:end]):
            return [(start, end)]
        if size < 50:
            raise SemanticChunkingError(
                f"cannot split [{start}:{end}) under the token budget"
            )
        size = min(size, max(50, (end - start) // 2))
        out: list[tuple[int, int]] = []
        piece = text[start:end]
        for s, e in recursive_ranges(piece, size, DEFAULT_SEPARATORS):
            out.extend(self._split(text, start + s, start + e, prefix, size))
        return out

    def plan(
        self, segmented: SegmentedDocument, sections: Sequence[ChunkedSection]
    ) -> SemanticPlan:
        """Units, boundary distances and the document threshold."""
        plan = SemanticPlan(self.config)
        texts = {s.section_id: s.markdown for s in segmented.sections}
        unit_texts: list[str] = []
        owners: list[tuple[str, int]] = []
        staged: dict[str, tuple[list[tuple[int, int]], str]] = {}
        for section in sections:
            text = texts[section.section_id]
            if not text.strip():
                continue
            prefix = _prefix(segmented.document, section)
            units = self.unit_ranges(text, prefix)
            staged[section.section_id] = (units, prefix)
            for i, (s, e) in enumerate(units):
                if text[s:e].strip():
                    unit_texts.append(text[s:e])
                    owners.append((section.section_id, i))
        started = time.perf_counter()
        vectors = (
            self.service.embed_documents(unit_texts) if unit_texts else np.zeros((0, 0))
        )
        plan.boundary_seconds = time.perf_counter() - started
        by_unit = {owner: vectors[n] for n, owner in enumerate(owners)}
        all_distances: list[float] = []
        for section_id, (units, prefix) in staged.items():
            distances = []
            for i in range(len(units) - 1):
                a, b = by_unit.get((section_id, i)), by_unit.get((section_id, i + 1))
                # A blank unit never forces a boundary: it joins its neighbour.
                d = 0.0 if a is None or b is None else float(1.0 - np.dot(a, b))
                distances.append(d)
                if a is not None and b is not None:
                    all_distances.append(d)
            plan.sections[section_id] = _Section(tuple(units), tuple(distances), prefix)
            plan.units += len(units)
        plan.threshold = (
            float(np.percentile(all_distances, self.config.boundary_percentile))
            if all_distances
            else 1.0
        )
        return plan

    def ranges(self, plan: SemanticPlan):
        """The ``ranges(section, text)`` hook for ``chunk_document``."""

        def ranges(section: ChunkedSection, text: str) -> list[tuple[int, int]]:
            info = plan.sections[section.section_id]
            units, out = info.units, []
            start, end = units[0]
            for i in range(1, len(units)):
                u_start, u_end = units[i]
                boundary = (
                    info.distances[i - 1] >= plan.threshold
                    and end - start >= self.config.min_chars
                )
                over = u_end - start > self.config.max_chars or not self._fits(
                    info.prefix, text[start:u_end]
                )
                if boundary or over:
                    out.append((start, end))
                    start = u_start
                end = u_end
            out.append((start, end))
            if (
                out[0][0] != 0
                or out[-1][1] != len(text)
                or any(a[1] != b[0] for a, b in zip(out, out[1:], strict=False))
            ):
                raise SemanticChunkingError(f"{section.section_id}: ranges do not tile")
            return out

        return ranges


def semantic_document(
    segmented: SegmentedDocument,
    segmented_sha256: str,
    service: EmbeddingService,
    config: SemanticChunkingConfig,
) -> tuple[ContextualDocument, SemanticPlan]:
    """Chunk, contextualize and budget-check a document (in memory only)."""
    chunker = SemanticChunker(service, config)
    # A neutral base configuration: only its id would be used, and it is
    # replaced by the semantic config id, so chunk ids never collide with
    # production chunk ids.
    base = ChunkingConfig(strategy="recursive", chunk_size=config.max_chars, overlap=0)
    probe = chunk_document(
        segmented,
        ChunkingSource("segmented", segmented_sha256),
        base,
        ranges=lambda section, text: [(0, len(text))],
        identifier=config.config_id,
    )
    plan = chunker.plan(segmented, probe.sections)
    chunked = chunk_document(
        segmented,
        ChunkingSource("segmented", segmented_sha256),
        base,
        ranges=chunker.ranges(plan),
        identifier=config.config_id,
    )
    contextual = contextualize_document(
        chunked, ContextualSource("semantic-pilot", "0" * 64)
    )
    for chunk in contextual.chunks:
        prepared = document_input(chunk)
        if prepared.strip() and service.count_tokens(prepared) > service.seq_len:
            raise SemanticChunkingError(
                f"chunk {chunk.chunk_id} exceeds the {service.seq_len}-token input limit"
            )
    return contextual, plan
