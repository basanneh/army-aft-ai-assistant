"""Deterministic, budget-controlled context assembly (AFT-021).

Turns a semantic (production default) or hybrid retrieval response into
formatted evidence plus an authoritative source mapping. Pure and offline: no
database access, retrieval, embedding, scoring or LLM calls.
"""

from __future__ import annotations

import logging
import re

from backend.context.models import (
    AssembledContext,
    ConflictingDuplicateError,
    ContextSource,
    InvalidContextBudgetError,
    InvalidRetrievalInputError,
    SourceMetadataMismatchError,
)
from backend.ingestion.chunking import ChunkSpan
from backend.ingestion.contextual import ChapterRef, PageLabel
from backend.retrieval.models import (
    ChunkSource,
    HybridChunk,
    HybridResponse,
    RetrievalCollection,
    RetrievalResponse,
    RetrievedChunk,
)

logger = logging.getLogger(__name__)

SEPARATOR = "\n\n"
"""Between source blocks; counted against the budget."""
NOT_RECORDED = "not recorded"

_LINE_BREAKS = re.compile(r"[\r\n\v\f\x1c-\x1e\x85\u2028\u2029]+")


def assemble_context(
    response: RetrievalResponse | HybridResponse, *, max_chars: int
) -> AssembledContext:
    """Deduplicate, format and budget ``response.results`` in retrieval order.

    ``max_chars`` (required, no default) caps ``len(context)`` of the complete
    formatted string, labels, metadata and separators included. Whole chunks
    are added in order until the next one would exceed it; nothing is
    truncated or skipped ahead.
    """
    if type(max_chars) is not int or max_chars <= 0:
        raise InvalidContextBudgetError("max_chars must be a positive integer")
    if not isinstance(response, (RetrievalResponse, HybridResponse)):
        raise InvalidRetrievalInputError(
            "response must be a RetrievalResponse or HybridResponse"
        )
    collection = response.collection
    if not isinstance(collection, RetrievalCollection):
        raise InvalidRetrievalInputError("response collection is malformed")
    _check_collection(collection)
    if not isinstance(response.results, tuple):
        raise InvalidRetrievalInputError("response results must be a tuple")

    unique: list[tuple[int, ChunkSource, RetrievedChunk | HybridChunk]] = []
    seen: dict[tuple[int, str], ChunkSource] = {}
    for position, result in enumerate(response.results, start=1):
        chunk = _chunk_of(response, result, position)
        _check_citation_metadata(chunk, position)
        _check_provenance(chunk, collection, position)
        _check_embedding_space(result, collection, position)
        key = (chunk.chunk_set_id, chunk.chunk_id)
        first = seen.get(key)
        if first is None:
            seen[key] = chunk
            unique.append((result.rank, chunk, result))
        elif first != chunk:
            raise ConflictingDuplicateError(
                f"result {position} repeats an earlier chunk identity with "
                "different text or provenance"
            )

    blocks: list[str] = []
    sources: list[ContextSource] = []
    size = 0
    for rank, chunk, result in unique:
        source_id = len(sources) + 1
        block = format_source(source_id, chunk, collection)
        added = len(block) + (len(SEPARATOR) if blocks else 0)
        if size + added > max_chars:
            break
        blocks.append(block)
        size += added
        sources.append(ContextSource(source_id, rank, chunk, collection, result))

    context = SEPARATOR.join(blocks)
    assembled = AssembledContext(
        context=context,
        sources=tuple(sources),
        collection=collection,
        input_chunks=len(response.results),
        unique_chunks=len(unique),
        duplicates_removed=len(response.results) - len(unique),
        included_chunks=len(sources),
        excluded_chunks=len(unique) - len(sources),
        context_chars=len(context),
        max_chars=max_chars,
    )
    logger.info(
        "context assembled: chunk_set_id=%d input=%d unique=%d duplicates=%d "
        "included=%d excluded=%d chars=%d max_chars=%d",
        collection.chunk_set_id,
        assembled.input_chunks,
        assembled.unique_chunks,
        assembled.duplicates_removed,
        assembled.included_chunks,
        assembled.excluded_chunks,
        assembled.context_chars,
        max_chars,
    )
    return assembled


def format_source(
    source_id: int, chunk: ChunkSource, collection: RetrievalCollection
) -> str:
    """One evidence block. Metadata is shown on single lines; ``chunk.text``
    is included exactly as stored."""
    return (
        f"[Source {source_id}]\n"
        f"Publication: {_publication(collection)}\n"
        f"Chapter: {_chapter(chunk)}\n"
        f"{_pages(chunk)}\n"
        f"Content:\n"
        f"{chunk.text}"
    )


def _chunk_of(
    response: RetrievalResponse | HybridResponse, result: object, position: int
) -> ChunkSource:
    if isinstance(response, RetrievalResponse):
        if not isinstance(result, RetrievedChunk):
            raise InvalidRetrievalInputError(
                f"result {position} is not a RetrievedChunk"
            )
        chunk = _from_retrieved(result)
    else:
        if not isinstance(result, HybridChunk) or not isinstance(
            result.source, ChunkSource
        ):
            raise InvalidRetrievalInputError(f"result {position} is not a HybridChunk")
        chunk = result.source
    if type(result.rank) is not int or result.rank < 1:
        raise InvalidRetrievalInputError(
            f"result {position} rank must be a positive integer"
        )
    if not isinstance(chunk.text, str) or not isinstance(chunk.chunk_id, str):
        raise InvalidRetrievalInputError(f"result {position} is malformed")
    return chunk


def _from_retrieved(result: RetrievedChunk) -> ChunkSource:
    return ChunkSource(
        chunk_id=result.chunk_id,
        chunk_set_id=result.chunk_set_id,
        ordinal=result.ordinal,
        document_id=result.document_id,
        edition_id=result.edition_id,
        section_id=result.section_id,
        text=result.text,
        text_sha256=result.text_sha256,
        chapter=result.chapter,
        heading_path=result.heading_path,
        contextual_heading_path=result.contextual_heading_path,
        pages=result.pages,
        page_labels=result.page_labels,
        source_spans=result.source_spans,
        content_class=result.content_class,
        region=result.region,
        drill_group_id=result.drill_group_id,
        heading_only=result.heading_only,
        damaged=result.damaged,
    )


def _positive(value: object) -> bool:
    return type(value) is int and value >= 1


def _non_negative(value: object) -> bool:
    return type(value) is int and value >= 0


def _optional_str(value: object) -> bool:
    return value is None or isinstance(value, str)


def _check_collection(collection: RetrievalCollection) -> None:
    # Checked before the results, so an empty response is validated too.
    if not (
        _positive(collection.chunk_set_id)
        and isinstance(collection.document_id, str)
        and isinstance(collection.edition_id, str)
        and _optional_str(collection.publication_number)
        and _optional_str(collection.title)
        and _optional_str(collection.publication_date)
        and isinstance(collection.space_fingerprint, str)
    ):
        raise InvalidRetrievalInputError("response collection metadata is malformed")


def _check_citation_metadata(chunk: ChunkSource, position: int) -> None:
    """Type checks following the ingestion contracts (``ChapterRefModel``,
    ``PageLabelModel``, ``ChunkSpanModel``). Optional values stay optional: no
    chapter (front matter), no printed label and empty tuples are valid."""
    chapter = chunk.chapter
    if not (
        (
            chapter is None
            or (
                isinstance(chapter, ChapterRef)
                and _positive(chapter.number)
                and _optional_str(chapter.title)
            )
        )
        and isinstance(chunk.pages, tuple)
        and all(_positive(page) for page in chunk.pages)
        and isinstance(chunk.page_labels, tuple)
        and all(
            isinstance(label, PageLabel)
            and _positive(label.page_number)
            and _optional_str(label.label)
            for label in chunk.page_labels
        )
        and isinstance(chunk.source_spans, tuple)
        and all(
            isinstance(span, ChunkSpan)
            and _positive(span.page_number)
            and _non_negative(span.start)
            and _non_negative(span.end)
            for span in chunk.source_spans
        )
    ):
        raise InvalidRetrievalInputError(
            f"result {position} has malformed citation metadata"
        )


def _check_embedding_space(
    result: RetrievedChunk | HybridChunk,
    collection: RetrievalCollection,
    position: int,
) -> None:
    # Semantic results carry the embedding space their score was computed in;
    # a result from another space has an incomparable similarity. Compared as
    # stored, never recomputed. Hybrid results carry no per-result space (the
    # HybridRetriever checks the requested space against the collection).
    if (
        isinstance(result, RetrievedChunk)
        and result.space_fingerprint != collection.space_fingerprint
    ):
        raise SourceMetadataMismatchError(
            f"result {position} does not belong to the response's embedding space"
        )


def _check_provenance(
    chunk: ChunkSource, collection: RetrievalCollection, position: int
) -> None:
    if (
        chunk.chunk_set_id != collection.chunk_set_id
        or chunk.document_id != collection.document_id
        or chunk.edition_id != collection.edition_id
    ):
        raise SourceMetadataMismatchError(
            f"result {position} does not belong to the response's chunk set, "
            "document and edition"
        )


def _line(value: str) -> str:
    # Display only: a metadata value cannot start a new line (such as a forged
    # "[Source 2]"). The structured records keep the original value.
    return _LINE_BREAKS.sub(" ", value).strip()


def _publication(collection: RetrievalCollection) -> str:
    number = collection.publication_number
    if number is None or not _line(number):
        return NOT_RECORDED
    return _line(number)


def _chapter(chunk: ChunkSource) -> str:
    chapter = chunk.chapter
    if chapter is None:
        return NOT_RECORDED
    title = _line(chapter.title) if chapter.title is not None else ""
    return f"{chapter.number}, {title}" if title else str(chapter.number)


def _pages(chunk: ChunkSource) -> str:
    if chunk.page_labels:
        shown = [
            _line(p.label)
            if p.label is not None and _line(p.label)
            else f"PDF page {p.page_number} (no printed label)"
            for p in chunk.page_labels
        ]
    elif chunk.pages:
        shown = [f"PDF page {n} (no printed label)" for n in chunk.pages]
    else:
        return f"Page: {NOT_RECORDED}"
    return f"{'Page' if len(shown) == 1 else 'Pages'}: {', '.join(shown)}"
