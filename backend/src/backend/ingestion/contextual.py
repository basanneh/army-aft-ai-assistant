"""Chunk metadata enrichment and contextual embedding text (AFT-009).

Input: a chunked checkpoint (schema 2.4, AFT-008). Output: a separate
contextual checkpoint (schema 2.5). Nothing upstream is modified.

For every chunk, unchanged (identifier, offsets, text, hash, page spans):

1. **Metadata** already present in 2.4 is attached to the chunk: document
   identity, printed page labels of the chunk's own pages (``null`` when a page
   has none), heading path, chapter, region and quality flags.
2. **Contextual heading path.** The syntactic ``heading_path`` is kept as-is.
   For ATP 7-22.02 only, drill groups that the font-size heading levels put in
   the wrong place (AFT-007's known limitation) get a corrected *contextual*
   path, where the evidence supports it (see ``_drill_groups``).
3. **Retrieval metadata.** ``content_class`` labels the chunk (contents,
   exercise, glossary, ...). It is a label for later filtering: no chunk is
   removed or excluded here.
4. **Embedding text** (template ``v1``, deterministic): publication, chapter
   and contextual heading lines, a blank line, then the original text exactly.
   No LLM, no tokenizer and no embeddings: token limits belong to AFT-010.

All document content, including the headings used as context, is untrusted
data: it is copied, never executed or interpreted. Adding context is **not** a
prompt-injection defense. Logs contain statistics only.
"""

import hashlib
import json
import logging
import re
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from backend.ingestion.chunking import (
    ChunkedDocument,
    ChunkedSection,
    ChunkingLimitError,
    ChunkSpan,
)
from backend.ingestion.chunking_strategies import (
    CHUNKING_RULES_VERSION,
    ChunkingConfig,
    config_id,
)
from backend.ingestion.cleaning import check_output_path, read_bounded_bytes
from backend.ingestion.markdown_headings import parse_atx_heading
from backend.ingestion.metadata import (
    DocumentMetadata,
    SourceMismatchError,
    document_from_model,
    document_to_dict,
)
from backend.ingestion.pdf_extractor import parse_checkpoint_json, write_json_atomic
from backend.ingestion.schema import (
    CHUNKED_SCHEMA_VERSION,
    CHUNKER_NAME,
    CONTENT_CLASSES,
    CONTEXTUAL_RULES_VERSION,
    CONTEXTUAL_SCHEMA_VERSION,
    CONTEXTUALIZER_NAME,
    EMBEDDING_TEXT_TEMPLATE,
    MAX_CONTEXTUAL_OUTPUT_BYTES,
    InvalidExtractionFileError,
    RegionKind,
    SchemaValidationError,
    SectionKind,
    bounded_text,
    text_sha256,
    validate_contextual_checkpoint,
)
from backend.ingestion.segmentation import _first_difference, _freeze, _thaw

logger = logging.getLogger(__name__)

SUPPORTED_DRILL_GROUP_DOCUMENTS = frozenset({"atp-7-22-02"})
"""Documents whose drill-group rules were checked against the publication.
Any other document keeps its syntactic heading paths."""

_REPLACEMENT = "�"
_DRILL = re.compile(r"\bDRILL\b")
_NUMBERED = re.compile(r"^(\d+)\.")
_CODE = re.compile(r"\(([A-Z]{2,4}[0-9]*(?: MOD)?)\)\s*$")  # (CD2), (PD MOD)
_CONTENTS_HEADINGS = frozenset({"contents", "figures", "tables"})
_BACK_MATTER_CLASSES = frozenset({"glossary", "references", "index"})


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ContextualSource:
    """The chunked checkpoint that was contextualized."""

    filename: str
    sha256: str
    """SHA-256 of the exact bytes that were parsed."""
    schema_version: str = CHUNKED_SCHEMA_VERSION


@dataclass(frozen=True, slots=True)
class PageLabel:
    page_number: int
    label: str | None
    """As printed (``5-18``), or ``None`` when the page has no label."""


@dataclass(frozen=True, slots=True)
class ChapterRef:
    number: int
    title: str | None


@dataclass(frozen=True, slots=True)
class DrillGroup:
    """A drill group found from heading evidence (contextual only)."""

    section_id: str
    title: str
    code: str | None
    region: str
    syntactic_parent_section_id: str | None
    contextual_parent_section_id: str | None
    first_exercise_section_id: str
    member_section_ids: tuple[str, ...]
    unassigned_section_ids: tuple[str, ...]
    ambiguous_section_ids: tuple[str, ...]
    evidence: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ContextualChunk:
    chunk_id: str
    ordinal: int
    section_id: str
    index: int
    start: int
    end: int
    text: str
    text_sha256: str
    pages: tuple[int, ...]
    source_spans: tuple[ChunkSpan, ...]
    document_id: str
    edition_id: str
    page_labels: tuple[PageLabel, ...]
    heading_path: tuple[str, ...]
    contextual_heading_path: tuple[str, ...]
    parent_section_id: str | None
    depth: int
    kind: SectionKind
    drill_group_id: str | None
    chapter: ChapterRef | None
    region: str
    region_kind: RegionKind
    chars: int
    content_class: str
    heading_only: bool
    whitespace_only: bool
    damaged: bool
    embedding_text: str
    embedding_text_sha256: str
    context_chars: int


@dataclass(frozen=True, slots=True)
class ContextualDocument:
    source: ContextualSource
    config: ChunkingConfig
    """The chunking configuration (chunk identifiers depend on it)."""
    document: DocumentMetadata
    """Document identity and provenance, copied unchanged from the source."""
    drill_groups: tuple[DrillGroup, ...]
    chunks: tuple[ContextualChunk, ...]
    stats: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Schema 2.5 wire form."""
        return {
            "schema_version": CONTEXTUAL_SCHEMA_VERSION,
            "source": {
                "filename": self.source.filename,
                "sha256": self.source.sha256,
                "schema_version": self.source.schema_version,
            },
            "contextualizer": {
                "name": CONTEXTUALIZER_NAME,
                "rules_version": CONTEXTUAL_RULES_VERSION,
                "embedding_text_template": EMBEDDING_TEXT_TEMPLATE,
            },
            "chunker": {
                "name": CHUNKER_NAME,
                "rules_version": CHUNKING_RULES_VERSION,
                "config_id": config_id(self.config.to_dict()),
                "config": self.config.to_dict(),
            },
            "document": document_to_dict(self.document),
            "drill_groups": [_group_to_dict(group) for group in self.drill_groups],
            "chunks": [_chunk_to_dict(chunk) for chunk in self.chunks],
            "stats": _thaw(self.stats),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ContextualDocument":
        """Rebuild a contextual document from its wire form (schema 2.5).

        Validates the structure (``schema.validate_contextual_checkpoint``),
        then rebuilds every embedding text, content class and statistic from
        the file's own fields; the result must equal the file exactly. Neither
        check proves the metadata matches the real source: see
        ``verify_contextual_against_source``.

        Raises:
            InvalidExtractionFileError: The data is not a valid 2.5 checkpoint.
        """
        return _checked(data, InvalidExtractionFileError)


def _group_to_dict(group: DrillGroup) -> dict[str, Any]:
    return {
        "section_id": group.section_id,
        "title": group.title,
        "code": group.code,
        "region": group.region,
        "syntactic_parent_section_id": group.syntactic_parent_section_id,
        "contextual_parent_section_id": group.contextual_parent_section_id,
        "first_exercise_section_id": group.first_exercise_section_id,
        "member_section_ids": list(group.member_section_ids),
        "unassigned_section_ids": list(group.unassigned_section_ids),
        "ambiguous_section_ids": list(group.ambiguous_section_ids),
        "evidence": list(group.evidence),
    }


def _chunk_to_dict(chunk: ContextualChunk) -> dict[str, Any]:
    chapter = chunk.chapter
    return {
        "chunk_id": chunk.chunk_id,
        "ordinal": chunk.ordinal,
        "section_id": chunk.section_id,
        "index": chunk.index,
        "start": chunk.start,
        "end": chunk.end,
        "text": chunk.text,
        "text_sha256": chunk.text_sha256,
        "pages": list(chunk.pages),
        "source_spans": [
            {"page_number": span.page_number, "start": span.start, "end": span.end}
            for span in chunk.source_spans
        ],
        "document_id": chunk.document_id,
        "edition_id": chunk.edition_id,
        "page_labels": [
            {"page_number": label.page_number, "label": label.label}
            for label in chunk.page_labels
        ],
        "heading_path": list(chunk.heading_path),
        "contextual_heading_path": list(chunk.contextual_heading_path),
        "parent_section_id": chunk.parent_section_id,
        "depth": chunk.depth,
        "kind": chunk.kind,
        "drill_group_id": chunk.drill_group_id,
        "chapter": None
        if chapter is None
        else {"number": chapter.number, "title": chapter.title},
        "region": chunk.region,
        "region_kind": chunk.region_kind,
        "chars": chunk.chars,
        "content_class": chunk.content_class,
        "heading_only": chunk.heading_only,
        "whitespace_only": chunk.whitespace_only,
        "damaged": chunk.damaged,
        "embedding_text": chunk.embedding_text,
        "embedding_text_sha256": chunk.embedding_text_sha256,
        "context_chars": chunk.context_chars,
    }


# ---------------------------------------------------------------------------
# Embedding text and content classes (pure functions)
# ---------------------------------------------------------------------------


def _normalized(text: str | None) -> str:
    """Comparison key: whitespace collapsed, case folded."""
    return " ".join((text or "").split()).casefold()


def _leading_heading_title(text: str) -> str | None:
    """Title of the ATX heading on the chunk's first non-blank line, if any."""
    stripped = text.lstrip("\n")
    heading = parse_atx_heading(stripped.split("\n", 1)[0])
    return heading.title if heading is not None else None


def chapter_line(chapter: ChapterRef) -> str:
    """The template-v1 chapter context line: ``Chapter N: title`` or ``Chapter N``."""
    if chapter.title:
        return f"Chapter {chapter.number}: {chapter.title}"
    return f"Chapter {chapter.number}"


def build_embedding_text(
    *,
    publication_number: str | None,
    title: str | None,
    chapter: ChapterRef | None,
    heading_path: Sequence[str],
    text: str,
) -> str:
    """Contextual text to embed: context lines, a blank line, the exact text.

    Template ``v1``::

        {publication_number} {title}
        Chapter {number}: {chapter title}
        {heading} > {heading} > ...

        {text}

    A line whose parts are all missing is omitted; with no context at all the
    result is ``text`` itself. Repetition is avoided in the heading line:

    - entries equal to the publication or chapter title are dropped (they are
      already on the lines above);
    - consecutive equal entries are collapsed (``Contents > Contents``);
    - the last entry is dropped only when the chunk's first non-blank line is
      an ATX heading whose title equals it, so the heading is in the text.

    Comparisons collapse whitespace and ignore case. ``text`` is never changed.
    """
    lines: list[str] = []
    document_line = " ".join(part for part in (publication_number, title) if part)
    if document_line:
        lines.append(document_line)
    if chapter is not None:
        lines.append(chapter_line(chapter))
    skip = {_normalized(title), _normalized(chapter.title if chapter else None)}
    headings: list[str] = []
    for heading in heading_path:
        key = _normalized(heading)
        if not key or key in skip:
            continue
        if headings and _normalized(headings[-1]) == key:
            continue
        headings.append(heading)
    if headings and _normalized(headings[-1]) == _normalized(
        _leading_heading_title(text)
    ):
        headings.pop()
    if headings:
        lines.append(" > ".join(headings))
    if not lines:
        return text
    return "\n".join(lines) + "\n\n" + text


def content_class(
    region_kind: str,
    region: str,
    heading_path: Sequence[str],
    drill_group_id: str | None,
) -> str:
    """Retrieval label from existing region data and headings (never excludes).

    - front matter: ``contents`` if a heading is Contents, Figures or Tables;
    - chapters: ``exercise`` for a drill-group member or any numbered heading
      (``5. RUN IN PLACE 2``); otherwise ``chapter``;
    - back matter: ``glossary``, ``references`` or ``index`` by region,
      otherwise ``back-matter``; anything else ``unassigned``.
    """
    if region_kind == "front-matter":
        if any(_normalized(h) in _CONTENTS_HEADINGS for h in heading_path):
            return "contents"
        return "front-matter"
    if region_kind == "chapter":
        numbered = any(_NUMBERED.match(h) for h in heading_path)
        return "exercise" if drill_group_id is not None or numbered else "chapter"
    if region_kind == "back-matter":
        return region if region in _BACK_MATTER_CLASSES else "back-matter"
    return "unassigned"


# ---------------------------------------------------------------------------
# Drill groups (ATP 7-22.02 only; contextual, never rewriting the hierarchy)
# ---------------------------------------------------------------------------


def _title(section: ChunkedSection) -> str | None:
    if section.kind != "heading" or not section.heading_path:
        return None
    return section.heading_path[-1]


def _number(title: str | None) -> int | None:
    match = _NUMBERED.match(title or "")
    return int(match.group(1)) if match else None


def _first_exercise(sections: Sequence[ChunkedSection], index: int) -> int | None:
    """Index of the drill group's first exercise if ``sections[index]`` opens one.

    Evidence: a heading containing the word ``DRILL`` (below a root heading)
    whose next numbered heading in the same region, before any other ``DRILL``
    heading, is numbered ``1.`` (the exercise numbering restarts).
    """
    opener = sections[index]
    title = _title(opener)
    if title is None or not _DRILL.search(title) or len(opener.heading_path) < 2:
        return None
    for position in range(index + 1, len(sections)):
        section = sections[position]
        if section.region != opener.region:
            return None
        other = _title(section)
        if other is None:
            continue
        if _DRILL.search(other):
            return None
        number = _number(other)
        if number is not None:
            return position if number == 1 else None
    return None


def _with_group(path: Sequence[str], title: str) -> tuple[str, ...]:
    """``path`` with the group title after its root, unless already present."""
    if any(_normalized(heading) == _normalized(title) for heading in path):
        return tuple(path)
    return (path[0], title, *path[1:])


def _drill_groups(
    sections: Sequence[ChunkedSection], texts: Mapping[str, Sequence[str]]
) -> tuple[list[DrillGroup], dict[str, tuple[str, tuple[str, ...]]]]:
    """Drill groups and ``section_id -> (group id, contextual path)``.

    A group's range runs from its opener to the next opener or the end of the
    region. Inside it, a section is a member only with positive evidence: it
    is a numbered exercise, or a syntactic descendant of the opener or of a
    member. Other sections are listed as ``unassigned``; members whose root
    heading differs from the opener's are listed as ``ambiguous``. Both keep
    their syntactic path. The opener's own path is corrected only when its
    syntactic parent is a numbered exercise and the first exercise's parent is
    the root heading (the AFT-007 misparenting).
    """
    by_id = {section.section_id: section for section in sections}
    openers = [
        (index, first)
        for index in range(len(sections))
        if (first := _first_exercise(sections, index)) is not None
    ]
    groups: list[DrillGroup] = []
    context: dict[str, tuple[str, tuple[str, ...]]] = {}
    for number, (index, first) in enumerate(openers):
        opener = sections[index]
        title = opener.heading_path[-1]
        root = opener.heading_path[0]
        stop = openers[number + 1][0] if number + 1 < len(openers) else len(sections)
        accepted = {opener.section_id}
        members: list[str] = []
        unassigned: list[str] = []
        ambiguous: list[str] = []
        for section in sections[index + 1 : stop]:
            if section.region != opener.region:
                break
            exercise = _number(_title(section)) is not None
            if not exercise and section.parent_section_id not in accepted:
                unassigned.append(section.section_id)
                continue
            if section.heading_path[:1] != (root,):
                ambiguous.append(section.section_id)
                continue
            accepted.add(section.section_id)
            members.append(section.section_id)
            context[section.section_id] = (
                opener.section_id,
                _with_group(section.heading_path, title),
            )

        root_parent = sections[first].parent_section_id
        parent = by_id.get(opener.parent_section_id or "")
        misparented = (
            parent is not None
            and _number(_title(parent)) is not None
            and root_parent in by_id
            and by_id[root_parent].heading_path == (root,)
        )
        context[opener.section_id] = (
            opener.section_id,
            (root, title) if misparented else opener.heading_path,
        )
        code_match = _CODE.search(title)
        code = code_match.group(1) if code_match else None
        evidence = ["drill-heading", "numbering-restart"]
        if code is not None:
            caption = re.compile(rf"Figure \d+-\d+\.\s*{re.escape(code)}\.\d")
            if any(
                caption.search(text)
                for section_id in (opener.section_id, *members)
                for text in texts.get(section_id, ())
            ):
                evidence.append("figure-caption-code")
        groups.append(
            DrillGroup(
                section_id=opener.section_id,
                title=title,
                code=code,
                region=opener.region,
                syntactic_parent_section_id=opener.parent_section_id,
                contextual_parent_section_id=root_parent
                if misparented
                else opener.parent_section_id,
                first_exercise_section_id=sections[first].section_id,
                member_section_ids=tuple(members),
                unassigned_section_ids=tuple(unassigned),
                ambiguous_section_ids=tuple(ambiguous),
                evidence=tuple(evidence),
            )
        )
    return groups, context


# ---------------------------------------------------------------------------
# Contextualization
# ---------------------------------------------------------------------------


def contextualize_document(
    chunked: ChunkedDocument, source: ContextualSource
) -> ContextualDocument:
    """Attach metadata, contextual paths and embedding text to every chunk.

    Raises:
        RuntimeError: A chunk's identity, text or provenance changed (a bug).
    """
    document = chunked.document
    sections = {section.section_id: section for section in chunked.sections}
    labels = {
        page.page_number: page.printed_page.label if page.printed_page else None
        for page in chunked.pages
    }
    applied = document.document_id in SUPPORTED_DRILL_GROUP_DOCUMENTS
    groups: list[DrillGroup] = []
    context: dict[str, tuple[str, tuple[str, ...]]] = {}
    if applied:
        texts: dict[str, list[str]] = {}
        for chunk in chunked.chunks:
            texts.setdefault(chunk.section_id, []).append(chunk.text)
        groups, context = _drill_groups(chunked.sections, texts)

    chunks: list[ContextualChunk] = []
    for chunk in chunked.chunks:
        section = sections[chunk.section_id]
        group_id, path = context.get(section.section_id, (None, section.heading_path))
        chapter = (
            None
            if section.chapter is None
            else ChapterRef(section.chapter.number, section.chapter.title)
        )
        chunks.append(
            _enriched_chunk(
                document,
                ContextualChunk(
                    chunk_id=chunk.chunk_id,
                    ordinal=chunk.ordinal,
                    section_id=chunk.section_id,
                    index=chunk.index,
                    start=chunk.start,
                    end=chunk.end,
                    text=chunk.text,
                    text_sha256=chunk.text_sha256,
                    pages=chunk.pages,
                    source_spans=chunk.source_spans,
                    document_id=document.document_id,
                    edition_id=document.edition_id,
                    page_labels=tuple(PageLabel(p, labels[p]) for p in chunk.pages),
                    heading_path=section.heading_path,
                    contextual_heading_path=path,
                    parent_section_id=section.parent_section_id,
                    depth=section.depth,
                    kind=section.kind,
                    drill_group_id=group_id,
                    chapter=chapter,
                    region=section.region,
                    region_kind=section.region_kind,
                    chars=len(chunk.text),
                    content_class="",
                    heading_only=section.heading_only,
                    whitespace_only=chunk.whitespace_only,
                    damaged=_REPLACEMENT in chunk.text,
                    embedding_text="",
                    embedding_text_sha256="",
                    context_chars=0,
                ),
            )
        )
    result = ContextualDocument(
        source=source,
        config=chunked.config,
        document=document,
        drill_groups=tuple(groups),
        chunks=tuple(chunks),
        stats=_freeze(contextual_stats(chunks, groups, applied=applied)),
    )
    _check_integrity(chunked, result)
    return result


def _enriched_chunk(
    document: DocumentMetadata, chunk: ContextualChunk
) -> ContextualChunk:
    """``chunk`` with its derived fields (class and embedding text) computed.

    Used both when contextualizing and when checking a loaded file, so the
    two can never disagree.
    """
    embedding_text = build_embedding_text(
        publication_number=document.publication_number,
        title=document.title,
        chapter=chunk.chapter,
        heading_path=chunk.contextual_heading_path,
        text=chunk.text,
    )
    return replace(
        chunk,
        content_class=content_class(
            chunk.region_kind,
            chunk.region,
            chunk.contextual_heading_path,
            chunk.drill_group_id,
        ),
        embedding_text=embedding_text,
        embedding_text_sha256=text_sha256(embedding_text),
        context_chars=len(embedding_text) - len(chunk.text),
    )


def _check_integrity(chunked: ChunkedDocument, result: ContextualDocument) -> None:
    """Chunk count, identity, content and provenance must be unchanged."""
    if len(result.chunks) != len(chunked.chunks) or result.document != chunked.document:
        raise RuntimeError("contextualization changed the chunk count or document")
    for before, after in zip(chunked.chunks, result.chunks, strict=True):
        if (
            before.chunk_id,
            before.ordinal,
            before.section_id,
            before.index,
            before.start,
            before.end,
            before.text,
            before.text_sha256,
            before.pages,
            before.source_spans,
        ) != (
            after.chunk_id,
            after.ordinal,
            after.section_id,
            after.index,
            after.start,
            after.end,
            after.text,
            after.text_sha256,
            after.pages,
            after.source_spans,
        ) or not after.embedding_text.endswith(after.text):
            raise RuntimeError(
                f"chunk {after.ordinal} changed during contextualization"
            )


def contextual_stats(
    chunks: Sequence[ContextualChunk],
    groups: Sequence[DrillGroup],
    *,
    applied: bool,
) -> dict[str, Any]:
    """Wire-form statistics. All sizes are Unicode code points."""
    text_chars = sum(len(chunk.text) for chunk in chunks)
    embedding_chars = sum(len(chunk.embedding_text) for chunk in chunks)
    context = [chunk.context_chars for chunk in chunks]
    classes = dict.fromkeys(CONTENT_CLASSES, 0)
    for chunk in chunks:
        classes[chunk.content_class] += 1
    return {
        "chunks": len(chunks),
        "text_chars": text_chars,
        "embedding_chars": embedding_chars,
        "context_chars": {
            "total": sum(context),
            "mean": round(sum(context) / len(context), 2),
            "max": max(context),
        }
        if context
        else None,
        "embedding_amplification": round(embedding_chars / text_chars, 4)
        if text_chars
        else None,
        "content_class": classes,
        "drill_group_rules": "applied" if applied else "not-applied",
        "drill_groups": len(groups),
        "drill_group_members": sum(len(g.member_section_ids) for g in groups),
        "contextual_path_corrections": sum(
            1 for c in chunks if c.contextual_heading_path != c.heading_path
        ),
        "unassigned_in_group_range": sum(len(g.unassigned_section_ids) for g in groups),
        "ambiguous_members": sum(len(g.ambiguous_section_ids) for g in groups),
        "missing": {
            "chapter": sum(1 for c in chunks if c.chapter is None),
            "printed_label": sum(
                1 for c in chunks if any(label.label is None for label in c.page_labels)
            ),
            "heading_path": sum(1 for c in chunks if not c.heading_path),
        },
    }


# ---------------------------------------------------------------------------
# Self-check (load)
# ---------------------------------------------------------------------------


def _checked(
    data: Mapping[str, Any], error: type[SchemaValidationError]
) -> ContextualDocument:
    model = validate_contextual_checkpoint(data, error=error)
    document = document_from_model(model.document)
    groups = tuple(
        DrillGroup(
            section_id=g.section_id,
            title=g.title,
            code=g.code,
            region=g.region,
            syntactic_parent_section_id=g.syntactic_parent_section_id,
            contextual_parent_section_id=g.contextual_parent_section_id,
            first_exercise_section_id=g.first_exercise_section_id,
            member_section_ids=tuple(g.member_section_ids),
            unassigned_section_ids=tuple(g.unassigned_section_ids),
            ambiguous_section_ids=tuple(g.ambiguous_section_ids),
            evidence=tuple(g.evidence),
        )
        for g in model.drill_groups
    )
    # Derived fields are recomputed from the file's own fields, not trusted.
    chunks = [
        _enriched_chunk(
            document,
            ContextualChunk(
                chunk_id=c.chunk_id,
                ordinal=c.ordinal,
                section_id=c.section_id,
                index=c.index,
                start=c.start,
                end=c.end,
                text=c.text,
                text_sha256=c.text_sha256,
                pages=tuple(c.pages),
                source_spans=tuple(
                    ChunkSpan(s.page_number, s.start, s.end) for s in c.source_spans
                ),
                document_id=c.document_id,
                edition_id=c.edition_id,
                page_labels=tuple(
                    PageLabel(label.page_number, label.label) for label in c.page_labels
                ),
                heading_path=tuple(c.heading_path),
                contextual_heading_path=tuple(c.contextual_heading_path),
                parent_section_id=c.parent_section_id,
                depth=c.depth,
                kind=c.kind,
                drill_group_id=c.drill_group_id,
                chapter=None
                if c.chapter is None
                else ChapterRef(c.chapter.number, c.chapter.title),
                region=c.region,
                region_kind=c.region_kind,
                chars=c.chars,
                content_class="",
                heading_only=c.heading_only,
                whitespace_only=c.whitespace_only,
                damaged=c.damaged,
                embedding_text="",
                embedding_text_sha256="",
                context_chars=0,
            ),
        )
        for c in model.chunks
    ]
    stored = model.chunker.config
    result = ContextualDocument(
        source=ContextualSource(
            model.source.filename, model.source.sha256, model.source.schema_version
        ),
        config=ChunkingConfig(
            strategy=stored.strategy,
            chunk_size=stored.chunk_size,
            overlap=stored.overlap,
            separators=tuple(stored.separators),
            unit=stored.unit,
        ),
        document=document,
        drill_groups=groups,
        chunks=tuple(chunks),
        stats=_freeze(
            contextual_stats(
                chunks,
                groups,
                applied=document.document_id in SUPPORTED_DRILL_GROUP_DOCUMENTS,
            )
        ),
    )
    rebuilt = result.to_dict()
    if rebuilt != dict(data):
        raise error(
            [
                (
                    _first_difference(rebuilt, data),
                    "differs from the value rebuilt from the file's own fields "
                    "(embedding text, content class, flags or statistics)",
                )
            ]
        )
    return result


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------


def contextualize_chunked_file(path: str | Path) -> ContextualDocument:
    """Load a chunked checkpoint (2.4) and contextualize it.

    The file is read once (bounded); the same bytes are hashed
    (``source.sha256``) and parsed, then fully checked as ``load_chunked_json``
    does.

    Raises:
        OSError: The file cannot be read.
        InvalidExtractionFileError: Too large, not JSON, or not valid 2.4.
    """
    started = time.perf_counter()
    path = Path(path)
    raw = read_bounded_bytes(path)
    chunked = ChunkedDocument.from_dict(parse_checkpoint_json(raw, str(path)))
    result = contextualize_document(
        chunked, ContextualSource(path.name, hashlib.sha256(raw).hexdigest())
    )
    _log_summary(result, time.perf_counter() - started)
    return result


def _log_summary(document: ContextualDocument, seconds: float) -> None:
    """Statistics only: document content is never logged."""
    stats = document.stats
    classes = {name: count for name, count in stats["content_class"].items() if count}
    logger.info(
        "Contextualized %s: %d chunks, %d drill groups (%s), %d contextual path "
        "corrections, embedding amplification %s, classes %s (%.2f s)",
        bounded_text(document.source.filename, 120),
        stats["chunks"],
        stats["drill_groups"],
        stats["drill_group_rules"],
        stats["contextual_path_corrections"],
        stats["embedding_amplification"],
        classes,
        seconds,
    )


def save_contextual_json(
    document: ContextualDocument,
    output_path: str | Path,
    *,
    protected: Iterable[str | Path | None] = (),
    overwrite: bool = False,
) -> Path:
    """Validate, then write a contextual checkpoint atomically.

    ``check_output_path`` (schema 2.5) runs first, so the input, protected
    paths, PDFs, symlinks and any file that is not already a contextual
    checkpoint are never replaced.

    Raises:
        ProtectedPathError: The output path is refused.
        SchemaValidationError: The document is invalid (a bug).
        ChunkingLimitError: The serialized file would be too large.
        OSError: The output cannot be written.
    """
    protected = list(protected)
    check_output_path(
        output_path,
        protected=protected,
        overwrite=overwrite,
        schema_version=CONTEXTUAL_SCHEMA_VERSION,
    )
    data = document.to_dict()
    _checked(data, SchemaValidationError)
    size = len(json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8"))
    if size > MAX_CONTEXTUAL_OUTPUT_BYTES:
        raise ChunkingLimitError(
            f"output would be {size:,} bytes, over the "
            f"{MAX_CONTEXTUAL_OUTPUT_BYTES:,}-byte limit"
        )
    path = write_json_atomic(data, output_path)
    logger.info("Wrote contextual JSON: %s", path)
    return path


def load_contextual_json(path: str | Path) -> ContextualDocument:
    """Load and check a contextual checkpoint (schema 2.5).

    Raises:
        OSError: The file cannot be read.
        InvalidExtractionFileError: Too large, not JSON, or not valid 2.5.
    """
    return ContextualDocument.from_dict(
        parse_checkpoint_json(read_bounded_bytes(path), str(path))
    )


def verify_contextual_against_source(
    document: ContextualDocument, chunked_path: str | Path
) -> None:
    """Check a contextual document against the chunked file it claims to come from.

    The only check that proves the metadata is correct: the file's SHA-256
    must match ``source.sha256``, and contextualizing that (fully checked)
    file again must give an identical document.

    Raises:
        OSError: The file cannot be read.
        InvalidExtractionFileError: The file is not a valid 2.4 checkpoint.
        SourceMismatchError: The contextual document does not match the file.
    """
    path = Path(chunked_path)
    raw = read_bounded_bytes(path)
    sha256 = hashlib.sha256(raw).hexdigest()
    if sha256 != document.source.sha256:
        raise SourceMismatchError(
            f"{path.name}: SHA-256 {sha256[:12]}... does not match the recorded "
            f"source {document.source.sha256[:12]}..."
        )
    chunked = ChunkedDocument.from_dict(parse_checkpoint_json(raw, str(path)))
    expected = contextualize_document(chunked, document.source)
    if expected != document:
        where = _first_difference(expected.to_dict(), document.to_dict())
        raise SourceMismatchError(
            bounded_text(
                f"{path.name}: differs from contextualizing the source at {where}",
                2000,
            )
        )
