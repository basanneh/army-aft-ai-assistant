"""Embedding input preparation and token counting (AFT-010, AFT-011).

The production document input is the AFT-010 provisional contract
(``DOCUMENT_INPUT``): a contextual chunk's ``embedding_text``, verified against
its recorded hashes, with normalization version 1 applied. Inputs are new
strings; chunk records, text, ids, hashes and citation metadata are never
changed.

Token counts come from the model's own tokenizer, with special tokens and
without truncation, so an input the model would silently cut is always
visible.
"""

import re
from collections.abc import Callable, Sequence
from typing import Any

from backend.ingestion.contextual import ContextualChunk, chapter_line
from backend.ingestion.schema import text_sha256

NORMALIZATION_VERSION = "1"
NORMALIZATION_RULE = (
    "contents-class chunks only: each run of 3 or more '.' (a dot leader) "
    "is replaced by one space; all other chunks are unchanged"
)
DOCUMENT_INPUT = "contextual-embedding-text"
"""Name of the document input contract recorded in the embedding space."""

_DOT_LEADER = re.compile(r"\.{3,}")


class EmbeddingInputError(ValueError):
    """An embedding input is empty, too long or not what its contract says.

    Messages name inputs by index or chunk id, never by their text.
    """


def normalize_embedding_text(text: str, content_class: str) -> str:
    """Apply normalization version 1 to one contextual embedding text."""
    if content_class != "contents":
        return text
    return _DOT_LEADER.sub(" ", text)


def map_normalized_offset(text: str, content_class: str, offset: int) -> int:
    """Map an end offset in ``text`` to the same point after normalization.

    Uses the normalization's own pattern. Each dot leader (``m.start`` to
    ``m.end``) becomes one space, so later offsets shift left by
    ``len - 1``. An offset strictly inside a leader maps to the end of its
    replacement space: the whole replaced leader must be visible, which is
    the conservative choice.
    """
    if not 0 <= offset <= len(text):
        raise ValueError(f"offset {offset} outside text of length {len(text)}")
    if content_class != "contents":
        return offset
    shift = 0
    for m in _DOT_LEADER.finditer(text):
        if offset <= m.start():
            break
        if offset < m.end():
            return m.start() - shift + 1
        shift += m.end() - m.start() - 1
    return offset - shift


def document_input(chunk: ContextualChunk) -> str:
    """The production embedding input for one contextual chunk.

    Verifies, before anything is embedded, that the chunk is a schema-2.5
    ``ContextualChunk`` whose text and embedding text still match their
    recorded SHA-256 hashes and whose embedding text ends with the chunk text
    (the contextual template), then applies normalization version 1.

    Raises:
        TypeError: Not a ``ContextualChunk``.
        EmbeddingInputError: A hash or the template does not match.
    """
    if not isinstance(chunk, ContextualChunk):
        raise TypeError(
            f"expected a ContextualChunk, not {type(chunk).__name__}; prepared "
            "text must go through embed_documents"
        )
    if text_sha256(chunk.text) != chunk.text_sha256:
        raise EmbeddingInputError(f"chunk {chunk.chunk_id}: text hash mismatch")
    if text_sha256(chunk.embedding_text) != chunk.embedding_text_sha256:
        raise EmbeddingInputError(
            f"chunk {chunk.chunk_id}: embedding text hash mismatch"
        )
    if not chunk.embedding_text.endswith(chunk.text):
        raise EmbeddingInputError(
            f"chunk {chunk.chunk_id}: embedding text does not end with the chunk text"
        )
    if not _follows_template(chunk):
        raise EmbeddingInputError(
            f"chunk {chunk.chunk_id}: embedding text does not follow the "
            "contextual template v1"
        )
    return normalize_embedding_text(chunk.embedding_text, chunk.content_class)


def _follows_template(chunk: ContextualChunk) -> bool:
    """Structural check of template v1 (AFT-009 ``build_embedding_text``).

    Template v1 is ``"\\n".join(lines) + "\\n\\n" + text``, where ``lines`` are
    the document line (publication number and title), the chapter line and
    the heading line, each present only if it has content. The check:

    * the context is ``context_chars`` long: empty only for a chunk without a
      chapter, otherwise non-empty lines ending in one blank line;
    * a chunk with a chapter ends its context with exactly the line AFT-009's
      ``chapter_line`` builds for it (``Chapter 1`` never matches
      ``Chapter 10``), optionally followed by one single-line heading line,
      and preceded only by a non-empty document line.

    **Verification boundary.** The publication number and title are document
    metadata, not on the chunk, so the document line is not rebuilt: it may
    hold any text, including several lines or only whitespace (both are
    legitimate AFT-009 output). Nor is the heading line's wording rebuilt
    (it depends on the title). For a chunk without a chapter only the
    structure is checked. This is structural validation, not proof that the
    context is authentic; the text hashes tie it to the checkpoint that
    AFT-009 wrote and validated.
    """
    context_chars = len(chunk.embedding_text) - len(chunk.text)
    if chunk.context_chars != context_chars:
        return False
    if context_chars == 0:
        return chunk.chapter is None  # a chapter always produces a context line
    context = chunk.embedding_text[:context_chars]
    if not context.endswith("\n\n") or context_chars == 2:
        return False
    if chunk.chapter is None:
        return True
    body, line = context[:-2], chapter_line(chunk.chapter)
    candidates = [body]  # ... chapter line last
    head, newline, heading = body.rpartition("\n")
    if newline and heading.strip():
        candidates.append(head)  # ... chapter line, then one heading line
    return any(
        candidate.endswith(line)
        and _is_document_prefix(candidate[: len(candidate) - len(line)])
        for candidate in candidates
    )


def _is_document_prefix(prefix: str) -> bool:
    """Nothing, or a non-empty document line (any text) and its line break."""
    return prefix == "" or (len(prefix) > 1 and prefix.endswith("\n"))


# A tokenizer is any callable with the Hugging Face signature used below.
Tokenizer = Callable[..., Any]


def count_tokens(tokenizer: Tokenizer, texts: Sequence[str]) -> list[int]:
    """Token count of each text, including special tokens, never truncated."""
    if not texts:
        return []
    encoded = tokenizer(list(texts), add_special_tokens=True, truncation=False)
    return [len(ids) for ids in encoded["input_ids"]]
