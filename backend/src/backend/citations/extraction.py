"""Deterministic ``[Source N]`` extraction (AFT-023).

Grammar
-------
A **candidate** starts at ``[`` followed by ``source`` or ``sources`` in any
letter case, not followed by another letter. ``[Source 1]``, ``[source 1]``,
``[Sources 1]`` and ``[Source1]`` are candidates; ``[Sourcebook]``,
``[ATP 7-22.02](url)``, ``[note]`` and ``[1]`` are not and are ignored.

After the prefix, the **body** is at most :data:`MAX_BODY_CHARS` characters
up to the first ``]``; a ``[`` or a newline ends it early.

A candidate is **canonical** (a :class:`SourceReference`) only if it is
exactly ``[Source N]``: capital ``S``, one space, ``N`` matching
``[1-9][0-9]{0,5}`` (ASCII digits, no sign, no leading zero), ``]``, and not
followed by ``(``. Any other candidate is **malformed**, with one reason:

==================  =====================================================
``link``            ``[Source 1](url)``: a closed candidate followed by ``(``
``bad_format``      wrong case or plural (``[source 1]``, ``[Sources 1]``),
                    no single space (``[Source1]``, ``[Source  1]``), a list
                    (``[Source 1, 2]``), or an empty body (``[Source]``)
``negative``        ``[Source -1]``
``zero``            ``[Source 0]``, ``[Source 000]``
``leading_zero``    ``[Source 01]``
``oversized``       more than six digits, however long the digit run
``non_numeric``     one token that is not a number (``[Source abc]``,
                    ``[Source 1.5]``, ``[Source +1]``)
``unterminated``    no ``]`` within the bounded body (``[Source 1`` at the
                    end, before a newline or another ``[``)
==================  =====================================================

A canonical number that names no supplied source (``[Source 7]`` with three
sources) is well-formed: resolution reports it as unresolved, not malformed.

Bounds and safety
-----------------
- One left-to-right pass: every search starts after the previous marker, so
  the work is linear in the answer length. The patterns have no nested or
  ambiguous repetition, so there is no catastrophic backtracking.
- ``int()`` only ever sees one to six ASCII digits.
- The answer is never modified. Malformed markers are recorded as a fixed
  reason code and offsets, never as text.
- Markers are matched anywhere in the answer, including inside Markdown code
  spans: the grammar does not interpret Markdown beyond the ``link`` rule.
"""

from __future__ import annotations

import re
from typing import cast

from backend.citations.models import (
    MAX_SOURCE_ID_DIGITS,
    AnswerSpan,
    ExtractedReferences,
    MalformedReason,
    MalformedReference,
    SourceReference,
)

MAX_BODY_CHARS = 32
"""Longest body examined after the ``[Source`` prefix."""

CANONICAL_PREFIX = "[Source"

_CANDIDATE = re.compile(r"\[(?i:sources?)(?![^\W\d_])")
_BODY = re.compile(rf"[^\[\]\n]{{0,{MAX_BODY_CHARS}}}")
_DIGIT_RUN = re.compile(r"[0-9]*")
_NUMBER = re.compile(r" (-?)([0-9]+)")
_TOKEN = re.compile(r" [^\s,;]+")


def extract_references(answer: str) -> ExtractedReferences:
    """Extract canonical references and malformed markers from ``answer``.

    References are deduplicated by source ID and ordered by first
    appearance; each keeps the spans of all its occurrences.
    """
    if type(answer) is not str:
        raise TypeError("answer must be a str")

    spans: dict[int, list[AnswerSpan]] = {}  # insertion order = first appearance
    malformed: list[MalformedReference] = []
    position = 0
    while (candidate := _CANDIDATE.search(answer, position)) is not None:
        reason, source_id, end = _read(answer, candidate)
        span = AnswerSpan(candidate.start(), end)
        if reason is None:
            spans.setdefault(source_id, []).append(span)
        else:
            malformed.append(MalformedReference(reason, span))
        position = end

    return ExtractedReferences(
        references=tuple(
            SourceReference(source_id, tuple(found))
            for source_id, found in spans.items()
        ),
        malformed=tuple(malformed),
    )


def _read(
    answer: str, candidate: re.Match[str]
) -> tuple[MalformedReason | None, int, int]:
    """Classify one candidate. Returns (reason or None, source ID, end)."""
    body = cast(re.Match[str], _BODY.match(answer, candidate.end()))  # {0,n}
    inner, end = body.group(), body.end()

    number = _NUMBER.fullmatch(inner)
    if (
        number is not None
        and len(inner) == MAX_BODY_CHARS
        and _is_ascii_digit(answer, end)
    ):
        # A digit run longer than the body window: consume all of it so the
        # span covers the whole marker. No integer conversion happens.
        end = cast(re.Match[str], _DIGIT_RUN.match(answer, end)).end()
        if answer.startswith("]", end):
            end += 1
        return ("negative" if number.group(1) else "oversized"), 0, end

    if not answer.startswith("]", end):
        return "unterminated", 0, end
    end += 1
    if answer.startswith("(", end):
        return "link", 0, end
    if candidate.group() != CANONICAL_PREFIX:
        return "bad_format", 0, end
    if number is not None:
        sign, digits = number.groups()
        if sign:
            return "negative", 0, end
        if digits.strip("0") == "":
            return "zero", 0, end
        if digits[0] == "0":
            return "leading_zero", 0, end
        if len(digits) > MAX_SOURCE_ID_DIGITS:
            return "oversized", 0, end
        return None, int(digits), end
    if _TOKEN.fullmatch(inner):
        return "non_numeric", 0, end
    return "bad_format", 0, end


def _is_ascii_digit(text: str, index: int) -> bool:
    return index < len(text) and "0" <= text[index] <= "9"
