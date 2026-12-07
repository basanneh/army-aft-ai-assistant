"""ATX heading detection for section segmentation (AFT-007).

Pure text functions, no publication knowledge. Reference: CommonMark 0.31.2,
section 4.2 (ATX headings). Supported, and only this:

* An ATX heading is a line with 0-3 spaces of indentation, then 1-6 ``#``
  characters, then a space, a tab or the end of the line. ``#5``, ``\\# x``,
  ``####### x`` and lines indented by 4 or more columns are not headings.
* The optional closing sequence (a run of ``#`` preceded by a space or tab,
  or making up the whole content) is removed, with surrounding spaces and
  tabs. ``# foo#`` keeps its ``#``; ``# foo \\#`` keeps the escaped ``#``.
* An empty heading (``#``, ``## ##``) is valid and has an empty title.

Whether a heading line is a *section boundary* is decided by the caller
(``segmentation``), which also skips protected blocks and container lines.
Not supported here: Setext headings (only reported, see
``is_setext_underline``), and container semantics beyond the simple
line-prefix checks below. Full CommonMark compliance is not claimed.

Every regular expression is anchored and matches in linear time; the closing
sequence is removed by code, not by a backtracking pattern.
"""

import re
from collections.abc import Iterator
from dataclasses import dataclass

# Line endings, split exactly as ``markdown_normalization`` does (CRLF first).
LINE_ENDING = re.compile(r"\r\n|\r|\n")

_ATX_OPEN = re.compile(r" {0,3}(#{1,6})(?=[ \t]|$)")
_INDENT = re.compile(r" *")
# A blockquote marker, or a list-item marker followed by a space or tab.
_CONTAINER_PREFIX = re.compile(r"[ \t]{0,3}(?:>[ \t]?|(?:[-*+]|\d{1,9}[.)])[ \t]+)")
_LIST_ITEM = re.compile(r"[ \t]{0,3}(?:[-*+]|\d{1,9}[.)])(?:[ \t]|$)")
_TABLE_ROW = re.compile(r"[ \t]{0,3}\|")
_SETEXT_UNDERLINE = re.compile(r" {0,3}(?:=+|-+)[ \t]*")
_BLANK = re.compile(r"[ \t]*")
# Outer emphasis removed from a title, longest marker first.
_EMPHASIS_MARKERS = ("***", "___", "**", "__", "*", "_")
_MAX_CONTAINER_DEPTH = 8


@dataclass(frozen=True, slots=True)
class AtxHeading:
    level: int
    """1-6: the number of opening ``#`` characters."""
    indent: int
    """Leading spaces (0-3)."""
    text: str
    """Inline Markdown content, exactly as written, without the opening and
    closing sequences and surrounding spaces or tabs."""
    title: str
    """``text`` without one outer emphasis pair wrapping all of it (derived)."""


def iter_lines(text: str) -> Iterator[tuple[int, int, int]]:
    """Yield ``(start, end, next_start)`` for every line of ``text``.

    ``text[start:end]`` is the line without its ending; ``next_start`` is
    where the next line begins. Line numbering matches
    ``markdown_normalization.protected_line_numbers``.
    """
    start = 0
    for match in LINE_ENDING.finditer(text):
        yield start, match.start(), match.end()
        start = match.end()
    yield start, len(text), len(text)


def parse_atx_heading(line: str) -> AtxHeading | None:
    """Parse one line (without its line ending) as an ATX heading, or ``None``."""
    match = _ATX_OPEN.match(line)
    if match is None:
        return None
    content = _strip_closing_sequence(line[match.end() :].strip(" \t"))
    return AtxHeading(
        level=len(match.group(1)),
        indent=match.start(1),
        text=content,
        title=heading_title(content),
    )


def _strip_closing_sequence(content: str) -> str:
    """Remove an optional closing ``#`` run (``content`` is already trimmed)."""
    end = len(content)
    while end > 0 and content[end - 1] == "#":
        end -= 1
    if end == len(content):
        return content  # no trailing '#'
    if end == 0:
        return ""  # the whole content is a closing sequence: an empty heading
    if content[end - 1] in " \t":
        return content[:end].rstrip(" \t")
    return content  # e.g. "foo#" or "foo \\#": the '#' is content


def heading_title(text: str) -> str:
    """``text`` without one outer emphasis pair that wraps all of it.

    ``**4. ROWER**`` -> ``4. ROWER``; ``**A** and **B**`` is unchanged (the
    markers do not wrap the whole text). Nothing else is changed: no escapes
    are resolved and inner emphasis is kept.
    """
    for marker in _EMPHASIS_MARKERS:
        size = len(marker)
        if (
            len(text) > 2 * size
            and text.startswith(marker)
            and text.endswith(marker)
            and marker not in text[size:-size]
        ):
            inner = text[size:-size]
            if inner.strip(" \t") == inner:
                return inner
            return text
    return text


def is_list_item(line: str) -> bool:
    return _LIST_ITEM.match(line) is not None


def is_blank(line: str) -> bool:
    return _BLANK.fullmatch(line) is not None


def indent_width(line: str) -> int:
    """Leading spaces (tabs are not counted: a tab-indented line is not ATX)."""
    match = _INDENT.match(line)
    return match.end() if match else 0


def is_container_heading_like(line: str) -> bool:
    """True for heading-like text inside a blockquote, list item or table row.

    ``> # x``, ``- ## x``, ``1. # x`` and a table row whose first cell starts
    with an ATX marker. Such lines are never section boundaries: splitting
    there would cut a quote, list or table in two.
    """
    if _TABLE_ROW.match(line):
        cell = line.split("|", 2)[1] if line.count("|") >= 1 else ""
        return _ATX_OPEN.match(cell.strip(" \t")) is not None
    rest = line
    for _ in range(_MAX_CONTAINER_DEPTH):  # bounded: no unbounded nesting
        match = _CONTAINER_PREFIX.match(rest)
        if match is None or match.end() == 0:
            break
        rest = rest[match.end() :]
        if _ATX_OPEN.match(rest):
            return True
    return False


def is_setext_underline(line: str) -> bool:
    """``===`` or ``---`` (0-3 spaces of indentation): a Setext underline candidate."""
    return _SETEXT_UNDERLINE.fullmatch(line) is not None


def is_table_row(line: str) -> bool:
    return _TABLE_ROW.match(line) is not None


def starts_container(line: str) -> bool:
    """A blockquote, list item or table row line."""
    return line.lstrip(" ").startswith(">") or is_list_item(line) or is_table_row(line)
