"""Conservative, idempotent whitespace and Unicode normalization of Markdown (AFT-006).

Pure text functions with no layout or publication knowledge. The goal is to
remove whitespace noise *without changing what the Markdown means*.

Permitted operations, applied only to **unprotected** lines:

1. Unicode NFC composition (never NFKC: ``¼`` stays ``¼``, ``ﬁ`` stays ``ﬁ``).
2. Line endings ``\\r\\n`` and ``\\r`` become ``\\n``.
3. Trailing spaces and tabs are removed, except a Markdown hard line break:
   two or more trailing spaces on a non-blank line followed by a non-blank
   line, which is kept exactly as it is.
4. A blank line (only spaces and tabs) becomes empty.
5. Runs of blank lines collapse to a single blank line.
6. Blank lines at the start and end of the text are removed, along with the
   final line ending. Indentation of the first line is kept.

Nothing else changes: no internal spaces are collapsed, no indentation is
removed, tabs are not expanded, and emphasis, HTML, tables, URLs, list
markers and U+FFFD replacement characters are untouched. Only ASCII spaces and
tabs count as whitespace here; other Unicode spaces (for example NBSP) are kept.

**Protected lines** are left byte-for-byte unchanged, including their line
endings and Unicode form:

* fenced code blocks (backticks or tildes, at any indentation), from the
  opening fence to the matching closing fence;
* preformatted HTML blocks (``<pre>``, ``<script>``, ``<style>``,
  ``<textarea>``) up to the line with the closing tag;
* indented code blocks (CommonMark): lines indented by 4 or more columns that
  start after a blank line (or at the start of the text) outside a list.

A fence or HTML block that is never closed protects everything to the end of
the text (CommonMark behavior, and the conservative choice). Protection is
detected per text: callers normalize one page at a time, so a block that
continues from a previous page is not recognized as such.

``normalize_markdown`` is idempotent: ``normalize_markdown(x)`` is a fixed
point. Every regular expression here matches in linear time.
"""

import re
import unicodedata
from dataclasses import dataclass

# Line endings: CRLF first so it counts as one ending.
_LINE_ENDING = re.compile(r"(\r\n|\r|\n)")
_BLANK = re.compile(r"[ \t]*")
# Fences may be indented by any number of spaces (more than CommonMark allows):
# a fence inside a list item is still protected. Over-protecting only means
# less whitespace cleanup, never changed content.
_FENCE_OPEN = re.compile(r" *(?P<fence>`{3,}(?=[^`]*$)|~{3,})")
_PRE_OPEN = re.compile(r" *<(?P<tag>pre|script|style|textarea)(?:[ \t>]|$)", re.I)
_PRE_CLOSE = re.compile(r"</(?:pre|script|style|textarea)>", re.I)
_LIST_ITEM = re.compile(r"[ \t]*(?:[-*+]|\d{1,9}[.)])(?:[ \t]|$)")
_TAB_WIDTH = 4


@dataclass(slots=True)
class _Line:
    text: str
    ending: str
    """``"\\r\\n"``, ``"\\r"``, ``"\\n"`` or ``""`` (last line)."""
    protected: bool = False


def normalize_markdown(text: str) -> str:
    """Return ``text`` with the permitted normalizations applied (see module doc)."""
    lines = _split_lines(text)
    _mark_protected(lines)

    for position, line in enumerate(lines):
        if line.protected:
            continue
        content = unicodedata.normalize("NFC", line.text)
        if _is_blank(content):
            content = ""
        elif not (
            content.endswith("  ")  # hard line break (content is not blank)
            and position + 1 < len(lines)
            and not _is_blank(lines[position + 1].text)
        ):
            content = content.rstrip(" \t")
        line.text = content
        line.ending = "\n"

    kept: list[_Line] = []
    for line in lines:
        is_gap = not line.protected and line.text == ""
        if is_gap and (not kept or (not kept[-1].protected and kept[-1].text == "")):
            continue  # leading blank line, or a second blank line in a row
        kept.append(line)
    while kept and not kept[-1].protected and kept[-1].text == "":
        kept.pop()
    if kept and not kept[-1].protected:
        kept[-1].ending = ""
    return "".join(line.text + line.ending for line in kept)


def protected_line_numbers(text: str) -> list[int]:
    """0-based numbers of the lines ``normalize_markdown`` leaves untouched.

    Lines are split on ``\\r\\n``, ``\\r`` and ``\\n``. Exposed for tests and
    diagnostics.
    """
    lines = _split_lines(text)
    _mark_protected(lines)
    return [number for number, line in enumerate(lines) if line.protected]


def _split_lines(text: str) -> list[_Line]:
    parts = _LINE_ENDING.split(text)
    # re.split with a capturing group alternates text, ending, text, ...
    return [
        _Line(parts[index], parts[index + 1] if index + 1 < len(parts) else "")
        for index in range(0, len(parts), 2)
    ]


def _is_blank(text: str) -> bool:
    return _BLANK.fullmatch(text) is not None


def _indent_columns(text: str) -> int:
    columns = 0
    for char in text:
        if char == " ":
            columns += 1
        elif char == "\t":
            columns += _TAB_WIDTH - columns % _TAB_WIDTH
        else:
            break
    return columns


def _mark_protected(lines: list[_Line]) -> None:
    """Mark code blocks and preformatted HTML blocks as protected (one pass)."""
    position = 0
    after_blank = True  # the start of the text counts as following a blank line
    in_list = False
    count = len(lines)
    while position < count:
        text = lines[position].text
        if fence := _FENCE_OPEN.match(text):
            end = _find_fence_close(lines, position + 1, fence.group("fence"))
            position = _protect(lines, position, end)
            after_blank = False
            continue
        if _PRE_OPEN.match(text):
            end = _find_pre_close(lines, position)
            position = _protect(lines, position, end)
            after_blank = False
            continue
        if _is_blank(text):
            after_blank = True
            position += 1
            continue
        indent = _indent_columns(text)
        if indent >= 4 and after_blank and not in_list:
            end = position
            for probe in range(position + 1, count):
                probe_text = lines[probe].text
                if _is_blank(probe_text):
                    continue
                if _indent_columns(probe_text) < 4:
                    break
                end = probe
            position = _protect(lines, position, end)
            after_blank = False
            continue
        if _LIST_ITEM.match(text):
            in_list = True
        elif after_blank and indent < 2:
            in_list = False  # a new unindented paragraph ends the list
        after_blank = False
        position += 1


def _protect(lines: list[_Line], start: int, end: int) -> int:
    """Protect lines ``start..end`` (inclusive); return the next position."""
    for line in lines[start : end + 1]:
        line.protected = True
    return end + 1


def _find_fence_close(lines: list[_Line], start: int, fence: str) -> int:
    """Index of the closing fence, or the last line if the fence is unclosed."""
    closing = re.compile(rf" *{re.escape(fence[0])}{{{len(fence)},}}[ \t]*")
    for position in range(start, len(lines)):
        if closing.fullmatch(lines[position].text):
            return position
    return len(lines) - 1


def _find_pre_close(lines: list[_Line], start: int) -> int:
    """Index of the line holding the closing tag (maybe ``start`` itself)."""
    for position in range(start, len(lines)):
        if _PRE_CLOSE.search(lines[position].text):
            return position
    return len(lines) - 1
