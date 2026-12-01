"""Typed access to the text of classified layout boxes, plus safe normalization.

This module knows nothing about publications or metadata. It answers one
question: "what text does a box of class X contain?"

* ``BoxText.raw`` is the exact Markdown slice, never modified, so it can be
  shown as evidence or used with the box's offsets.
* ``BoxText.text`` is ``inline_text(raw)``: Markdown and HTML markup removed for
  matching. It is never written back into the extracted Markdown.
"""

import re
from collections.abc import Collection, Iterable
from dataclasses import dataclass

from backend.ingestion.pdf_extractor import LayoutBox, PageText

# "<br>", "<br/>", "<br />" become a space.
_BR = re.compile(r"<br\s*/?>", re.IGNORECASE)
# Only these simple inline tags are unwrapped; any other "<...>" is kept as text
# (e.g. "< 5 reps" must survive).
_INLINE_TAGS = re.compile(r"</?(?:u|b|i|em|strong|sup|sub)>", re.IGNORECASE)
# Heading markers only at the start of a line and followed by whitespace, so
# "Exercise #4" or a line starting "#4" is left alone.
_HEADING = re.compile(r"^[ \t]{0,3}#{1,6}[ \t]+", re.MULTILINE)
# Emphasis delimiters (*, _) only at word boundaries:
# opening: at the start or after whitespace/opening punctuation, before a non-space;
# closing: after a non-space, at the end or before whitespace/closing punctuation.
# A lone "*" between spaces ("5 * 10") and underscores inside words
# ("snake_case") never match either rule.
_EMPHASIS_OPEN = re.compile(r"(?<![^\s(\[{\"“'‘])[*_]+(?=\S)")
_EMPHASIS_CLOSE = re.compile(r"(?<=\S)[*_]+(?![^\s)\]}\"”'’.,;:!?])")


def inline_text(markdown: str) -> str:
    """Return ``markdown`` as plain single-line text for matching.

    Removes heading markers, emphasis delimiters at word boundaries, ``<br>``
    and a few inline HTML tags, then collapses whitespace. Meaningful
    characters (``#4``, ``5 * 10``, ``snake_case``, ``7-22.02``, “ ” – °) are
    kept. Unbalanced emphasis such as ``***ATP 7-22.02**`` is handled.
    """
    text = _BR.sub(" ", markdown)
    text = _INLINE_TAGS.sub("", text)
    text = _HEADING.sub("", text)
    text = _EMPHASIS_OPEN.sub("", text)
    text = _EMPHASIS_CLOSE.sub("", text)
    return " ".join(text.split())


@dataclass(frozen=True, slots=True)
class BoxText:
    """The text of one layout box, with enough context to cite it."""

    page_number: int
    """Physical page number, starting at 1."""

    box: LayoutBox

    raw: str
    """Exact Markdown covered by the box (``page.box_text(box)``)."""

    text: str
    """``inline_text(raw)``: normalized for matching only."""


def box_texts(page: PageText, category: str) -> list[BoxText]:
    """Return the texts of ``page``'s boxes of class ``category``, in reading order.

    Box offsets were validated when the page was extracted or loaded, so the
    slices are always within the page's Markdown. Unknown classes give ``[]``.
    """
    return [
        _box_text(page, box)
        for box in sorted(page.page_boxes, key=lambda b: b.index)
        if box.category == category
    ]


def find_box_texts(
    pages: Iterable[PageText], categories: Collection[str]
) -> list[BoxText]:
    """Return texts of boxes in any of ``categories``, in page then reading order."""
    return [
        _box_text(page, box)
        for page in pages
        for box in sorted(page.page_boxes, key=lambda b: b.index)
        if box.category in categories
    ]


def _box_text(page: PageText, box: LayoutBox) -> BoxText:
    raw = page.box_text(box)
    return BoxText(
        page_number=page.page_number, box=box, raw=raw, text=inline_text(raw)
    )
