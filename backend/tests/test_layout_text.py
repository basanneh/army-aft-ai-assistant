"""Unit tests for backend.ingestion.layout_text."""

import pytest
from conftest import layout_page

from backend.ingestion.layout_text import (
    BoxText,
    box_texts,
    find_box_texts,
    inline_text,
)
from backend.ingestion.pdf_extractor import PageText

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# inline_text: markup removed
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("markdown", "expected"),
    [
        ("### **October 2020** \n\n", "October 2020"),
        ("**ATP 7-22.02**", "ATP 7-22.02"),
        ("***ATP 7-22.02**", "ATP 7-22.02"),  # unbalanced, seen on ATP page 3
        ("## **HOLISTIC HEALTH AND FITNESS**", "HOLISTIC HEALTH AND FITNESS"),
        ("_Active Army_ and **Reserve:**", "Active Army and Reserve:"),
        ("**_Preparation Drill_**<br>**_(Standard)_**", "Preparation Drill (Standard)"),
        ("<u>(https://armypubs.army.mil/)</u>", "(https://armypubs.army.mil/)"),
        ("**_Note._** Soldiers", "Note. Soldiers"),
        ("(**bold**)", "(bold)"),
        ("“_UNCOVER_.”", "“UNCOVER.”"),
        ("  Hello \n\n  World  ", "Hello World"),
        ("", ""),
    ],
)
def test_inline_text_removes_markup(markdown: str, expected: str) -> None:
    assert inline_text(markdown) == expected


# ---------------------------------------------------------------------------
# inline_text: meaningful characters preserved
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Exercise #4",
        "#4 is next",  # "#" at line start without a following space
        "5 * 10 = 50",
        "snake_case and file_name_v2",
        "https://example.mil/a_b_c",
        "ATP 7-22.02",
        "Café – “quoted” ±5° naïve",
        "< 5 reps",
        "a <custom> tag",
        "x*y and a_b",
    ],
)
def test_inline_text_preserves_meaningful_characters(text: str) -> None:
    assert inline_text(text) == text


# ---------------------------------------------------------------------------
# box_texts / find_box_texts
# ---------------------------------------------------------------------------


def test_box_texts_returns_raw_and_normalized_text() -> None:
    page = layout_page(
        1, ("page-header", "**ATP 7-22.02** \n\n"), ("title", "## **TITLE** \n\n")
    )

    [title] = box_texts(page, "title")

    assert isinstance(title, BoxText)
    assert title.page_number == 1
    assert title.raw == "## **TITLE** \n\n"  # exact slice, byte-identical
    assert title.raw == page.box_text(title.box)
    assert title.text == "TITLE"


def test_box_texts_returns_multiple_matches_in_reading_order() -> None:
    page = layout_page(
        1,
        ("section-header", "### **October 2020**\n\n"),
        ("text", "body\n\n"),
        ("section-header", "## **HEADQUARTERS**\n\n"),
    )

    assert [b.text for b in box_texts(page, "section-header")] == [
        "October 2020",
        "HEADQUARTERS",
    ]


def test_box_texts_uses_box_index_not_tuple_order() -> None:
    page = layout_page(1, ("section-header", "first "), ("section-header", "second "))
    reordered = PageText(
        page_number=1, markdown=page.markdown, page_boxes=page.page_boxes[::-1]
    )

    assert [b.text for b in box_texts(reordered, "section-header")] == [
        "first",
        "second",
    ]


def test_box_texts_unknown_class_returns_empty_list() -> None:
    page = layout_page(1, ("title", "T"))

    assert box_texts(page, "unknown") == []
    assert box_texts(PageText(page_number=2, markdown=""), "title") == []


def test_find_box_texts_spans_pages_and_classes() -> None:
    pages = [
        layout_page(1, ("page-header", "H1 "), ("text", "x ")),
        layout_page(2, ("page-footer", "F2 "), ("page-header", "H2 ")),
    ]

    found = find_box_texts(pages, {"page-header", "page-footer"})

    assert [(b.page_number, b.text) for b in found] == [(1, "H1"), (2, "F2"), (2, "H2")]
