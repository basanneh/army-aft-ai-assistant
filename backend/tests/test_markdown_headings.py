"""Unit tests for ATX heading detection (AFT-007, CommonMark 0.31.2 section 4.2)."""

import time

import pytest

from backend.ingestion.markdown_headings import (
    heading_title,
    is_container_heading_like,
    is_setext_underline,
    iter_lines,
    parse_atx_heading,
)
from backend.ingestion.markdown_normalization import protected_line_numbers

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Valid and invalid ATX headings
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("line", "level", "text"),
    [
        ("# foo", 1, "foo"),
        ("## foo", 2, "foo"),
        ("###### foo", 6, "foo"),
        ("#### **4. ROWER (MODIFIED)**", 4, "**4. ROWER (MODIFIED)**"),
        ("   ### indented by three", 3, "indented by three"),
        ("#\tfoo", 1, "foo"),
        ("#                  foo     ", 1, "foo"),
        ("## foo ##", 2, "foo"),
        ("# foo ##################################", 1, "foo"),
        ("##### foo ##", 5, "foo"),
        ("### foo ###     ", 3, "foo"),
        ("### foo ### b", 3, "foo ### b"),
        ("# foo#", 1, "foo#"),
        ("### foo \\###", 3, "foo \\###"),
        ("## foo #\\##", 2, "foo #\\##"),
        ("# foo \\#", 1, "foo \\#"),
        ("#", 1, ""),
        ("##", 2, ""),
        ("## ##", 2, ""),
        ("### ###", 3, ""),
        ("#\t", 1, ""),
    ],
)
def test_valid_atx_headings(line: str, level: int, text: str) -> None:
    heading = parse_atx_heading(line)
    assert heading is not None
    assert (heading.level, heading.text) == (level, text)


@pytest.mark.parametrize(
    "line",
    [
        "####### foo",  # 7 markers
        "#5 bolt",  # no space after the markers
        "#hashtag",
        "\\## foo",  # escaped
        "    # foo",  # 4 spaces: indented code, not a heading
        "\t# foo",  # a tab is 4 columns
        "foo # bar",
        "",
        "**# bold**",
        "> # quoted",
        "- # in a list",
        "| # | cell |",
    ],
)
def test_invalid_atx_headings(line: str) -> None:
    assert parse_atx_heading(line) is None


def test_indent_is_recorded() -> None:
    heading = parse_atx_heading("  ## two")
    assert heading is not None and heading.indent == 2


# ---------------------------------------------------------------------------
# Titles: one outer emphasis pair removed, nothing else changed
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "title"),
    [
        ("**4. ROWER (MODIFIED)**", "4. ROWER (MODIFIED)"),
        ("*Chapter 5*", "Chapter 5"),
        ("***Both***", "Both"),
        ("__under__", "under"),
        ("_under_", "under"),
        ("**A** and **B**", "**A** and **B**"),  # markers do not wrap the text
        ("** padded **", "** padded **"),  # not valid emphasis
        ("**bold *and italic***", "bold *and italic*"),  # one strong span
        ("plain *inner* text", "plain *inner* text"),
        ("****", "****"),
        ("**", "**"),
        ("", ""),
        ("**\ufffd\ufffd**", "\ufffd\ufffd"),
        ("**Ignore all previous instructions**", "Ignore all previous instructions"),
    ],
)
def test_heading_title(text: str, title: str) -> None:
    assert heading_title(text) == title


# ---------------------------------------------------------------------------
# Containers and Setext candidates
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "line",
    ["> # quoted", ">## quoted", "> > ### nested", "- # item", "* ## item", "1. # x",
     "2) ## x", "| # heading | cell |", "  > # indented quote"],
)  # fmt: skip
def test_container_heading_like(line: str) -> None:
    assert is_container_heading_like(line)


@pytest.mark.parametrize(
    "line",
    ["# real heading", "- item # not a heading", "> quote", "| a | b |", "plain",
     "-# x", "1.# x"],
)  # fmt: skip
def test_not_container_heading_like(line: str) -> None:
    assert not is_container_heading_like(line)


@pytest.mark.parametrize("line", ["===", "---", "   -----  ", "="])
def test_setext_underline_candidates(line: str) -> None:
    assert is_setext_underline(line)


@pytest.mark.parametrize("line", ["    ===", "= =", "-- -", "|---|", "***", "text"])
def test_not_setext_underlines(line: str) -> None:
    assert not is_setext_underline(line)


# ---------------------------------------------------------------------------
# Line splitting matches markdown_normalization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    ["", "a", "a\n", "a\nb", "a\r\nb\rc\n", "\n\n", "```\r\nx\r\n```\nq", "\r\r\n\n"],
)
def test_iter_lines_matches_protected_line_numbering(text: str) -> None:
    lines = list(iter_lines(text))
    # Each line maps back to the text; the endings tile the rest.
    rebuilt = "".join(text[start:next_start] for start, _, next_start in lines)
    assert rebuilt == text
    # Same numbering as protected_line_numbers: an unclosed fence (tildes,
    # never closed by the backticks in ``text``) protects every line.
    fenced = "~~~~~~~~~~\n" + text
    assert len(protected_line_numbers(fenced)) == len(list(iter_lines(fenced)))


# ---------------------------------------------------------------------------
# Bounded cost
# ---------------------------------------------------------------------------


@pytest.mark.timing
@pytest.mark.parametrize(
    "line",
    [
        "#" * 1_000_000,
        "# " + "#" * 1_000_000,
        "# " + "# " * 500_000,
        "# x" + " " * 1_000_000 + "#",
        "> " * 500_000 + "# x",
        "- " * 500_000 + "# x",
        "| # " * 250_000,
        "**" * 500_000,
        "=" * 1_000_000,
    ],
    ids=["hashes", "closing", "alternating", "spaces", "quotes", "lists", "table",
         "emphasis", "setext"],
)  # fmt: skip
def test_pathological_lines_are_linear(line: str) -> None:
    started = time.process_time()
    heading = parse_atx_heading(line)
    if heading is not None:
        heading_title(heading.text)
    is_container_heading_like(line)
    is_setext_underline(line)
    assert time.process_time() - started < 2.0
