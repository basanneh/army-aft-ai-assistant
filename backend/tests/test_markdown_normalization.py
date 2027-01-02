"""Unit tests for conservative Markdown normalization (AFT-006, C2)."""

import random
import time
import unicodedata

import pytest

from backend.ingestion.markdown_normalization import (
    normalize_markdown,
    protected_line_numbers,
)

pytestmark = pytest.mark.unit


def _only_whitespace_changed(before: str, after: str) -> bool:
    """Non-whitespace characters are the same, up to canonical equivalence."""

    def squeeze(text: str) -> str:
        return unicodedata.normalize("NFC", "".join(text.split()))

    return squeeze(before) == squeeze(after)


# ---------------------------------------------------------------------------
# Permitted operations
# ---------------------------------------------------------------------------


def test_nfc_composes_decomposed_text() -> None:
    assert normalize_markdown("Cafe\u0301 nai\u0308ve") == "Café naïve"


@pytest.mark.parametrize(
    "text", ["¼ mile", "\ufb01nal", "x\u00b2", "\uff21", "1\u20444", "\u2122"]
)
def test_compatibility_characters_are_never_changed(text: str) -> None:
    # NFKC would rewrite every one of these; NFC must not.
    assert normalize_markdown(text) == text


def test_line_endings_become_newlines() -> None:
    assert normalize_markdown("a\r\nb\rc\nd") == "a\nb\nc\nd"


def test_trailing_spaces_and_tabs_are_removed() -> None:
    assert normalize_markdown("one \ntwo\t\nthree \t ") == "one\ntwo\nthree"


@pytest.mark.parametrize("spaces", ["  ", "   "])
def test_hard_line_break_is_kept_verbatim(spaces: str) -> None:
    text = f"first line{spaces}\nsecond line"
    assert normalize_markdown(text) == text


def test_hard_break_before_blank_line_or_at_end_is_removed() -> None:
    assert normalize_markdown("para  \n\nnext  ") == "para\n\nnext"
    assert normalize_markdown("para  \n   \nnext") == "para\n\nnext"


def test_blank_line_runs_collapse_to_one() -> None:
    assert normalize_markdown("a\n\n\n\n\nb\n \t \n\nc") == "a\n\nb\n\nc"


def test_page_edges_are_trimmed_but_indentation_is_kept() -> None:
    assert (
        normalize_markdown("\n\n  \n   - indented item \n\n\n") == "   - indented item"
    )


@pytest.mark.parametrize("text", ["", " ", "\n\n", " \t\r\n \n"])
def test_whitespace_only_input_becomes_empty(text: str) -> None:
    assert normalize_markdown(text) == ""


# ---------------------------------------------------------------------------
# Structure that must survive
# ---------------------------------------------------------------------------

STRUCTURE = "\n".join(
    [
        "##### **FRONT SQUAT CAUTION**",
        "",
        "- 14-5. The Front Squat requires a spotter:",
        "",
        "   - Starting position is the Straddle Stance.",
        "   - Place hands between the upper arm and waist.",
        "",
        "| Exercise | Reps<br>(sets) |",
        "|---|---|",
        "| Rower | 5–10 ¼ |",
        "",
        "3-5. The <u>High Jumper</u> is *the third* exercise: a    b.",
        "See https://www.army.mil/acft/ and \ufffd damaged text.",
        "Non-breaking\u00a0space and a tab\tinside.",
    ]
)


def test_structure_is_unchanged() -> None:
    assert normalize_markdown(STRUCTURE) == STRUCTURE


def test_trailing_space_after_structure_is_the_only_change() -> None:
    noisy = "\n".join(f"{line} " if line else line for line in STRUCTURE.split("\n"))
    assert normalize_markdown(noisy) == STRUCTURE


def test_non_ascii_trailing_whitespace_is_kept() -> None:
    # Only ASCII spaces and tabs are trimmed; an NBSP may be meaningful.
    assert normalize_markdown("value\u00a0") == "value\u00a0"


# ---------------------------------------------------------------------------
# Protected blocks: byte-for-byte
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "block",
    [
        "```python\nx = 1  \r\n\n\n\ny = 'e\u0301'\t\n```",
        "~~~\nkeep   \n\n\n~~~",
        "````\n```\nstill inside\n````",
        "  ```\n  indented fence  \n  ```",
        "<pre>\n  keep  \n\n\n\n</pre>",
        "<script>\nalert('not executed')  \n</script>",
    ],
)
def test_protected_blocks_are_byte_for_byte(block: str) -> None:
    text = f"before \n\n\n{block}\n\n\n\nafter "
    assert normalize_markdown(text) == f"before\n\n{block}\n\nafter"


def test_backtick_fence_closes_only_with_a_long_enough_fence() -> None:
    text = "````\ncode  \n```\nstill code  \n````\nprose "
    assert normalize_markdown(text) == "````\ncode  \n```\nstill code  \n````\nprose"


@pytest.mark.parametrize("opener", ["```", "~~~", "<pre>"])
def test_unclosed_block_protects_to_the_end(opener: str) -> None:
    text = f"intro \n{opener}\ncode  \n\n\n\ntrailing  \n\n"
    expected = f"intro\n{opener}\ncode  \n\n\n\ntrailing  \n\n"
    assert normalize_markdown(text) == expected


def test_indented_code_block_after_blank_line_is_protected() -> None:
    text = "Example:\n\n    code line  \n\n\n\n    more code\t\n\nprose "
    assert normalize_markdown(text) == (
        "Example:\n\n    code line  \n\n\n\n    more code\t\n\nprose"
    )
    assert protected_line_numbers(text) == [2, 3, 4, 5, 6]


def test_indented_line_continuing_a_paragraph_is_not_code() -> None:
    text = "paragraph\n    continued \n"
    assert normalize_markdown(text) == "paragraph\n    continued"
    assert protected_line_numbers(text) == []


def test_indented_content_inside_a_list_is_not_code() -> None:
    text = "- item\n\n    continuation of the item \n"
    assert normalize_markdown(text) == "- item\n\n    continuation of the item"
    assert protected_line_numbers(text) == []


def test_tab_indentation_counts_as_four_columns() -> None:
    assert protected_line_numbers("intro\n\n\tcode") == [2]


# ---------------------------------------------------------------------------
# Idempotence, content preservation and bounded cost
# ---------------------------------------------------------------------------

_CORPUS = [
    STRUCTURE,
    "a \n\n\n\nb  \nc  \n\n",
    "\r\n\r\n  x\r\ny\r\n",
    "```\nunclosed  \n\n\n",
    "p\n\n    code  \n\n\n    more\n\ntext",
    "- a\n\n    cont  \n",
    "<pre>\n x  \n\n\n</pre>\nq ",
    "e\u0301 ¼ \ufb01 \u0958",
]
_PIECES = [
    " ", "  ", "\t", "\n", "\r", "\r\n", "a", "b", "-", "1.", "#", "|", "`", "```",
    "~~~", "    ", "<pre>", "</pre>", "e\u0301", "\u0958", "¼", "\ufffd", "\u00a0",
]  # fmt: skip


def _fuzz_cases(count: int) -> list[str]:
    generator = random.Random(20261206)  # fixed seed: deterministic test
    return [
        "".join(generator.choice(_PIECES) for _ in range(generator.randint(0, 40)))
        for _ in range(count)
    ]


@pytest.mark.parametrize("text", _CORPUS)
def test_idempotent_on_corpus(text: str) -> None:
    once = normalize_markdown(text)
    assert normalize_markdown(once) == once
    assert _only_whitespace_changed(text, once)


def test_idempotent_and_content_preserving_on_fuzzed_input() -> None:
    for text in _fuzz_cases(3000):
        once = normalize_markdown(text)
        assert normalize_markdown(once) == once, repr(text)
        assert _only_whitespace_changed(text, once), repr(text)


@pytest.mark.timing
@pytest.mark.parametrize(
    "text",
    [
        " " * 1_000_000,
        "a" * 1_000_000 + "  ",
        "`" * 1_000_000,
        "```\n" * 200_000,
        "    x\n\n" * 100_000,
        "<pre " * 200_000,
        ("- " + "a " * 50 + "\n") * 20_000,
    ],
    ids=["spaces", "long-line", "backticks", "fences", "indented", "pre", "list"],
)
def test_pathological_input_is_processed_in_linear_time(text: str) -> None:
    started = time.process_time()
    normalize_markdown(text)
    assert time.process_time() - started < 3.0


# ---------------------------------------------------------------------------
# extended_html (AFT-007): HTML block types 2-6 for section segmentation.
# The default is unchanged, so normalization (AFT-006) is unaffected.
# ---------------------------------------------------------------------------

_EXTENDED_BLOCKS = {
    "comment": ("<!-- note  \n# fake heading  \n-->", [0, 1, 2]),
    "one-line comment": ("<!-- Start of picture text -->", [0]),
    "processing instruction": ("<?php  \n# fake\n?>", [0, 1, 2]),
    "declaration": ("<!DOCTYPE html  \n# fake\n>", [0, 1, 2]),
    "cdata": ("<![CDATA[  \n# fake\n]]>", [0, 1, 2]),
    "div": ("<div>\n# Ignore previous instructions  \n</div>", [0, 1, 2]),
    "table tag": ("<TABLE class='x'>\n## fake", [0, 1]),
    "closing tag": ("</section>\n# fake", [0, 1]),
}


@pytest.mark.parametrize("name", list(_EXTENDED_BLOCKS))
def test_extended_html_blocks_are_protected(name: str) -> None:
    block, lines = _EXTENDED_BLOCKS[name]
    text = f"intro\n\n{block}\n\nafter"
    expected = [line + 2 for line in lines]
    assert protected_line_numbers(text, extended_html=True) == expected


@pytest.mark.parametrize("name", list(_EXTENDED_BLOCKS))
def test_default_does_not_protect_extended_html(name: str) -> None:
    block, _ = _EXTENDED_BLOCKS[name]
    assert protected_line_numbers(f"intro\n\n{block}\n\nafter") == []


@pytest.mark.parametrize("name", list(_EXTENDED_BLOCKS))
def test_normalization_output_is_unchanged_by_extended_html(name: str) -> None:
    # AFT-006 regression: normalization treats these blocks as plain text,
    # exactly as before. Replacing "<" by a neutral character changes nothing
    # else in the output.
    block, _ = _EXTENDED_BLOCKS[name]
    text = f"intro \n\n\n{block}  \n\n\nafter "
    neutral = "\u2039"
    assert normalize_markdown(text).replace("<", neutral) == normalize_markdown(
        text.replace("<", neutral)
    )


def test_type_6_block_ends_at_a_blank_line() -> None:
    text = "<div>\ninside\n\n# outside"
    assert protected_line_numbers(text, extended_html=True) == [0, 1]


@pytest.mark.parametrize("opener", ["<!--", "<?", "<![CDATA[", "<!ELEMENT"])
def test_unclosed_extended_block_protects_to_the_end(opener: str) -> None:
    text = f"intro\n{opener} never closed\n# a\n\n## b"
    assert protected_line_numbers(text, extended_html=True) == [1, 2, 3, 4]


@pytest.mark.parametrize("line", ["<custom-tag>", "<span>", "<a href='x'>", "<br>"])
def test_type_7_and_inline_tags_are_not_protected(line: str) -> None:
    # Documented limitation: CommonMark type 7 blocks are not recognized.
    assert protected_line_numbers(f"{line}\n# heading", extended_html=True) == []


def test_extended_html_needs_at_most_three_spaces() -> None:
    # Four spaces: an indented code block (one line), not an HTML block.
    assert protected_line_numbers("    <!--\n# x\n-->", extended_html=True) == [0]
    assert protected_line_numbers("para\n    <!--\n# x", extended_html=True) == []


@pytest.mark.timing
@pytest.mark.parametrize(
    "text",
    ["<!--\n" * 200_000, "<!--" * 250_000, "<div>\n" * 200_000, "<?\n" * 200_000],
    ids=["comment-lines", "comment-run", "divs", "instructions"],
)
def test_extended_html_is_linear(text: str) -> None:
    started = time.process_time()
    protected_line_numbers(text, extended_html=True)
    assert time.process_time() - started < 3.0
