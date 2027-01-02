"""Shared pytest fixtures.

PDF fixtures are generated synthetically at test time so the test suite never
depends on (or redistributes) real Army publications.
"""

import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType

import pytest

from backend.ingestion import ExtractionResult, extract_pdf
from backend.ingestion.pdf_extractor import ExtractorInfo, LayoutBox, PageText


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "timing: limits the CPU time of an algorithm (AFT-026). CPU time excludes "
        "waiting for a busy computer, so these tests say nothing about latency. "
        "CI runs them alone and without coverage, which slows Python down.",
    )


# Type of the factory returned by the ``make_pdf`` fixture.
PdfFactory = Callable[..., Path]

UNICODE_SAMPLE = "Café – “quoted” ±5° naïve Ελληνικά 中文"

# Shared synthetic document: a heading page, a blank page, and a list page.
SYNTHETIC_PAGES: list[str | None] = [
    f"<h1>Chapter One</h1><p>{UNICODE_SAMPLE}</p>",
    None,
    "<ul><li>Alpha step</li><li>Beta step</li></ul>",
]
SYNTHETIC_METADATA = {"title": "Synthetic Manual", "author": "Test Author"}
SYNTHETIC_TOC = [[1, "Chapter One", 1], [2, "Steps", 3]]


def write_pdf(
    path: Path,
    pages: Sequence[str | None],
    metadata: Mapping[str, str] | None = None,
    toc: Sequence[Sequence[object]] | None = None,
) -> Path:
    """Write a synthetic PDF.

    Each item in ``pages`` is HTML for one page. ``None`` produces a page with
    no text at all. ``insert_htmlbox`` is used instead of ``insert_text``
    because it embeds a font with full Unicode coverage. The base-14 fonts used
    by ``insert_text`` cannot represent characters such as curly quotes.
    """
    import pymupdf  # only here: the suite's PDF-free tests must collect without it

    with pymupdf.open() as doc:
        for html in pages:
            page = doc.new_page()
            if html is not None:
                page.insert_htmlbox(pymupdf.Rect(72, 72, 540, 720), html)
        if metadata:
            doc.set_metadata(dict(metadata))
        if toc:
            doc.set_toc([list(entry) for entry in toc])
        doc.save(path)
    return path


@pytest.fixture
def make_pdf(tmp_path: Path) -> PdfFactory:
    """Return a factory that writes a synthetic PDF into ``tmp_path``."""

    def _make_pdf(
        pages: Sequence[str | None],
        filename: str = "sample.pdf",
        metadata: Mapping[str, str] | None = None,
        toc: Sequence[Sequence[object]] | None = None,
    ) -> Path:
        return write_pdf(tmp_path / filename, pages, metadata, toc)

    return _make_pdf


@pytest.fixture(scope="session")
def synthetic_pdf(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The shared synthetic PDF, written once per test session."""
    path = tmp_path_factory.mktemp("synthetic") / "synthetic.pdf"
    return write_pdf(path, SYNTHETIC_PAGES, SYNTHETIC_METADATA, SYNTHETIC_TOC)


@pytest.fixture(scope="session")
def synthetic_result(synthetic_pdf: Path) -> ExtractionResult:
    """One extraction of the shared synthetic PDF.

    Extraction runs a layout model (about 0.5 s per page), so read-only tests
    share this immutable result instead of re-extracting.
    """
    return extract_pdf(synthetic_pdf)


def layout_page(page_number: int, *parts: tuple[str, str]) -> PageText:
    """Build a page whose layout boxes tile its Markdown, one per (class, text).

    For fast metadata tests that don't need a real PDF or the layout model.
    """
    markdown, boxes, position = "", [], 0
    for index, (category, text) in enumerate(parts):
        boxes.append(
            LayoutBox(
                index, category, (0.0, 0.0, 1.0, 1.0), position, position + len(text)
            )
        )
        markdown += text
        position += len(text)
    return PageText(page_number=page_number, markdown=markdown, page_boxes=tuple(boxes))


def make_extraction(
    pages: Sequence[PageText],
    filename: str = "sample.pdf",
    metadata: Mapping[str, str | None] | None = None,
) -> ExtractionResult:
    """Wrap synthetic pages in an ExtractionResult (pages renumbered 1..n)."""
    numbered = tuple(
        PageText(
            page_number=index + 1,
            markdown=page.markdown,
            toc_items=page.toc_items,
            page_boxes=page.page_boxes,
        )
        for index, page in enumerate(pages)
    )
    return ExtractionResult(
        filename=filename,
        total_pages=len(numbered),
        extractor=ExtractorInfo(name="pymupdf4llm", version="2.2", ocr_enabled=False),
        metadata=MappingProxyType(dict(metadata or {})),
        pages=numbered,
    )


@pytest.fixture(scope="session")
def sample_pdf() -> Path:
    """A real publication from ``AFT_SAMPLE_PDF``; skips the test if unset."""
    sample = os.environ.get("AFT_SAMPLE_PDF")
    if not sample or not Path(sample).is_file():
        pytest.skip("Set AFT_SAMPLE_PDF to a local PDF path to run this test.")
    return Path(sample)


@pytest.fixture(scope="session")
def sample_extraction(sample_pdf: Path) -> ExtractionResult:
    """One extraction of the real publication, shared by all integration tests.

    Extraction takes minutes for a full publication, so it runs once per session.
    """
    return extract_pdf(sample_pdf)
