"""Shared pytest fixtures.

PDF fixtures are generated synthetically at test time so the test suite never
depends on (or redistributes) real Army publications.
"""

from collections.abc import Callable
from pathlib import Path

import pymupdf
import pytest

# Type of the factory returned by the ``make_pdf`` fixture.
PdfFactory = Callable[..., Path]


@pytest.fixture
def make_pdf(tmp_path: Path) -> PdfFactory:
    """Return a factory that writes a synthetic PDF and returns its path.

    Each item in ``pages`` becomes one page. ``None`` produces a page with no
    text at all. ``insert_htmlbox`` is used instead of ``insert_text`` because
    it embeds a font with full Unicode coverage. The base-14 fonts used by
    ``insert_text`` cannot represent characters such as curly quotes.
    """

    def _make_pdf(pages: list[str | None], filename: str = "sample.pdf") -> Path:
        path = tmp_path / filename
        with pymupdf.open() as doc:
            for text in pages:
                page = doc.new_page()
                if text is not None:
                    page.insert_htmlbox(pymupdf.Rect(72, 72, 540, 720), text)
            doc.save(path)
        return path

    return _make_pdf
