"""Tests for backend.ingestion.pdf_extractor."""

import json
import logging
import os
from pathlib import Path

import pymupdf
import pytest

from backend.ingestion import (
    ExtractionResult,
    InvalidPDFError,
    PageText,
    PDFExtractionError,
    PDFNotFoundError,
    extract_pdf,
    save_extraction_json,
)
from backend.ingestion.__main__ import main

UNICODE_SAMPLE = "Café – “quoted” ±5° naïve Ελληνικά 中文"


# ---------------------------------------------------------------------------
# Successful extraction
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_extracts_text_from_single_page_pdf(make_pdf) -> None:
    pdf = make_pdf(["Hello AFT"], filename="single.pdf")

    result = extract_pdf(pdf)

    assert isinstance(result, ExtractionResult)
    assert result.filename == "single.pdf"
    assert result.total_pages == 1
    assert len(result.pages) == 1
    assert "Hello AFT" in result.pages[0].text


@pytest.mark.unit
def test_accepts_string_path(make_pdf) -> None:
    pdf = make_pdf(["Hello"])

    result = extract_pdf(str(pdf))

    assert result.total_pages == 1


@pytest.mark.unit
def test_multiple_pages_preserve_order(make_pdf) -> None:
    pdf = make_pdf(["Page A", "Page B", "Page C"])

    result = extract_pdf(pdf)

    assert result.total_pages == 3
    assert [p.text.strip() for p in result.pages] == ["Page A", "Page B", "Page C"]


@pytest.mark.unit
def test_page_numbers_are_one_based_and_sequential(make_pdf) -> None:
    pdf = make_pdf([f"Page {i}" for i in range(5)])

    result = extract_pdf(pdf)

    assert result.pages[0].page_number == 1
    assert [p.page_number for p in result.pages] == [1, 2, 3, 4, 5]


@pytest.mark.unit
def test_unicode_text_is_preserved(make_pdf) -> None:
    pdf = make_pdf([UNICODE_SAMPLE])

    result = extract_pdf(pdf)

    assert result.pages[0].text.strip() == UNICODE_SAMPLE


# ---------------------------------------------------------------------------
# Blank pages
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_blank_page_is_kept_and_reported(make_pdf, caplog) -> None:
    pdf = make_pdf(["First", None, "Third"])

    with caplog.at_level(logging.WARNING, logger="backend.ingestion.pdf_extractor"):
        result = extract_pdf(pdf)

    assert result.total_pages == 3
    assert [p.page_number for p in result.pages] == [1, 2, 3]
    assert result.pages[1].is_blank
    assert not result.pages[0].is_blank
    assert result.blank_page_numbers == [2]
    assert any("no extractable text" in r.message for r in caplog.records)


@pytest.mark.unit
def test_whitespace_only_text_counts_as_blank() -> None:
    # Mirrors the real ATP 7-22.02 page 263, which yields only spaces/newlines.
    assert PageText(page_number=1, text=" \n \n").is_blank
    assert PageText(page_number=1, text="").is_blank
    assert not PageText(page_number=1, text=" x ").is_blank


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_missing_file_raises_not_found(tmp_path: Path) -> None:
    missing = tmp_path / "does-not-exist.pdf"

    with pytest.raises(PDFNotFoundError) as exc_info:
        extract_pdf(missing)

    # Callers can also catch it as the built-in exception or our base class.
    assert isinstance(exc_info.value, FileNotFoundError)
    assert isinstance(exc_info.value, PDFExtractionError)


@pytest.mark.unit
def test_directory_path_raises_not_found(tmp_path: Path) -> None:
    with pytest.raises(PDFNotFoundError):
        extract_pdf(tmp_path)


def _truncated_pdf_bytes() -> bytes:
    with pymupdf.open() as doc:
        doc.new_page()
        data = doc.tobytes()
    return data[: len(data) // 2]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("filename", "content"),
    [
        ("corrupted.pdf", b"this is not a pdf"),
        ("empty.pdf", b""),
        ("truncated.pdf", _truncated_pdf_bytes()),
        ("notes.txt", b"plain text that PyMuPDF would otherwise open"),
    ],
    ids=["garbage-bytes", "empty-file", "truncated", "non-pdf-text-file"],
)
def test_invalid_pdf_raises_invalid_pdf_error(
    tmp_path: Path, filename: str, content: bytes
) -> None:
    path = tmp_path / filename
    path.write_bytes(content)

    with pytest.raises(InvalidPDFError) as exc_info:
        extract_pdf(path)

    # The original PyMuPDF exception is chained for debugging.
    assert exc_info.value.__cause__ is not None


@pytest.mark.unit
def test_encrypted_pdf_raises_invalid_pdf_error(tmp_path: Path) -> None:
    path = tmp_path / "encrypted.pdf"
    with pymupdf.open() as doc:
        doc.new_page()
        doc.save(
            path,
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            user_pw="secret",
            owner_pw="owner-secret",
        )

    with pytest.raises(InvalidPDFError, match="encrypted"):
        extract_pdf(path)


@pytest.mark.unit
def test_file_removed_before_open_raises_not_found(make_pdf, monkeypatch) -> None:
    pdf = make_pdf(["Hello"])

    def fake_open(*args, **kwargs):
        raise pymupdf.FileNotFoundError("no such file")

    monkeypatch.setattr(pymupdf, "open", fake_open)

    with pytest.raises(PDFNotFoundError):
        extract_pdf(pdf)


@pytest.mark.unit
@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("simulated pymupdf failure"),
        # Low-level MuPDF errors derive from Exception, not RuntimeError.
        pymupdf.mupdf.FzErrorFormat("simulated damaged content stream"),
    ],
    ids=["runtime-error", "fz-error-format"],
)
def test_page_text_failure_fails_whole_document(
    make_pdf, monkeypatch, error: Exception
) -> None:
    pdf = make_pdf(["Page 1", "Page 2"])

    def broken_get_text(self, *args, **kwargs):
        raise error

    monkeypatch.setattr(pymupdf.Page, "get_text", broken_get_text)

    with pytest.raises(InvalidPDFError, match="page 1") as exc_info:
        extract_pdf(pdf)
    assert exc_info.value.__cause__ is error


@pytest.mark.unit
def test_page_load_failure_fails_whole_document(make_pdf, monkeypatch) -> None:
    pdf = make_pdf(["Page 1", "Page 2"])
    real_load_page = pymupdf.Document.load_page

    def broken_load_page(self, index, *args, **kwargs):
        if index == 1:  # simulate a broken page tree at the second page
            raise pymupdf.mupdf.FzErrorFormat("simulated broken page object")
        return real_load_page(self, index, *args, **kwargs)

    monkeypatch.setattr(pymupdf.Document, "load_page", broken_load_page)

    with pytest.raises(InvalidPDFError, match="page 2"):
        extract_pdf(pdf)


@pytest.mark.unit
@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0,
    reason="Needs POSIX permissions and a non-root user.",
)
def test_unreadable_file_is_not_reported_as_corrupted(make_pdf) -> None:
    pdf = make_pdf(["Secret"])
    pdf.chmod(0o000)
    try:
        with pytest.raises(PDFExtractionError, match="not readable") as exc_info:
            extract_pdf(pdf)
        assert not isinstance(exc_info.value, InvalidPDFError)
    finally:
        pdf.chmod(0o644)


@pytest.mark.unit
def test_failures_are_logged(tmp_path: Path, caplog) -> None:
    with (
        caplog.at_level(logging.ERROR, logger="backend.ingestion.pdf_extractor"),
        pytest.raises(PDFNotFoundError),
    ):
        extract_pdf(tmp_path / "missing.pdf")

    assert any(r.levelno == logging.ERROR for r in caplog.records)


# ---------------------------------------------------------------------------
# JSON export
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_save_json_matches_expected_structure(make_pdf, tmp_path: Path) -> None:
    result = extract_pdf(make_pdf(["One", None], filename="doc.pdf"))
    output = tmp_path / "nested" / "dir" / "doc.json"

    written = save_extraction_json(result, output)

    assert written == output
    data = json.loads(output.read_text(encoding="utf-8"))
    assert set(data) == {"filename", "total_pages", "pages"}
    assert data["filename"] == "doc.pdf"
    assert data["total_pages"] == 2
    assert all(set(page) == {"page_number", "text"} for page in data["pages"])
    assert [page["page_number"] for page in data["pages"]] == [1, 2]
    assert data == result.to_dict()


@pytest.mark.unit
def test_save_json_preserves_unicode(make_pdf, tmp_path: Path) -> None:
    result = extract_pdf(make_pdf([UNICODE_SAMPLE]))
    output = tmp_path / "unicode.json"

    save_extraction_json(result, output)

    raw = output.read_text(encoding="utf-8")
    assert "Café" in raw  # stored as real characters, not é escapes
    assert json.loads(raw)["pages"][0]["text"].strip() == UNICODE_SAMPLE


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_cli_writes_json_and_returns_zero(make_pdf, tmp_path: Path) -> None:
    pdf = make_pdf(["CLI page"])
    output = tmp_path / "out.json"

    exit_code = main([str(pdf), "--output", str(output)])

    assert exit_code == 0
    assert json.loads(output.read_text(encoding="utf-8"))["total_pages"] == 1


@pytest.mark.unit
def test_cli_returns_one_for_missing_input(tmp_path: Path, caplog) -> None:
    output = tmp_path / "out.json"

    exit_code = main([str(tmp_path / "missing.pdf"), "--output", str(output)])

    assert exit_code == 1
    assert not output.exists()
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1  # reported once, not duplicated


@pytest.mark.unit
def test_cli_returns_one_when_output_unwritable(make_pdf, tmp_path: Path) -> None:
    pdf = make_pdf(["Page"])
    output_is_a_directory = tmp_path / "existing-dir"
    output_is_a_directory.mkdir()

    exit_code = main([str(pdf), "--output", str(output_is_a_directory)])

    assert exit_code == 1


@pytest.mark.unit
def test_failed_save_leaves_no_partial_file(
    make_pdf, tmp_path: Path, monkeypatch
) -> None:
    result = extract_pdf(make_pdf(["Page"]))
    output = tmp_path / "out.json"
    output.write_text("previous good content", encoding="utf-8")

    def failing_replace(self, target):
        raise OSError("simulated disk failure")

    monkeypatch.setattr(Path, "replace", failing_replace)

    with pytest.raises(OSError):
        save_extraction_json(result, output)

    assert output.read_text(encoding="utf-8") == "previous good content"
    assert list(tmp_path.glob(".*.tmp")) == []


# ---------------------------------------------------------------------------
# Integration: real publication (opt-in via environment variable)
# ---------------------------------------------------------------------------


# Page counts verified for specific publications. Used only by the
# publication-specific test below. The extractor itself assumes no page count.
KNOWN_PUBLICATION_PAGE_COUNTS = {
    "ATP 7-22.02.pdf": 264,
}


@pytest.mark.integration
def test_real_publication_extracts_every_page() -> None:
    sample = os.environ.get("AFT_SAMPLE_PDF")
    if not sample or not Path(sample).is_file():
        pytest.skip("Set AFT_SAMPLE_PDF to a local PDF path to run this test.")

    result = extract_pdf(sample)

    assert result.total_pages > 0
    assert len(result.pages) == result.total_pages
    assert [p.page_number for p in result.pages] == list(
        range(1, result.total_pages + 1)
    )


@pytest.mark.integration
def test_known_publication_has_expected_page_count() -> None:
    sample = os.environ.get("AFT_SAMPLE_PDF")
    if not sample or not Path(sample).is_file():
        pytest.skip("Set AFT_SAMPLE_PDF to a local PDF path to run this test.")
    expected = KNOWN_PUBLICATION_PAGE_COUNTS.get(Path(sample).name)
    if expected is None:
        pytest.skip(f"No known page count for {Path(sample).name}.")

    result = extract_pdf(sample)

    assert result.total_pages == expected
    assert len(result.pages) == expected
    assert result.pages[-1].page_number == expected
