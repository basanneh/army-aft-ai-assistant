"""Unit tests for backend.ingestion.pdf_extractor (synthetic PDFs only).

Real-publication tests live in ``test_pdf_extractor_integration.py``.
"""

import json
import logging
import os
import re
from pathlib import Path
from typing import Any

import pymupdf
import pymupdf4llm
import pytest
from conftest import SYNTHETIC_METADATA, UNICODE_SAMPLE

from backend.ingestion import (
    SCHEMA_VERSION,
    ExtractionResult,
    InvalidExtractionFileError,
    InvalidPDFError,
    PageText,
    PDFExtractionError,
    PDFNotFoundError,
    TocItem,
    enrich,
    extract_pdf,
    load_extraction_json,
    save_extraction_json,
    write_json_atomic,
)
from backend.ingestion.__main__ import main

LOGGER = "backend.ingestion.pdf_extractor"


def _fake_chunks(page_count: int) -> list[dict[str, Any]]:
    """Minimal, contract-valid PyMuPDF4LLM page_chunks output."""
    return [
        {
            "metadata": {"page_number": number},
            "toc_items": [],
            "page_boxes": [
                {"index": 0, "class": "text", "bbox": (0, 0, 10, 10), "pos": (0, 6)}
            ],
            "text": f"Page {number}",
        }
        for number in range(1, page_count + 1)
    ]


# ---------------------------------------------------------------------------
# Pages: count, order, numbering, content
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_extracts_every_page_in_order(synthetic_result: ExtractionResult) -> None:
    result = synthetic_result

    assert isinstance(result, ExtractionResult)
    assert result.filename == "synthetic.pdf"
    assert result.total_pages == 3
    assert len(result.pages) == 3
    assert "Chapter One" in result.pages[0].markdown
    assert result.pages[1].markdown == ""
    assert "Alpha step" in result.pages[2].markdown


@pytest.mark.unit
def test_page_numbers_are_one_based_and_sequential(
    synthetic_result: ExtractionResult,
) -> None:
    assert [p.page_number for p in synthetic_result.pages] == [1, 2, 3]


@pytest.mark.unit
def test_content_order_within_page_is_preserved(
    synthetic_result: ExtractionResult,
) -> None:
    markdown = synthetic_result.pages[2].markdown

    assert markdown.index("Alpha step") < markdown.index("Beta step")


@pytest.mark.unit
def test_accepts_string_path(make_pdf) -> None:
    result = extract_pdf(str(make_pdf(["Hello"])))

    assert result.total_pages == 1


@pytest.mark.unit
def test_unicode_text_is_preserved(synthetic_result: ExtractionResult) -> None:
    assert UNICODE_SAMPLE in synthetic_result.pages[0].markdown


# ---------------------------------------------------------------------------
# Blank pages
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_blank_page_is_kept_and_reported(make_pdf, caplog) -> None:
    pdf = make_pdf(["First", None, "Third"])

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        result = extract_pdf(pdf)

    blank = result.pages[1]
    assert [p.page_number for p in result.pages] == [1, 2, 3]
    assert blank.is_blank
    assert blank.markdown == ""
    assert blank.page_boxes == ()
    assert not result.pages[0].is_blank
    assert result.blank_page_numbers == [2]
    assert any("no extractable text" in r.message for r in caplog.records)


@pytest.mark.unit
def test_whitespace_only_markdown_counts_as_blank() -> None:
    assert PageText(page_number=1, markdown=" \n \n").is_blank
    assert PageText(page_number=1, markdown="").is_blank
    assert not PageText(page_number=1, markdown=" x ").is_blank


# ---------------------------------------------------------------------------
# Metadata, TOC, provenance
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_embedded_metadata_is_preserved(synthetic_result: ExtractionResult) -> None:
    metadata = synthetic_result.metadata

    assert metadata["title"] == SYNTHETIC_METADATA["title"]
    assert metadata["author"] == SYNTHETIC_METADATA["author"]
    assert "format" in metadata


@pytest.mark.unit
def test_metadata_excludes_local_file_path(
    synthetic_result: ExtractionResult,
) -> None:
    # PyMuPDF4LLM's per-page metadata includes the absolute path; ours must not.
    assert "file_path" not in synthetic_result.metadata
    assert str(Path.home()) not in json.dumps(synthetic_result.to_dict())


@pytest.mark.unit
def test_metadata_is_read_only(synthetic_result: ExtractionResult) -> None:
    with pytest.raises(TypeError):
        synthetic_result.metadata["title"] = "changed"  # type: ignore[index]


@pytest.mark.unit
def test_toc_items_are_attached_to_their_target_pages(
    synthetic_result: ExtractionResult,
) -> None:
    pages = synthetic_result.pages

    assert pages[0].toc_items == (TocItem(level=1, title="Chapter One", page_number=1),)
    assert pages[1].toc_items == ()
    assert pages[2].toc_items == (TocItem(level=2, title="Steps", page_number=3),)


@pytest.mark.unit
def test_extractor_provenance_is_recorded(synthetic_result: ExtractionResult) -> None:
    extractor = synthetic_result.extractor

    assert extractor.name == "pymupdf4llm"
    assert extractor.version == pymupdf4llm.__version__
    assert extractor.ocr_enabled is False


# ---------------------------------------------------------------------------
# Layout boxes and Markdown offsets
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_box_offsets_are_valid_and_tile_the_markdown(
    synthetic_result: ExtractionResult,
) -> None:
    for page in synthetic_result.pages:
        boxes = page.page_boxes
        if not boxes:
            assert page.is_blank
            continue
        assert [b.index for b in boxes] == list(range(len(boxes)))
        assert boxes[0].start == 0
        assert boxes[-1].end == len(page.markdown)
        for box, following in zip(boxes, boxes[1:], strict=False):
            assert 0 <= box.start <= box.end <= len(page.markdown)
            assert box.end == following.start  # ordered, contiguous, no overlap


@pytest.mark.unit
def test_box_text_returns_the_covered_markdown(
    synthetic_result: ExtractionResult,
) -> None:
    page = synthetic_result.pages[0]

    for box in page.page_boxes:
        assert page.box_text(box) == page.markdown[box.start : box.end]
    assert any("Chapter One" in page.box_text(box) for box in page.page_boxes)
    assert "".join(page.box_text(b) for b in page.page_boxes) == page.markdown


@pytest.mark.unit
def test_boxes_have_bbox_and_predicted_class(
    synthetic_result: ExtractionResult,
) -> None:
    for page in synthetic_result.pages:
        for box in page.page_boxes:
            assert isinstance(box.category, str) and box.category
            x0, y0, x1, y1 = box.bbox
            assert x0 <= x1 and y0 <= y1


# ---------------------------------------------------------------------------
# Single extraction pass and extractor options
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_to_markdown_is_called_once_with_expected_options(
    make_pdf, monkeypatch
) -> None:
    pdf = make_pdf(["One", "Two"])
    calls: list[dict[str, Any]] = []
    real_to_markdown = pymupdf4llm.to_markdown

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return real_to_markdown(*args, **kwargs)

    monkeypatch.setattr(pymupdf4llm, "to_markdown", spy)

    extract_pdf(pdf)

    assert len(calls) == 1
    # PyMuPDF4LLM silently ignores unknown keyword arguments, so pin them.
    assert calls[0] == {
        "page_chunks": True,
        "use_ocr": False,
        "show_progress": False,
        "header": True,
        "footer": True,
        "write_images": False,
        "embed_images": False,
    }


@pytest.mark.unit
def test_no_redundant_native_text_extraction(make_pdf, monkeypatch) -> None:
    # With the extractor replaced by a fake, any native get_text() call can only
    # come from our own code. (PyMuPDF4LLM's internals are not asserted on.)
    pdf = make_pdf(["One", "Two"])
    monkeypatch.setattr(pymupdf4llm, "to_markdown", lambda doc, **_: _fake_chunks(2))
    get_text_calls = []
    real_get_text = pymupdf.Page.get_text

    def get_text_spy(self, *args, **kwargs):
        get_text_calls.append(args)
        return real_get_text(self, *args, **kwargs)

    monkeypatch.setattr(pymupdf.Page, "get_text", get_text_spy)

    result = extract_pdf(pdf)

    assert get_text_calls == []
    assert [p.markdown for p in result.pages] == ["Page 1", "Page 2"]


# ---------------------------------------------------------------------------
# Error handling: invalid input -> InvalidPDFError
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_missing_file_raises_not_found(tmp_path: Path) -> None:
    with pytest.raises(PDFNotFoundError) as exc_info:
        extract_pdf(tmp_path / "does-not-exist.pdf")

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
        caplog.at_level(logging.ERROR, logger=LOGGER),
        pytest.raises(PDFNotFoundError),
    ):
        extract_pdf(tmp_path / "missing.pdf")

    assert any(r.levelno == logging.ERROR for r in caplog.records)


# ---------------------------------------------------------------------------
# Error handling: engine failure / unexpected output -> PDFExtractionError
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_engine_failure_raises_extraction_error(make_pdf, monkeypatch, caplog) -> None:
    pdf = make_pdf(["Page 1"])
    failure = RuntimeError("simulated layout model failure")

    def broken_to_markdown(*args, **kwargs):
        raise failure

    monkeypatch.setattr(pymupdf4llm, "to_markdown", broken_to_markdown)

    with (
        caplog.at_level(logging.ERROR, logger=LOGGER),
        pytest.raises(PDFExtractionError, match="engine failed") as exc_info,
    ):
        extract_pdf(pdf)

    # A valid PDF whose extraction failed is not an "invalid PDF".
    assert not isinstance(exc_info.value, InvalidPDFError)
    assert exc_info.value.__cause__ is failure
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert errors and errors[0].exc_info is not None  # traceback is logged


def _wrong_count(chunks: list[dict[str, Any]]) -> Any:
    return chunks[:1]


def _wrong_page_number(chunks: list[dict[str, Any]]) -> Any:
    chunks[1]["metadata"]["page_number"] = 5
    return chunks


def _swapped_order(chunks: list[dict[str, Any]]) -> Any:
    return [chunks[1], chunks[0]]


def _offset_out_of_range(chunks: list[dict[str, Any]]) -> Any:
    chunks[0]["page_boxes"][0]["pos"] = (0, 999)
    return chunks


def _missing_key(chunks: list[dict[str, Any]]) -> Any:
    del chunks[0]["page_boxes"]
    return chunks


def _text_not_a_string(chunks: list[dict[str, Any]]) -> Any:
    chunks[0]["text"] = None
    return chunks


def _box_index_not_int(chunks: list[dict[str, Any]]) -> Any:
    chunks[0]["page_boxes"][0]["index"] = True
    return chunks


def _not_a_list(chunks: list[dict[str, Any]]) -> Any:
    return "# whole document as one string"


@pytest.mark.unit
@pytest.mark.parametrize(
    "corrupt",
    [
        _wrong_count,
        _wrong_page_number,
        _swapped_order,
        _offset_out_of_range,
        _missing_key,
        _text_not_a_string,
        _box_index_not_int,
        _not_a_list,
    ],
    ids=lambda f: f.__name__.lstrip("_"),
)
def test_unexpected_extractor_output_raises_extraction_error(
    make_pdf, monkeypatch, corrupt
) -> None:
    pdf = make_pdf(["One", "Two"])
    monkeypatch.setattr(
        pymupdf4llm, "to_markdown", lambda doc, **_: corrupt(_fake_chunks(2))
    )

    with pytest.raises(PDFExtractionError, match="Unexpected extractor output") as e:
        extract_pdf(pdf)

    assert not isinstance(e.value, InvalidPDFError)
    assert e.value.__cause__ is not None


# ---------------------------------------------------------------------------
# JSON export
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_save_json_matches_expected_structure(
    synthetic_result: ExtractionResult, tmp_path: Path
) -> None:
    output = tmp_path / "nested" / "dir" / "doc.json"

    written = save_extraction_json(synthetic_result, output)

    assert written == output
    data = json.loads(output.read_text(encoding="utf-8"))
    assert data == synthetic_result.to_dict()
    assert set(data) == {
        "schema_version",
        "filename",
        "total_pages",
        "extractor",
        "metadata",
        "pages",
    }
    assert data["schema_version"] == SCHEMA_VERSION == "2.0"
    assert data["total_pages"] == 3
    assert set(data["extractor"]) == {"name", "version", "ocr_enabled"}
    assert data["metadata"]["title"] == SYNTHETIC_METADATA["title"]
    assert [page["page_number"] for page in data["pages"]] == [1, 2, 3]
    for page in data["pages"]:
        # Breaking change from schema 1: "text" was renamed to "markdown".
        assert set(page) == {"page_number", "markdown", "toc_items", "page_boxes"}


@pytest.mark.unit
def test_layout_boxes_and_toc_serialize_to_json(
    synthetic_result: ExtractionResult, tmp_path: Path
) -> None:
    output = save_extraction_json(synthetic_result, tmp_path / "doc.json")

    page = json.loads(output.read_text(encoding="utf-8"))["pages"][0]

    assert page["toc_items"] == [{"level": 1, "title": "Chapter One", "page_number": 1}]
    assert page["page_boxes"]
    for box in page["page_boxes"]:
        assert set(box) == {"index", "class", "bbox", "pos"}
        assert len(box["bbox"]) == 4
        assert all(isinstance(v, float) for v in box["bbox"])
        start, end = box["pos"]
        assert isinstance(start, int) and isinstance(end, int)
        assert page["markdown"][start:end]  # offsets still index the JSON text


@pytest.mark.unit
def test_save_json_preserves_unicode(
    synthetic_result: ExtractionResult, tmp_path: Path
) -> None:
    output = save_extraction_json(synthetic_result, tmp_path / "unicode.json")

    raw = output.read_text(encoding="utf-8")
    assert "Café" in raw  # stored as real characters, not é escapes
    assert UNICODE_SAMPLE in json.loads(raw)["pages"][0]["markdown"]


@pytest.mark.unit
def test_failed_save_leaves_no_partial_file(
    synthetic_result: ExtractionResult, tmp_path: Path, monkeypatch
) -> None:
    output = tmp_path / "out.json"
    output.write_text("previous good content", encoding="utf-8")

    def failing_replace(self, target):
        raise OSError("simulated disk failure")

    monkeypatch.setattr(Path, "replace", failing_replace)

    with pytest.raises(OSError):
        save_extraction_json(synthetic_result, output)

    assert output.read_text(encoding="utf-8") == "previous good content"
    assert list(tmp_path.glob(".*.tmp")) == []


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_cli_writes_json_and_returns_zero(make_pdf, tmp_path: Path) -> None:
    pdf = make_pdf(["CLI page"])
    output = tmp_path / "out.json"

    exit_code = main([str(pdf), "--output", str(output)])

    assert exit_code == 0
    data = json.loads(output.read_text(encoding="utf-8"))
    assert data["total_pages"] == 1
    assert "CLI page" in data["pages"][0]["markdown"]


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
def test_cli_returns_one_on_engine_failure(
    make_pdf, tmp_path: Path, monkeypatch
) -> None:
    pdf = make_pdf(["Page"])

    def broken(*args, **kwargs):
        raise RuntimeError("simulated")

    monkeypatch.setattr(pymupdf4llm, "to_markdown", broken)

    assert main([str(pdf), "--output", str(tmp_path / "out.json")]) == 1


# ---------------------------------------------------------------------------
# JSON loading (AFT-004) and shared atomic writer
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_from_dict_round_trips_to_equal_result(
    synthetic_result: ExtractionResult,
) -> None:
    loaded = ExtractionResult.from_dict(synthetic_result.to_dict())

    assert loaded == synthetic_result
    assert loaded.to_dict() == synthetic_result.to_dict()


@pytest.mark.unit
def test_load_extraction_json_reads_file_written_by_save(
    synthetic_result: ExtractionResult, tmp_path: Path
) -> None:
    path = save_extraction_json(synthetic_result, tmp_path / "doc.json")

    assert load_extraction_json(path) == synthetic_result


@pytest.mark.unit
def test_save_extraction_json_output_is_unchanged_by_refactor(
    synthetic_result: ExtractionResult, tmp_path: Path
) -> None:
    # Regression: save_extraction_json now delegates to write_json_atomic but
    # must still write exactly the same bytes as before the refactor.
    path = save_extraction_json(synthetic_result, tmp_path / "doc.json")

    expected = json.dumps(synthetic_result.to_dict(), ensure_ascii=False, indent=2)
    assert path.read_text(encoding="utf-8") == expected


@pytest.mark.unit
def test_from_dict_accepts_valid_schema_2_1_and_keeps_extraction(
    synthetic_result: ExtractionResult,
) -> None:
    # A 2.1 file is validated in full (C1 parity), then its extraction part is
    # returned; the enrichment keys are not kept by ExtractionResult.
    data = enrich(synthetic_result).to_dict()

    assert ExtractionResult.from_dict(data) == synthetic_result


def test_from_dict_rejects_invalid_schema_2_1_enrichment(
    synthetic_result: ExtractionResult,
) -> None:
    data = enrich(synthetic_result).to_dict()
    data["document"] = {"document_id": "x"}

    with pytest.raises(InvalidExtractionFileError, match="document.edition_id"):
        ExtractionResult.from_dict(data)


def _break_version_missing(d: dict) -> None:
    del d["schema_version"]


def _break_version_future(d: dict) -> None:
    d["schema_version"] = "3.0"


def _break_missing_key(d: dict) -> None:
    del d["pages"][0]["markdown"]


def _break_offsets(d: dict) -> None:
    d["pages"][0]["page_boxes"][0]["pos"] = [0, 10_000]


def _break_markdown_type(d: dict) -> None:
    d["pages"][0]["markdown"] = None


def _break_page_order(d: dict) -> None:
    d["pages"][0], d["pages"][1] = d["pages"][1], d["pages"][0]


def _break_total_pages(d: dict) -> None:
    d["total_pages"] = 99


def _break_bool_page_number(d: dict) -> None:
    d["pages"][0]["page_number"] = True  # JSON true is not the number 1


def _break_bool_total_pages(d: dict) -> None:
    d["total_pages"] = True


def _break_bool_offsets(d: dict) -> None:
    d["pages"][0]["page_boxes"][0]["pos"] = [False, True]


def _break_bool_box_index(d: dict) -> None:
    d["pages"][0]["page_boxes"][0]["index"] = False


def _break_v1_text_field(d: dict) -> None:
    del d["schema_version"]
    for page in d["pages"]:
        page["text"] = page.pop("markdown")


@pytest.mark.unit
@pytest.mark.parametrize(
    ("corrupt", "message"),
    [
        (_break_version_missing, "regenerate"),
        (_break_version_future, "unsupported schema_version '3.0'"),
        (_break_missing_key, "pages[0] (physical page 1).markdown: Field required"),
        (_break_offsets, "outside Markdown"),
        (_break_markdown_type, "page 1).markdown: Input should be a valid string"),
        (_break_page_order, "expected page 1"),
        (_break_total_pages, "total_pages is 99"),
        (_break_v1_text_field, "regenerate"),
        (
            _break_bool_page_number,
            "page 1).page_number: Input should be a valid integer",
        ),
        (_break_bool_total_pages, "total_pages: Input should be a valid integer"),
        (_break_bool_offsets, "page_boxes[0].pos[0]: Input should be a valid integer"),
        (_break_bool_box_index, "page_boxes[0].index: Input should be a valid integer"),
    ],
    ids=lambda v: v.__name__.removeprefix("_break_") if callable(v) else "",
)
def test_from_dict_rejects_invalid_data(
    synthetic_result: ExtractionResult, corrupt, message: str
) -> None:
    data = json.loads(json.dumps(synthetic_result.to_dict()))
    corrupt(data)

    with pytest.raises(InvalidExtractionFileError, match=re.escape(message)):
        ExtractionResult.from_dict(data)


@pytest.mark.unit
@pytest.mark.parametrize(
    "content", ["{not json", "[1, 2, 3]"], ids=["invalid-json", "not-an-object"]
)
def test_load_extraction_json_rejects_non_extraction_files(
    tmp_path: Path, content: str
) -> None:
    path = tmp_path / "bad.json"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(InvalidExtractionFileError):
        load_extraction_json(path)


@pytest.mark.unit
def test_write_json_atomic_writes_any_mapping(tmp_path: Path) -> None:
    path = write_json_atomic({"b": "Café", "a": [1, 2]}, tmp_path / "x" / "o.json")

    assert path.read_text(encoding="utf-8") == (
        '{\n  "b": "Café",\n  "a": [\n    1,\n    2\n  ]\n}'
    )
