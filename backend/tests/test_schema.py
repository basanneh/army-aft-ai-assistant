"""Unit tests for checkpoint validation (backend.ingestion.schema, AFT-005).

Valid inputs come from the real writers (``to_dict``) and are then mutated, so
the tests exercise exactly the format the pipeline produces.
"""

import copy
import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest
from conftest import layout_page, make_extraction
from pydantic import ValidationError

from backend.ingestion import (
    EnrichedDocument,
    ExtractionResult,
    InvalidExtractionFileError,
    SchemaValidationError,
    enrich,
    load_enriched_json,
    load_extraction_json,
    save_enriched_json,
    save_extraction_json,
    validate_checkpoint,
)
from backend.ingestion.__main__ import main
from backend.ingestion.pdf_extractor import PageText, write_json_atomic
from backend.ingestion.schema import (
    MAX_REPORTED_ERRORS,
    EnrichedFileV21,
    ExtractionFileV20,
)

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Fixtures: valid checkpoints produced by the real writers
# ---------------------------------------------------------------------------


def _publication() -> ExtractionResult:
    """Cover + chapter 1 (two pages): exercises every v2.1 field."""
    footer = [("page-footer", "**1-1** \n\n"), ("page-footer", "**FM 3-0** \n\n")]
    return make_extraction(
        [
            layout_page(
                0,
                ("page-header", "**FM 3-0** \n\n"),
                ("title", "## **OPERATIONS** \n\n"),
                ("section-header", "### **March 2022** \n\n"),
                ("section-header", "## **HEADQUARTERS, DEPARTMENT OF THE ARMY** \n\n"),
            ),
            layout_page(
                0,
                ("section-header", "##### **Chapter 1** \n\n"),
                ("section-header", "### **Foundations** \n\n"),
                ("text", "Body. \n\n"),
                *footer,
            ),
            layout_page(
                0,
                ("text", "More. \n\n"),
                ("page-footer", "**1-2** \n\n"),
                ("page-footer", "**FM 3-0** \n\n"),
            ),
        ],
        filename="FM 3-0.pdf",
    )


@pytest.fixture
def v20(synthetic_result: ExtractionResult) -> dict[str, Any]:
    return json.loads(json.dumps(synthetic_result.to_dict()))


@pytest.fixture
def v21() -> dict[str, Any]:
    enriched = enrich(_publication(), source_url="https://example.mil/fm3-0.pdf")
    return json.loads(json.dumps(enriched.to_dict()))


@pytest.fixture
def v21_fingerprinted(synthetic_result, synthetic_pdf) -> dict[str, Any]:
    return json.loads(json.dumps(enrich(synthetic_result, synthetic_pdf).to_dict()))


def rejected(data: Any) -> str:
    """Validate ``data``, expect failure, and return the error message."""
    with pytest.raises(SchemaValidationError) as exc_info:
        validate_checkpoint(data)
    return str(exc_info.value)


# ---------------------------------------------------------------------------
# Valid checkpoints, including blank pages and legitimate missing metadata
# ---------------------------------------------------------------------------


def test_valid_checkpoints(v20, v21, v21_fingerprinted) -> None:
    assert isinstance(validate_checkpoint(v20), ExtractionFileV20)
    assert isinstance(validate_checkpoint(v21), EnrichedFileV21)
    assert isinstance(validate_checkpoint(v21_fingerprinted), EnrichedFileV21)


def test_blank_page_is_valid(v20) -> None:
    blank = v20["pages"][1]  # the synthetic document's intentionally blank page
    assert blank["markdown"] == "" and blank["page_boxes"] == []
    validate_checkpoint(v20)


def test_legitimately_missing_metadata_is_valid() -> None:
    nothing = make_extraction(
        [layout_page(0, ("text", "no metadata here"))], filename="Some Doc.pdf"
    )
    data = enrich(nothing).to_dict()

    document = data["document"]
    assert all(
        document[f] is None
        for f in (
            "title",
            "publication_number",
            "publication_type",
            "publication_type_name",
            "publication_date",
            "publisher",
            "source_url",
            "source_fingerprint",
        )
    )
    assert data["pages"][0]["printed_page"] is None
    assert data["pages"][0]["chapter"] is None
    validate_checkpoint(data)


def test_free_form_embedded_metadata_accepts_any_keys(v20) -> None:
    v20["metadata"]["CustomProducerKey"] = "anything"
    v20["metadata"]["encryption"] = None
    validate_checkpoint(v20)


def test_negative_coordinates_and_non_tiling_boxes_are_valid(v20) -> None:
    box = v20["pages"][0]["page_boxes"][0]
    box["bbox"] = [-10.0, -5.0, 3.0, 4.0]  # valid PDF user space
    box["pos"] = [0, box["pos"][1] - 1]  # leaves a gap: tiling is not required
    validate_checkpoint(v20)


# ---------------------------------------------------------------------------
# Structure: strict types and unknown keys
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "value", "fragment"),
    [
        (["total_pages"], "3", "total_pages: Input should be a valid integer"),
        (
            ["pages", 0, "page_number"],
            True,
            "page_number: Input should be a valid integer",
        ),
        (
            ["extractor", "ocr_enabled"],
            "yes",
            "ocr_enabled: Input should be a valid boolean",
        ),
        (["filename"], 123, "filename: Input should be a valid string"),
        (["filename"], "", "filename: String should have at least 1 character"),
        (["metadata", "title"], [1, 2], "metadata.title"),
        (["pages", 0, "page_boxes", 0, "class"], 7, "page_boxes[0].class"),
        (["pages", 0, "page_boxes", 0, "class"], "", "page_boxes[0].class"),
        (["pages", 0, "page_boxes", 0, "bbox"], ["1", "2", "3", "4"], "bbox[0]"),
        (
            ["pages", 0, "page_boxes", 0, "bbox"],
            [float("nan"), 0.0, 1.0, 1.0],
            "bbox[0]: Input should be a finite number",
        ),
        (
            ["pages", 0, "page_boxes", 0, "bbox"],
            [0.0, 0.0, float("inf"), 1.0],
            "bbox[2]: Input should be a finite number",
        ),
        (
            ["pages", 0, "page_boxes", 0, "bbox"],
            [0.0, 1.0, 2.0],
            "bbox: List should have at least 4",
        ),
        (["pages", 0, "page_boxes", 0, "pos"], [0], "pos: List should have at least 2"),
        (
            ["pages", 0, "page_boxes", 0, "index"],
            -1,
            "index: Input should be greater than or equal to 0",
        ),
        (["pages", 0, "page_number"], 0, "page_number: Input should be greater than 0"),
    ],
)
def test_strict_types_and_ranges(v20, path, value, fragment) -> None:
    target = v20
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value

    assert fragment in rejected(v20)


@pytest.mark.parametrize(
    ("container", "location"),
    [
        (lambda d: d, "foo"),
        (lambda d: d["pages"][0], "pages[0] (physical page 1).foo"),
        (lambda d: d["pages"][0]["page_boxes"][0], "page_boxes[0].foo"),
        (lambda d: d["extractor"], "extractor.foo"),
        (lambda d: d["document"], "document.foo"),
        (lambda d: d["pages"][1]["chapter"], "chapter.foo"),
    ],
    ids=["top", "page", "box", "extractor", "document", "chapter"],
)
def test_unknown_keys_are_rejected(v21, container, location) -> None:
    container(v21)["foo"] = 1

    assert f"{location}: Extra inputs are not permitted" in rejected(v21)


def test_misspelled_key_reports_both_problems(v20) -> None:
    v20["pages"][0]["markdwon"] = v20["pages"][0].pop("markdown")

    message = rejected(v20)
    assert "markdown: Field required" in message
    assert "markdwon: Extra inputs are not permitted" in message


# ---------------------------------------------------------------------------
# Consistency: pages
# ---------------------------------------------------------------------------


def test_duplicate_and_missing_pages_are_named(v20) -> None:
    v20["pages"][2]["page_number"] = 2  # pages are now 1, 2, 2

    message = rejected(v20)
    assert "pages[2] (physical page 3).page_number: duplicate page_number 2" in message
    assert "pages: missing page numbers: 3" in message


def test_out_of_order_pages(v20) -> None:
    v20["pages"][1]["page_number"], v20["pages"][2]["page_number"] = 3, 2

    message = rejected(v20)
    assert "expected page 2, got page 3" in message
    assert "expected page 3, got page 2" in message


def test_page_count_mismatch(v20) -> None:
    v20["total_pages"] = 4

    assert "total_pages is 4 but 3 pages present" in rejected(v20)


def test_zero_page_document_is_rejected(v20) -> None:
    v20["total_pages"], v20["pages"] = 0, []

    assert "total_pages: Input should be greater than 0" in rejected(v20)


# ---------------------------------------------------------------------------
# Consistency: layout boxes and TOC
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mutate", "fragment"),
    [
        (lambda b, _: b[0].__setitem__("index", 1), "index 1 at position 0"),
        (
            lambda b, _: b[0].__setitem__("bbox", [500.0, 0.0, 10.0, 10.0]),
            "is not ordered",
        ),
        (
            lambda b, _: b[0].__setitem__("bbox", [0.0, 50.0, 10.0, 10.0]),
            "is not ordered",
        ),
        (lambda b, _: b[0].__setitem__("pos", [5, 2]), "outside Markdown"),
        (lambda b, md: b[0].__setitem__("pos", [0, len(md) + 1]), "outside Markdown"),
        (
            lambda b, _: b[1].__setitem__("pos", [0, b[1]["pos"][1]]),
            "overlap the previous box",
        ),
    ],
    ids=["index", "x-inverted", "y-inverted", "reversed-pos", "beyond-text", "overlap"],
)
def test_layout_box_consistency(v20, mutate, fragment) -> None:
    page = v20["pages"][0]
    assert len(page["page_boxes"]) >= 2
    mutate(page["page_boxes"], page["markdown"])

    assert fragment in rejected(v20)


@pytest.mark.parametrize(
    ("value", "fragment"),
    [
        (
            {"level": 0, "title": "x", "page_number": 1},
            "level: Input should be greater than 0",
        ),
        (
            {"level": 1, "title": "x", "page_number": 0},
            "page_number: Input should be greater than 0",
        ),
        ({"level": 1, "title": "x", "page_number": 9}, "page 9 exceeds total_pages 3"),
    ],
)
def test_toc_item_rules(v20, value, fragment) -> None:
    v20["pages"][0]["toc_items"].append(value)

    assert fragment in rejected(v20)


# ---------------------------------------------------------------------------
# Consistency: v2.1 document block
# ---------------------------------------------------------------------------


def _set(data: dict, path: str, value: Any) -> None:
    *parents, last = path.split(".")
    for key in parents:
        data = data[key]
    data[last] = value


@pytest.mark.parametrize(
    ("path", "value", "fragment"),
    [
        ("document.filename", "other.pdf", "document.filename: 'other.pdf' differs"),
        ("document.total_pages", 999, "document.total_pages: 999 differs"),
        (
            "document.document_id",
            "FM_3_0",
            "document.document_id: String should match pattern",
        ),
        ("document.document_id", "fm-3-1", "'fm-3-1' should be 'fm-3-0'"),
        ("document.edition_id", "fm-3-0@2022-04", "should be 'fm-3-0@2022-03'"),
        (
            "document.publication_number",
            "fm 3-0",
            "is not a canonical publication number",
        ),
        ("document.publication_type", "AR", "'AR' does not match publication number"),
        (
            "document.publication_type_name",
            "Army Regulation",
            "contradicts publication type 'FM'",
        ),
        ("document.publication_date.value", "2022-13", "not a valid YYYY-MM date"),
        ("document.publication_date.value", "2022-03-01", "not a valid YYYY-MM date"),
        ("document.publication_date.precision", "day", "not a valid YYYY-MM-DD date"),
        ("document.source_url", "ftp://example.mil/x.pdf", "is not an http(s) URL"),
        (
            "document.provenance.colour",
            {"source": "x", "page_number": None, "raw": None},
            "document.provenance.colour: not a document field",
        ),
        ("document.provenance.title.page_number", 99, "page 99 exceeds total_pages 3"),
    ],
)
def test_document_consistency(v21, path, value, fragment) -> None:
    _set(v21, path, value)

    assert fragment in rejected(v21)


def test_document_without_number_must_derive_id_from_filename() -> None:
    data = enrich(
        make_extraction([layout_page(0, ("text", "x"))], filename="Some Doc.pdf")
    ).to_dict()
    validate_checkpoint(data)

    data["document"]["publication_type"] = "FM"
    data["document"]["document_id"] = "other"
    message = rejected(data)
    assert "document.publication_type: set without a publication_number" in message
    assert "'other' should be 'some-doc' (from the filename)" in message


@pytest.mark.parametrize(
    ("path", "value", "fragment"),
    [
        (
            "document.source_fingerprint.sha256",
            "A" * 64,
            "sha256: String should match pattern",
        ),
        (
            "document.source_fingerprint.sha256",
            "a" * 63,
            "sha256: String should match pattern",
        ),
        (
            "document.source_fingerprint.sha256",
            "g" * 64,
            "sha256: String should match pattern",
        ),
        (
            "document.source_fingerprint.verified",
            True,
            "verified=true is not supported",
        ),
        ("document.edition_id", "x@sha256:000000000000", "should be"),
    ],
)
def test_fingerprint_rules(v21_fingerprinted, path, value, fragment) -> None:
    _set(v21_fingerprinted, path, value)

    assert fragment in rejected(v21_fingerprinted)


@pytest.mark.parametrize("basis", ["supplied-pdf", "same-run", "extraction-record"])
def test_verified_true_is_rejected_for_every_basis(v21_fingerprinted, basis) -> None:
    # M-2: no supported checkpoint records an extraction fingerprint, so a
    # verification claim cannot be substantiated by the file.
    fingerprint = v21_fingerprinted["document"]["source_fingerprint"]
    fingerprint.update(verified=True, basis=basis)

    assert "verified=true is not supported" in rejected(v21_fingerprinted)


@pytest.mark.parametrize("basis", ["supplied-pdf", "same-run", "extraction-record"])
def test_unverified_fingerprint_is_valid_for_every_basis(
    v21_fingerprinted, basis
) -> None:
    fingerprint = v21_fingerprinted["document"]["source_fingerprint"]
    fingerprint.update(verified=False, basis=basis)

    validate_checkpoint(v21_fingerprinted)


def test_edition_id_unknown_when_no_date_or_fingerprint() -> None:
    data = enrich(
        make_extraction([layout_page(0, ("text", "x"))], filename="d.pdf")
    ).to_dict()
    assert data["document"]["edition_id"] == "d@unknown"
    data["document"]["edition_id"] = "d@2020"

    assert "should be 'd@unknown'" in rejected(data)


def test_v21_requires_document_and_page_enrichment(v21) -> None:
    del v21["document"]
    del v21["pages"][0]["chapter"]

    message = rejected(v21)
    assert "document: Field required" in message
    assert "pages[0] (physical page 1).chapter: Field required" in message


# ---------------------------------------------------------------------------
# Consistency: v2.1 page metadata
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("page", "path", "value", "fragment"),
    [
        (1, "printed_page.number", 2, "do not match label '1-1'"),
        (1, "printed_page.kind", "appendix", "do not match label '1-1'"),
        (1, "printed_page.box_index", None, "source and box_index must both be set"),
        (1, "printed_page.box_index", 99, "box 99 does not exist (page has 5 boxes)"),
        (1, "printed_page.box_index", 2, "box 2 is 'text', not 'page-footer'"),
        (1, "chapter.inferred", True, "method 'printed-label' requires inferred=False"),
        (
            1,
            "chapter.title_page_number",
            None,
            "title and title_page_number must both be set",
        ),
        (1, "chapter.title_page_number", 50, "page 50 exceeds total_pages 3"),
        (
            1,
            "chapter.number",
            2,
            "printed-label chapter 2 needs a printed label '2-N', got '1-1'",
        ),
        (
            1,
            "chapter.title",
            "",
            "chapter.title: String should have at least 1 character",
        ),
    ],
)
def test_page_metadata_consistency(v21, page, path, value, fragment) -> None:
    _set(v21["pages"][page], path, value)

    assert fragment in rejected(v21)


def test_printed_label_chapter_on_unlabelled_page_is_rejected(v21) -> None:
    v21["pages"][0]["chapter"] = v21["pages"][1]["chapter"]  # cover has no label

    assert "needs a printed label '1-N', got None" in rejected(v21)


# ---------------------------------------------------------------------------
# Versions
# ---------------------------------------------------------------------------


def test_missing_version_asks_to_regenerate(v20) -> None:
    del v20["schema_version"]
    assert "regenerate it with the current extractor" in rejected(v20)


def test_unknown_version_lists_supported(v20) -> None:
    v20["schema_version"] = "3.0"
    assert "unsupported schema_version '3.0' (supported: 2.0, 2.1)" in rejected(v20)


def test_v20_with_enrichment_keys_is_rejected(v21) -> None:
    v21["schema_version"] = "2.0"  # enriched content mislabelled as 2.0
    assert "document: Extra inputs are not permitted" in rejected(v21)


@pytest.mark.parametrize("data", [[1, 2], "text", None])
def test_non_object_is_rejected(data) -> None:
    assert "expected a JSON object" in rejected(data)


# ---------------------------------------------------------------------------
# Error reporting (C2) and resource safety (C6)
# ---------------------------------------------------------------------------


def test_structural_errors_say_consistency_was_not_checked(v20) -> None:
    v20["filename"] = 1
    v20["total_pages"] = 99  # a consistency problem, not reported until fixed

    with pytest.raises(SchemaValidationError) as exc_info:
        validate_checkpoint(v20)

    error = exc_info.value
    assert error.consistency_checked is False
    assert "consistency checks not run until these are fixed" in str(error)
    assert "total_pages is 99" not in str(error)
    assert isinstance(error.__cause__, ValidationError)


def test_consistency_errors_are_all_collected(v20) -> None:
    v20["total_pages"] = 9
    v20["pages"][0]["page_boxes"][0]["bbox"] = [9.0, 0.0, 1.0, 1.0]
    v20["pages"][2]["toc_items"].append({"level": 1, "title": "x", "page_number": 50})

    with pytest.raises(SchemaValidationError) as exc_info:
        validate_checkpoint(v20)

    error = exc_info.value
    assert error.consistency_checked is True and error.total == 3
    assert "(3 problems found):" in str(error)


def test_error_list_is_capped_at_twenty(v20) -> None:
    for page in v20["pages"]:
        for box in page["page_boxes"]:
            box["index"] = 99  # one problem per box
    v20["total_pages"] = 50

    with pytest.raises(SchemaValidationError) as exc_info:
        validate_checkpoint(v20)

    error = exc_info.value
    shown = [
        line for line in str(error).splitlines()[1:] if not line.startswith("  ...")
    ]
    if error.total > MAX_REPORTED_ERRORS:
        assert len(shown) == MAX_REPORTED_ERRORS
        assert f"... and {error.total - MAX_REPORTED_ERRORS} more" in str(error)
    assert len(error.problems) == error.total  # all retained for programmatic use


def test_many_errors_report_is_bounded() -> None:
    pages = [layout_page(0, ("text", "x")) for _ in range(40)]
    data = make_extraction(pages).to_dict()
    for page in data["pages"]:
        page["page_number"] = 1  # 39 duplicates + 39 missing pages

    message = rejected(data)
    assert "(40 problems found)" in message
    assert "... and 20 more" in message
    assert "missing page numbers: 2, 3," in message and "and 19 more" in message


@pytest.mark.timing
def test_huge_declared_page_count_is_safe(v20) -> None:
    v20["total_pages"] = 10**12  # malformed: claims a trillion pages

    started = time.process_time()
    message = rejected(v20)

    assert time.process_time() - started < 1.0
    assert len(message) < 1000
    assert f"total_pages is {10**12} but 3 pages present" in message


# ---------------------------------------------------------------------------
# Exceptions (C5)
# ---------------------------------------------------------------------------


def test_exception_hierarchy_is_compatible() -> None:
    assert issubclass(InvalidExtractionFileError, SchemaValidationError)
    assert issubclass(InvalidExtractionFileError, ValueError)
    error = InvalidExtractionFileError("plain message, as before")
    assert "plain message, as before" in str(error)


@pytest.mark.parametrize(
    "content",
    ["{not json", "[1, 2]", '{"schema_version": "2.0"}'],
    ids=["invalid-json", "not-object", "invalid-content"],
)
@pytest.mark.parametrize("loader", [load_extraction_json, load_enriched_json])
def test_loaders_raise_invalid_extraction_file_error(
    tmp_path: Path, content, loader
) -> None:
    path = tmp_path / "bad.json"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(InvalidExtractionFileError):
        loader(path)
    with pytest.raises(ValueError):  # existing broad handlers still work
        loader(path)


def test_enriched_loader_rejects_plain_extraction(v20, tmp_path: Path) -> None:
    path = tmp_path / "x.json"
    path.write_text(json.dumps(v20), encoding="utf-8")

    with pytest.raises(InvalidExtractionFileError, match="run enrichment first"):
        load_enriched_json(path)


# ---------------------------------------------------------------------------
# Round trips and read/write parity (C1)
# ---------------------------------------------------------------------------


def test_extraction_round_trip_is_lossless(synthetic_result, tmp_path: Path) -> None:
    first = save_extraction_json(synthetic_result, tmp_path / "a.json")
    loaded = load_extraction_json(first)
    second = save_extraction_json(loaded, tmp_path / "b.json")

    assert loaded == synthetic_result
    assert first.read_bytes() == second.read_bytes()


@pytest.mark.parametrize("fingerprinted", [False, True])
def test_enriched_round_trip_is_lossless(
    fingerprinted, synthetic_result, synthetic_pdf, tmp_path: Path
) -> None:
    enriched = (
        enrich(synthetic_result, synthetic_pdf)
        if fingerprinted
        else enrich(_publication(), source_url="https://example.mil/fm3-0.pdf")
    )
    first = save_enriched_json(enriched, tmp_path / "a.json")
    loaded = load_enriched_json(first)
    second = save_enriched_json(loaded, tmp_path / "b.json")

    assert loaded == enriched
    assert first.read_bytes() == second.read_bytes()
    assert EnrichedDocument.from_dict(enriched.to_dict()) == enriched


def test_save_and_load_apply_identical_rules(synthetic_result, tmp_path: Path) -> None:
    pages = list(synthetic_result.pages)
    pages[0] = replace(pages[0], page_number=2)  # invalid: two pages numbered 2
    invalid = replace(synthetic_result, pages=tuple(pages))

    with pytest.raises(SchemaValidationError) as on_save:
        save_extraction_json(invalid, tmp_path / "x.json")
    with pytest.raises(InvalidExtractionFileError) as on_load:
        ExtractionResult.from_dict(invalid.to_dict())

    assert on_save.value.problems == on_load.value.problems


# ---------------------------------------------------------------------------
# Checkpoint protection (C4)
# ---------------------------------------------------------------------------


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _invalid_extraction(result: ExtractionResult) -> ExtractionResult:
    page = result.pages[0]
    broken = PageText(
        page.page_number,
        page.markdown,
        page.toc_items,
        tuple(replace(b, index=b.index + 5) for b in page.page_boxes),
    )
    return replace(result, pages=(broken, *result.pages[1:]))


def test_invalid_extraction_never_overwrites_checkpoint(
    synthetic_result, tmp_path: Path
) -> None:
    path = save_extraction_json(synthetic_result, tmp_path / "doc.json")
    before = _sha(path)

    with pytest.raises(SchemaValidationError):
        save_extraction_json(_invalid_extraction(synthetic_result), path)

    assert _sha(path) == before
    assert list(tmp_path.glob(".*.tmp")) == []


def test_invalid_enrichment_never_overwrites_checkpoint(tmp_path: Path) -> None:
    enriched = enrich(_publication())
    path = save_enriched_json(enriched, tmp_path / "doc.enriched.json")
    before = _sha(path)
    invalid = replace(enriched, document=replace(enriched.document, edition_id="bad"))

    with pytest.raises(SchemaValidationError):
        save_enriched_json(invalid, path)

    assert _sha(path) == before
    assert list(tmp_path.glob(".*.tmp")) == []


def test_cli_extract_invalid_result_keeps_checkpoint_and_exits_1(
    make_pdf, synthetic_result, tmp_path: Path, monkeypatch
) -> None:
    import backend.ingestion.__main__ as cli

    output = save_extraction_json(synthetic_result, tmp_path / "doc.json")
    before = _sha(output)
    monkeypatch.setattr(
        cli, "extract_pdf", lambda _: _invalid_extraction(synthetic_result)
    )

    assert main([str(make_pdf(["x"])), "-o", str(output)]) == 1
    assert _sha(output) == before


def test_cli_enrich_invalid_document_keeps_checkpoint_and_exits_1(
    synthetic_result, tmp_path: Path, monkeypatch
) -> None:
    import backend.ingestion.__main__ as cli

    source = save_extraction_json(synthetic_result, tmp_path / "doc.json")
    output = tmp_path / "doc.enriched.json"
    output.write_text("previous valid enriched checkpoint", encoding="utf-8")
    before = _sha(output)

    def invalid_enrich(result, *args, **kwargs):
        good = enrich(result)
        return replace(good, document=replace(good.document, edition_id="bad"))

    monkeypatch.setattr(cli, "enrich", invalid_enrich)

    assert main(["enrich", str(source), "-o", str(output)]) == 1
    assert _sha(output) == before


def test_cli_enrich_invalid_input_exits_1(v21, tmp_path: Path) -> None:
    v21_bad = copy.deepcopy(v21)
    v21_bad["document"]["total_pages"] = 7
    source = tmp_path / "in.json"
    source.write_text(json.dumps(v21_bad), encoding="utf-8")

    assert main(["enrich", str(source), "-o", str(tmp_path / "out.json")]) == 1
    assert not (tmp_path / "out.json").exists()


# ---------------------------------------------------------------------------
# Final review corrections: H-1, M-1..M-4, L-1..L-3
# ---------------------------------------------------------------------------


def _put(data: Any, path: tuple[str | int, ...], value: Any) -> None:
    *parents, last = path
    for key in parents:
        data = data[key]
    data[last] = value


def _write(tmp_path: Path, content: str | bytes) -> Path:
    path = tmp_path / "input.json"
    if isinstance(content, str):
        content = content.encode("utf-8", "surrogatepass")
    path.write_bytes(content)
    return path


DEEP = 100_000
MALFORMED_FILES = {
    "invalid-utf8": (
        b'{"schema_version": "2.0", "filename": "\xff"}',
        UnicodeDecodeError,
        "not valid UTF-8",
    ),
    "huge-integer": (
        b'{"schema_version": "2.0", "total_pages": ' + b"9" * 5000 + b"}",
        ValueError,
        "not valid JSON",
    ),
    "deep-nesting": (b"[" * DEEP + b"]" * DEEP, RecursionError, "too deep"),
    "malformed-json": (b'{"schema_version": ', json.JSONDecodeError, "not valid JSON"),
}


# H-1 ----------------------------------------------------------------------


@pytest.mark.parametrize("name", list(MALFORMED_FILES))
@pytest.mark.parametrize("loader", [load_extraction_json, load_enriched_json])
def test_malformed_files_raise_controlled_errors(tmp_path: Path, loader, name) -> None:
    content, cause, fragment = MALFORMED_FILES[name]
    path = _write(tmp_path, content)

    with pytest.raises(InvalidExtractionFileError) as exc_info:
        loader(path)

    assert isinstance(exc_info.value.__cause__, cause)  # original cause kept
    assert fragment in str(exc_info.value)
    assert len(str(exc_info.value)) < 1000


@pytest.mark.parametrize("name", list(MALFORMED_FILES))
def test_cli_malformed_input_exits_1_without_traceback(
    tmp_path: Path, capsys, caplog, name
) -> None:
    content, _, fragment = MALFORMED_FILES[name]
    output = tmp_path / "out.json"

    assert main(["enrich", str(_write(tmp_path, content)), "-o", str(output)]) == 1

    captured = capsys.readouterr()
    assert "Traceback" not in captured.out + captured.err + caplog.text
    assert fragment in caplog.text  # logged as a controlled error
    assert not output.exists()


def test_unreadable_file_still_raises_os_error(tmp_path: Path) -> None:
    with pytest.raises(OSError):
        load_extraction_json(tmp_path / "missing.json")


# M-1 ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "duplicated"),
    [
        (("filename",), '"filename": "a.pdf", "filename": "FM 3-0.pdf"'),
        (("extractor", "name"), '"name": "x", "name": "pymupdf4llm"'),
        (("pages", 1, "page_boxes", 0, "class"), '"class": "a", "class": "text"'),
        (("metadata",), '"metadata": {"author": "a", "author": "b"}'),
    ],
    ids=["top-level", "nested", "deeply-nested", "free-form-metadata"],
)
def test_duplicate_json_keys_are_rejected(v21, tmp_path: Path, path, duplicated):
    _put(v21, path, "__DUPLICATE__")
    key = path[-1]
    text = json.dumps(v21).replace(f'"{key}": "__DUPLICATE__"', duplicated)
    assert "__DUPLICATE__" not in text
    expected_key = "author" if key == "metadata" else key

    with pytest.raises(InvalidExtractionFileError) as exc_info:
        load_enriched_json(_write(tmp_path, text))

    assert f"duplicate JSON key {expected_key!r}" in str(exc_info.value)


def test_duplicate_key_message_is_bounded(v21, tmp_path: Path) -> None:
    key = "k" * 100_000
    assert v21["metadata"] == {}
    text = json.dumps(v21).replace(
        '"metadata": {}', f'"metadata": {{"{key}": "a", "{key}": "b"}}'
    )

    with pytest.raises(InvalidExtractionFileError) as exc_info:
        load_extraction_json(_write(tmp_path, text))

    message = str(exc_info.value)
    assert "duplicate JSON key 'kkkk" in message and "...[truncated]" in message
    assert len(message) < 1000


# M-3 ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "value", "expected"),
    [
        (
            ("pages", 0, "markdown"),
            "text \ud800",
            "pages[0] (physical page 1).markdown: contains a lone surrogate",
        ),
        (
            ("pages", 1, "toc_items"),
            [{"level": 1, "title": "\udfff", "page_number": 1}],
            "pages[1] (physical page 2).toc_items[0].title: contains a lone surrogate",
        ),
        (("document", "title"), "OPS\ud83d", "document.title: contains a lone"),
        (("document", "warnings"), ["ok", "\udc00"], "document.warnings[1]: contains"),
        (
            ("metadata", "bad\udc00key"),
            "value",
            "metadata: key 'bad\\udc00key' contains a lone surrogate",
        ),
        (("unknown\ud800",), 1, "<root>: key 'unknown\\ud800' contains a lone"),
    ],
)
def test_lone_surrogates_are_rejected_with_location(v21, path, value, expected):
    _put(v21, path, value)

    message = rejected(v21)

    assert expected in message
    message.encode("utf-8")  # the message itself is loggable as UTF-8


def test_surrogate_escape_in_file_is_rejected_on_load(v20, tmp_path: Path) -> None:
    v20["pages"][0]["markdown"] = "__S__"
    text = json.dumps(v20).replace("__S__", "\\ud800")  # a JSON escape

    with pytest.raises(InvalidExtractionFileError, match="lone surrogate"):
        load_extraction_json(_write(tmp_path, text))


def test_surrogate_result_cannot_overwrite_checkpoint(
    synthetic_result, tmp_path: Path
) -> None:
    path = save_extraction_json(synthetic_result, tmp_path / "doc.json")
    before = _sha(path)
    page = replace(synthetic_result.pages[0], markdown="\ud800")
    broken = replace(synthetic_result, pages=(page, *synthetic_result.pages[1:]))

    with pytest.raises(SchemaValidationError, match="lone surrogate"):
        save_extraction_json(broken, path)

    assert _sha(path) == before
    assert list(tmp_path.glob(".*.tmp")) == []


@pytest.mark.parametrize("failure", ["serialize", "encode", "rename"])
def test_failed_write_keeps_checkpoint_and_removes_temp_file(
    tmp_path: Path, monkeypatch, failure
) -> None:
    path = write_json_atomic({"valid": True}, tmp_path / "doc.json")
    before = _sha(path)
    data: dict[str, Any] = {"valid": False}
    expected: type[BaseException]
    if failure == "serialize":
        data["value"], expected = object(), TypeError
    elif failure == "encode":
        data["value"], expected = "\ud800", UnicodeEncodeError
    else:
        expected = RuntimeError

        def failing_rename(self, target):
            raise RuntimeError("rename failed")

        monkeypatch.setattr(Path, "replace", failing_rename)

    with pytest.raises(expected):
        write_json_atomic(data, path)

    assert _sha(path) == before
    assert list(tmp_path.glob(".*.tmp")) == []


def test_cleanup_failure_does_not_mask_original_error(
    tmp_path: Path, monkeypatch
) -> None:
    path = write_json_atomic({"valid": True}, tmp_path / "doc.json")
    before = _sha(path)

    def failing_rename(self, target):
        raise RuntimeError("rename failed")

    def failing_unlink(self, missing_ok=False):
        raise PermissionError("cannot delete")

    monkeypatch.setattr(Path, "replace", failing_rename)
    monkeypatch.setattr(Path, "unlink", failing_unlink)

    with pytest.raises(RuntimeError, match="rename failed"):
        write_json_atomic({"valid": False}, path)
    assert _sha(path) == before


# M-4 ----------------------------------------------------------------------

BLANK = "must not be blank"


@pytest.mark.parametrize(
    ("path", "value", "expected"),
    [
        (("filename",), "   ", f"filename: Value error, {BLANK}"),
        (("extractor", "name"), " ", f"extractor.name: Value error, {BLANK}"),
        (("extractor", "version"), "\t", f"extractor.version: Value error, {BLANK}"),
        (
            ("pages", 1, "page_boxes", 0, "class"),
            " ",
            f"page_boxes[0].class: Value error, {BLANK}",
        ),
        (
            ("pages", 1, "chapter", "title"),
            "  ",
            f"chapter.title: Value error, {BLANK}",
        ),
        (("document", "edition_id"), " ", f"document.edition_id: Value error, {BLANK}"),
        (("document", "title"), "   ", f"document.title: Value error, {BLANK}"),
        (("document", "publisher"), "\n", f"document.publisher: Value error, {BLANK}"),
        (
            ("document", "provenance", "title", "source"),
            " ",
            f"provenance.title.source: Value error, {BLANK}",
        ),
    ],
)
def test_required_strings_must_not_be_blank(v21, path, value, expected) -> None:
    _put(v21, path, value)

    assert expected in rejected(v21)


@pytest.mark.parametrize(
    ("filename", "reason"),
    [
        ("dir/FM 3-0.pdf", "not a path"),
        ("dir\\FM 3-0.pdf", "not a path"),
        ("/FM 3-0.pdf", "not a path"),
        (".", "not a valid file name"),
        ("..", "not a valid file name"),
        ("FM\x003-0.pdf", "not a valid file name"),
    ],
)
@pytest.mark.parametrize("field", [("filename",), ("document", "filename")])
def test_filenames_must_be_bare_file_names(v21, field, filename, reason) -> None:
    _put(v21, field, filename)

    message = rejected(v21)

    assert f"{'.'.join(field)}: Value error" in message and reason in message


@pytest.mark.parametrize("label", [" 1-1", "1-1 ", "\t1-1"])
def test_printed_label_must_be_trimmed(v21, label) -> None:
    v21["pages"][1]["printed_page"]["label"] = label  # not normalized

    assert "printed_page.label: Value error, must not have leading" in rejected(v21)


def test_free_text_and_nulls_stay_unrestricted(v21) -> None:
    v21["pages"][0]["markdown"] = ""
    v21["pages"][0]["page_boxes"] = []
    v21["pages"][1]["toc_items"] = [{"level": 1, "title": "  ", "page_number": 1}]
    v21["document"]["warnings"] = ["", "  "]
    v21["document"]["provenance"]["title"]["raw"] = " "
    v21["metadata"] = {"author": "  ", "subject": "", "keywords": None}
    v21["filename"] = v21["document"]["filename"] = "  FM 3-0 .pdf"  # spaces inside
    v21["document"]["document_id"] = "fm-3-0"

    model = validate_checkpoint(v21)

    assert model.filename == "  FM 3-0 .pdf"  # validated, never rewritten
    assert model.pages[0].markdown == ""


# L-1 ----------------------------------------------------------------------


def test_untrusted_values_are_bounded_and_escaped(v20) -> None:
    v20["x" * 1_000_000] = 1
    v20["evil\nkey\x1b[31m "] = 2
    v20["schema_version"] = "2.0"

    message = rejected(v20)

    assert len(message) < 1000
    assert "...[truncated]" in message
    assert "\x1b" not in message and " " not in message
    assert "evil\\x0akey\\x1b[31m\\u2028" in message
    lines = message.splitlines()
    assert len(lines) == 3 and all(line.startswith("  ") for line in lines[1:])


def test_many_long_problems_stay_bounded(v20) -> None:
    for number in range(50):
        v20[f"{number}-" + "y" * 50_000] = number

    message = rejected(v20)

    assert "(50 problems found" in message and "... and 30 more" in message
    assert len(message) < MAX_REPORTED_ERRORS * 500


def test_unsupported_version_value_is_bounded(v20) -> None:
    v20["schema_version"] = "9" * 1_000_000

    assert len(rejected(v20)) < 1000


# L-2 ----------------------------------------------------------------------


def test_one_bad_offset_does_not_cascade_into_overlaps(v21) -> None:
    v21["pages"][1]["page_boxes"][0]["pos"] = [0, 10**9]  # 4 valid boxes follow

    message = rejected(v21)

    assert "(1 problem found)" in message
    assert "outside Markdown" in message and "overlap" not in message


def test_real_overlap_after_valid_box_is_still_reported(v21) -> None:
    boxes = v21["pages"][1]["page_boxes"]
    boxes[1]["pos"][0] = boxes[0]["pos"][1] - 1

    assert "overlap the previous box" in rejected(v21)


# L-3 ----------------------------------------------------------------------


def test_top_level_mapping_is_accepted(v20) -> None:
    assert isinstance(validate_checkpoint(MappingProxyType(v20)), ExtractionFileV20)
    assert ExtractionResult.from_dict(MappingProxyType(v20)).total_pages == 3


def test_nested_non_dict_mapping_is_reported_with_location(v20) -> None:
    v20["extractor"] = MappingProxyType(v20["extractor"])

    assert "extractor: Input should be a valid dictionary" in rejected(v20)


def test_surrogate_in_non_json_data_is_still_located(v20) -> None:
    # Python data that json.dumps cannot serialize skips the fast pre-check
    # and goes straight to the precise walk.
    v20["extractor"] = MappingProxyType({**v20["extractor"], "name": "x\ud800"})

    message = rejected(v20)

    assert "extractor.name: contains a lone surrogate" in message
    assert "extractor: Input should be a valid dictionary" in message
