"""The embedding runtime must work without PyMuPDF (AFT-011, AFT-047).

* Always: importing the runtime modules in a fresh interpreter loads no PDF
  library, even where one is installed. This guards against a future
  top-level ``import pymupdf`` undoing the separation.
* Opt-in (``AFT_PDF_FREE_ENV=1``): run in an environment *without* the
  ``pdf`` dependency group, this proves the libraries are really absent and
  that checkpoint loading and embedding still work there; with
  ``AFT_EMBEDDING_MODELS=1`` as well, with the real cached model.
* Without the libraries, PDF commands fail with an actionable error.

A technical separation only: it does not settle any licensing question (see
docs/governance/preliminary-licensing-review.md).
"""

import builtins
import importlib.util
import os
import subprocess
import sys

import pytest

PDF_MODULES = ("pymupdf", "pymupdf4llm", "fitz")
RUNTIME_MODULES = (
    "backend.embeddings",
    "backend.embeddings.service",
    "backend.ingestion",
    "backend.ingestion.contextual",
    "backend.ingestion.schema",
    "backend.embedding_experiments.runner",
    "backend.embedding_experiments.__main__",
)


def test_runtime_imports_load_no_pdf_library():
    code = (
        "import importlib, sys\n"
        f"for name in {RUNTIME_MODULES!r}:\n"
        "    importlib.import_module(name)\n"
        f"loaded = sorted(m for m in sys.modules if m.split('.')[0] in {PDF_MODULES!r})\n"
        "print(loaded)\n"
        "raise SystemExit(1 if loaded else 0)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stdout + result.stderr[-2000:]


def _without(monkeypatch, *names: str) -> None:
    """Make ``import name`` fail, as in an environment without the package."""
    for name in names:
        monkeypatch.setitem(sys.modules, name, None)


def test_ingestion_cli_reports_a_missing_pdf_group_cleanly(
    tmp_path, monkeypatch, caplog
):
    from backend.ingestion.__main__ import main

    _without(monkeypatch, "pymupdf", "pymupdf4llm")
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.7")
    assert main([str(pdf), "-o", str(tmp_path / "doc.json")]) == 1
    assert "uv sync --group pdf" in caplog.text
    assert not (tmp_path / "doc.json").exists()


def test_source_page_count_needs_pymupdf_only(monkeypatch):
    from backend.ingestion.pdf_extractor import (
        PDFDependencyError,
        pdf_libraries,
        pymupdf_library,
    )

    pytest.importorskip("pymupdf")
    _without(monkeypatch, "pymupdf4llm")
    assert pymupdf_library().__name__ == "pymupdf"  # metadata's page count works
    with pytest.raises(PDFDependencyError):
        pdf_libraries()  # extraction needs both


@pytest.mark.skipif(
    os.environ.get("AFT_PDF_FREE_ENV") != "1",
    reason="set AFT_PDF_FREE_ENV=1 in an environment without the pdf group",
)
def test_pdf_free_environment_loads_checkpoints_and_embeds(tmp_path):
    from embedding_fakes import DIM
    from test_contextual import contextual
    from test_embedding_service import MARKDOWN, loaded
    from test_segmentation import one_chapter

    from backend.embedding_experiments.runner import load_checkpoint
    from backend.embeddings import EmbeddingService
    from backend.ingestion import save_contextual_json
    from backend.ingestion.pdf_extractor import PDFDependencyError, extract_pdf

    assert all(importlib.util.find_spec(name) is None for name in PDF_MODULES)
    with pytest.raises(PDFDependencyError, match="uv sync --group pdf"):
        extract_pdf(tmp_path / "missing.pdf")

    path = tmp_path / "doc.contextual.json"
    save_contextual_json(contextual(one_chapter(MARKDOWN))[1], path)
    checkpoint = load_checkpoint(path)  # read, hash and fully validated
    service = EmbeddingService.load(loader=lambda spec, *, offline: loaded(spec.key))
    vectors = service.embed_chunks(checkpoint.document.chunks)
    assert vectors.shape == (len(checkpoint.document.chunks), DIM)
    if os.environ.get("AFT_EMBEDDING_MODELS") == "1":  # the real model too
        real = EmbeddingService.load()  # offline, cached pinned model
        vectors = real.embed_chunks(checkpoint.document.chunks)
        assert vectors.shape == (len(checkpoint.document.chunks), 384)
        assert "sentence_transformers" in sys.modules
    assert not any(m.split(".")[0] in PDF_MODULES for m in sys.modules)


def _failing_import(monkeypatch, name: str, error: ImportError) -> None:
    real = builtins.__import__

    def fake(module, *args, **kwargs):
        if module == name:
            raise error
        return real(module, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake)


@pytest.mark.parametrize(
    ("helper", "package"),
    [
        ("pdf_libraries", "pymupdf"),
        ("pdf_libraries", "pymupdf4llm"),
        ("pymupdf_library", "pymupdf"),
    ],
)
def test_missing_pdf_package_is_reported_as_the_missing_group(
    monkeypatch, helper, package
):
    from backend.ingestion import pdf_extractor

    missing = ModuleNotFoundError(f"No module named '{package}'", name=package)
    _failing_import(monkeypatch, package, missing)
    with pytest.raises(pdf_extractor.PDFDependencyError, match="uv sync --group pdf"):
        getattr(pdf_extractor, helper)()


@pytest.mark.parametrize("helper", ["pdf_libraries", "pymupdf_library"])
@pytest.mark.parametrize(
    "error",
    [
        ModuleNotFoundError("No module named 'mupdf_helper'", name="mupdf_helper"),
        ImportError("libmupdf.so.26: undefined symbol: fz_open_document"),
    ],
)
def test_installed_but_broken_pdf_package_keeps_its_own_error(
    monkeypatch, helper, error
):
    from backend.ingestion import pdf_extractor

    _failing_import(monkeypatch, "pymupdf", error)
    with pytest.raises(ImportError) as info:
        getattr(pdf_extractor, helper)()
    assert info.value is error  # not turned into installation instructions
    assert not isinstance(info.value, pdf_extractor.PDFDependencyError)
