# Army Fitness AI

An unofficial AI-powered Army Fitness Test (AFT)
and Holistic Health and Fitness (H2F) assistant.

> **Disclaimer:** This project is not affiliated with or endorsed by the U.S. Army
> or Department of Defense. Always refer to official Army publications for
> authoritative regulations and scoring standards.

## Project Status

Early development. The repository contains the project skeleton, a configured
Python backend environment, and a PDF text extraction service (the first stage of
document ingestion). Other application features are not yet implemented.

## Technology Stack

Currently configured in [backend/pyproject.toml](backend/pyproject.toml):

| Area | Tool |
| --- | --- |
| Language | Python 3.12+ |
| Package & environment manager | [uv](https://docs.astral.sh/uv/) (build backend: `uv_build`) |
| Web framework | FastAPI, served with Uvicorn |
| Data validation | Pydantic v2 |
| PDF processing | PyMuPDF (`pymupdf>=2.2,<2.3`), including its bundled PyMuPDF4LLM Markdown and layout engine |
| Testing | Pytest, pytest-cov |
| Linting & formatting | Ruff |
| Notebooks | Jupyter, ipykernel |

The `frontend/` directory is reserved for a future client and contains no code yet.

## Prerequisites

- Git
- [uv](https://docs.astral.sh/uv/getting-started/installation/). It installs and
  manages Python for you, so you don't need a separate Python install.
- Python 3.12 (pinned in [backend/.python-version](backend/.python-version); uv
  fetches it automatically if missing)

## Repository Structure

```text
.
├── backend/                # Python backend (uv project)
│   ├── src/backend/        # Application package
│   │   └── ingestion/      # Document ingestion (PDF text extraction)
│   ├── tests/              # Pytest suite (synthetic PDF fixtures in conftest.py)
│   ├── pyproject.toml      # Dependencies and tool configuration (Ruff, Pytest, Coverage)
│   ├── uv.lock             # Locked dependency versions
│   └── .python-version     # Python version pin (3.12)
├── data/                   # Local data, git-ignored except .gitkeep files
│   ├── raw/                # Source PDFs (place publications here)
│   └── processed/          # Generated outputs such as extraction JSON
├── frontend/               # Reserved for the frontend (empty)
├── notebooks/              # Jupyter notebooks for experiments
├── docs/                   # Project documentation
├── learning-notes/         # Learning and study notes
├── LICENSE                 # MIT License
└── README.md
```

## Python Environment Setup

All backend commands are run from the `backend/` directory.

```bash
git clone https://github.com/basanneh/army-aft-ai-assistant.git
cd army-aft-ai-assistant/backend

# Create .venv and install all dependencies (including the dev group) from uv.lock
uv sync --locked
```

`uv sync --locked` reads `.python-version`, installs Python 3.12 if needed,
creates `backend/.venv`, and installs exactly the versions pinned in `uv.lock`.
`--locked` makes the command fail instead of silently updating `uv.lock` if the
lockfile is out of date with `pyproject.toml`. That keeps every environment
reproducible.

Use `uv run <command>` to run commands inside the environment without activating
it. If you prefer to activate it:

```bash
source .venv/bin/activate      # Linux/macOS
.venv\Scripts\activate         # Windows
```

Verify the setup by running the package entry point:

```bash
uv run backend
# Hello from backend!
```

## Dependency Management

| Task | Command |
| --- | --- |
| Install from the lockfile | `uv sync` |
| Install without dev tools | `uv sync --no-dev` |
| Verify the lockfile is up to date | `uv sync --locked` |
| Add a runtime dependency | `uv add <package>` |
| Add a development dependency | `uv add --dev <package>` |
| Remove a dependency | `uv remove <package>` |

Commit both `pyproject.toml` and `uv.lock` whenever dependencies change.

**Why `pymupdf` is pinned to `>=2.2,<2.3`:** in PyMuPDF 2.x, the `pymupdf4llm`
module that the extractor imports ships inside the `pymupdf` distribution. The
separate `pymupdf4llm` package on PyPI is now an empty, deprecated shim, so it is
not listed as a dependency. The extractor's Markdown, heading levels, and layout
offsets can change between minor releases, so upgrading past 2.2 is a deliberate
step. Re-run the integration tests against a real publication when you upgrade.

## Running Tests

Pytest is configured in `pyproject.toml` to discover `test_*.py` files under
`backend/tests/`. The registered markers are `unit`, `integration`, and `slow`.
Because `--strict-markers` is on, using any other marker fails the run.

```bash
uv run pytest                      # Run all tests
uv run pytest -m unit              # Run only unit tests
uv run pytest -m "not slow"        # Skip slow tests
uv run pytest --cov                # Run with a coverage report
```

Tests marked `integration` run against a real publication and are skipped unless
the `AFT_SAMPLE_PDF` environment variable points to a local PDF:

```bash
AFT_SAMPLE_PDF="../data/raw/ATP 7-22.02.pdf" uv run pytest -m integration
```

Integration tests are also marked `slow`. They extract the whole document once
(about 2.5 minutes for ATP 7-22.02). `uv run pytest -m "not slow"` gives a quick
run.

- **Generic tests** work with any PDF and assume no page count. They check page
  order and numbering, Markdown offsets on every page, and metadata/provenance.
- **Publication-specific tests** run only when `AFT_SAMPLE_PDF` names a
  publication listed in `KNOWN_PUBLICATIONS` (for example, 264 pages and blank page
  263 for `ATP 7-22.02.pdf`). They are skipped for any other PDF. They compare the
  Markdown with native PyMuPDF text of the same page, which serves as a
  *comparison baseline* rather than ground truth. The comparisons cover word recall,
  numeric values, exercise instruction order, headings and captions, and table row
  and column associations.

## PDF Extraction

`backend.ingestion` converts every page of a PDF to Markdown with
[PyMuPDF4LLM](https://pymupdf.readthedocs.io/en/latest/pymupdf4llm/)
(`pymupdf4llm.to_markdown(page_chunks=True)`). The output keeps physical page
numbers (starting at 1) and page order, so later pipeline stages can cite source
pages. For each page it also returns:

- **`page_boxes`:** layout regions with a bounding box, a predicted class (for
  example `section-header`, `text`, `list-item`, `table`, `caption`,
  `page-header`, `page-footer`, `picture`), and `pos`, the `[start, end)` offsets
  of that region in the page's `markdown`. The boxes tile the Markdown end to end.
  Classes come from a layout model, so treat them as **predictions**, not facts.
  For example, ATP 7-22.02's Contents pages are classified as tables.
- **`toc_items`:** the entries of the PDF's embedded outline that point to that
  page. Some PDFs, ATP 7-22.02 among them, have no embedded outline.

The Markdown is stored exactly as generated and never modified, so the `pos`
offsets stay valid. It is not cleaned or chunked. Running headers and footers
stay in the Markdown; their boxes identify them for later cleaning.

**Whole-document extraction:** PyMuPDF4LLM assigns heading levels by comparing
the pages it processes together. The same heading can come out as `#` when a page
is extracted on its own and as `###` in a full run. Pages are therefore always
extracted in one call per document, and re-extracting a single page is not
equivalent.

**Speed:** the layout model takes roughly 0.5 seconds per page (about 2.5 minutes
for ATP 7-22.02, compared with about 2 seconds for plain-text extraction). This
is acceptable because ingestion runs offline.

**OCR is disabled.** PyMuPDF4LLM enables OCR by default whenever an OCR engine
such as Tesseract is installed, which would make results depend on the machine.
The extractor passes `use_ocr=False`, so it reads only the PDF's text layer. A
scanned page with no text layer returns empty Markdown, is reported as blank in
the logs and in `blank_page_numbers`, and stays in the output under its page
number.

**Known source artifacts (ATP 7-22.02):**

- Pages 261 and 264 use fonts with no Unicode mapping, so their text comes out as
  U+FFFD replacement characters (`�`). Native PyMuPDF text is equally unreadable
  there.
- On 14 other pages, bullets drawn with a symbol-font glyph appear as `- �`.

Both are left as-is for a later cleaning story.

Source PDFs belong in `data/raw/` and outputs in `data/processed/`. Both
directories, and all `*.pdf` files, are git-ignored so publications and generated
data are never committed.

### Command line

From `backend/`:

```bash
uv run python -m backend.ingestion "../data/raw/ATP 7-22.02.pdf" \
    --output ../data/processed/atp-7-22-02.json
```

The command logs progress and any pages without extractable text. It exits with
`0` on success. It exits with `1` (after logging one error line) if the PDF is
missing, unreadable, or invalid, or if the output file cannot be written. Output
is written atomically, so a failed run never leaves a truncated JSON file.

### Python API

```python
from backend.ingestion import extract_pdf, save_extraction_json

result = extract_pdf("../data/raw/ATP 7-22.02.pdf")
print(result.total_pages)          # 264
print(result.pages[0].page_number) # 1
print(result.blank_page_numbers)   # pages with no extractable text, e.g. [263]

page = result.pages[75]            # physical page 76
for box in page.page_boxes:
    print(box.category, page.box_text(box)[:40])

save_extraction_json(result, "../data/processed/atp-7-22-02.json")
```

`extract_pdf` returns an immutable `ExtractionResult`:

- `filename`, `total_pages`, `extractor` (`ExtractorInfo`), and `metadata` (a
  read-only mapping of the embedded PDF metadata);
- `pages`, a tuple of `PageText` objects. Each has `page_number`, `markdown`,
  `toc_items` (`TocItem`), `page_boxes` (`LayoutBox`), `is_blank`, and
  `box_text(box)`.

### JSON output

UTF-8, with non-ASCII characters written as-is. This is schema version `2.0`:

```json
{
  "schema_version": "2.0",
  "filename": "ATP 7-22.02.pdf",
  "total_pages": 264,
  "extractor": { "name": "pymupdf4llm", "version": "2.2", "ocr_enabled": false },
  "metadata": { "format": "PDF 1.6", "title": "...", "author": "...", "creationDate": "..." },
  "pages": [
    {
      "page_number": 76,
      "markdown": "**Chapter 5** \n\n#### **4. SWIMMER** \n\n...",
      "toc_items": [ { "level": 1, "title": "...", "page_number": 76 } ],
      "page_boxes": [
        { "index": 0, "class": "page-header", "bbox": [72.0, 37.0, 119.0, 46.0], "pos": [0, 16] }
      ]
    }
  ]
}
```

- `filename` is the file name only, never the full local path.
- `extractor` records which engine produced the content, and how. It is kept
  separate from `metadata`, which holds only the PDF's own embedded fields and
  appears once per document, not per page.
- `bbox` is `[x0, y0, x1, y1]` in PDF points, with the origin at the top-left of
  the page.
- `pos` indexes into that page's `markdown` string:
  `markdown[pos[0]:pos[1]]` is the box's content.
- Blank pages are kept, with `"markdown": ""` and no boxes, so page numbering
  never shifts.

> **Breaking change from the first version (no `schema_version`).** The page
> field `text` (plain text) was renamed to `markdown` and now holds Markdown.
> `schema_version`, `extractor`, `metadata`, `toc_items`, and `page_boxes` were
> added. Old files are not migrated; regenerate them with the CLI.

### Errors

All errors derive from `PDFExtractionError`:

| Exception | Raised when |
| --- | --- |
| `PDFNotFoundError` (also a `FileNotFoundError`) | The path does not exist or is not a file |
| `InvalidPDFError` | The input is not a usable PDF: corrupted, empty, not a PDF, or password-protected |
| `PDFExtractionError` | The file cannot be read (for example, permission denied), the extraction engine failed, or it returned unexpected output |

A valid PDF whose extraction fails raises `PDFExtractionError`, not
`InvalidPDFError`. The original exception is chained as `__cause__` and its
traceback is logged.

The extractor's output is checked before it is accepted. There must be one chunk
per physical page, in order, and every box's offsets must lie within its page's
Markdown. Any violation raises `PDFExtractionError`. A partial or misnumbered
result would break page-accurate citations, so it is never returned.

**Automatic repair:** PyMuPDF (through MuPDF) silently repairs some damaged PDFs
when opening them. For example, it rebuilds a broken cross-reference table. Such a
file opens and extracts without raising an error, so `InvalidPDFError` is raised
only for damage MuPDF cannot repair. Repaired files are not currently flagged. If
a publication's output looks wrong, open it in PyMuPDF and check
`doc.is_repaired`.

## Licensing

This is not legal advice. Get qualified advice before any public deployment.

The project's own code is under the [MIT License](LICENSE). The relevant
dependencies are:

| Dependency | License |
| --- | --- |
| `pymupdf`, which also contains PyMuPDF4LLM, the layout engine, and its ONNX models | **AGPL-3.0**, or a commercial license from Artifex |
| `onnxruntime`, `tabulate`, `pyyaml` | MIT |
| `numpy`, `networkx`, `psutil` | BSD-family |

What this means:

- **MIT code with an AGPL dependency.** The project's own files can stay
  MIT-licensed, because MIT is compatible with the AGPL. But a combined
  application that ships or runs PyMuPDF has to meet the AGPL's terms. Artifex's
  stated position is that applications using PyMuPDF must be AGPL-licensed unless
  a commercial license is bought.
- **Network use.** AGPL §13 requires offering the corresponding source code to
  users who interact with the software over a network. If the deployed application
  includes PyMuPDF, the exact deployed version's source must be available.
- **Already applied before this change.** AFT-003 already depended on PyMuPDF, so
  adopting PyMuPDF4LLM does not change the license situation.
- **The publication.** ATP 7-22.02 is marked "Approved for public release;
  distribution is unlimited". Publications and generated data are still kept out
  of Git.

**Future architectural consideration (not implemented):** ingestion runs offline.
Separating it from the public API runtime, with PyMuPDF only in an ingestion
dependency group or container, would keep AGPL code out of the deployed web
service. Today `pymupdf` is a runtime dependency of the same `backend` package
that will serve the API.

## Linting and Formatting

Ruff handles both linting and formatting. It targets Python 3.12 with an
88-character line length. The enabled rule sets are `E`, `W`, `F`, `I`
(import sorting), `B`, `UP`, and `SIM`, with `E501` ignored.

```bash
uv run ruff check .                # Lint
uv run ruff check . --fix          # Lint and apply safe fixes
uv run ruff format .               # Format
uv run ruff format . --check       # Check formatting without changing files
```

## Jupyter Notebooks

Jupyter and ipykernel are installed with the dev dependencies, so notebooks can
import the `backend` package and its dependencies.

```bash
# From backend/: launch Jupyter using the project environment, opened at the notebooks folder
uv run jupyter lab --notebook-dir=../notebooks
```

To use the project environment from another editor (for example, VS Code), you
can optionally register it as a named kernel:

```bash
uv run python -m ipykernel install --user --name army-aft-backend --display-name "Army AFT (backend)"
```

Then pick the **Army AFT (backend)** kernel, or select `backend/.venv` as the
interpreter directly.

## Environment Variables

The application doesn't read any environment variables yet. A `.env` file is
git-ignored (`.env.example` is allowed) so local secrets are never committed.
When configuration is added, it will be documented here alongside a
`.env.example` template.

## License

Released under the [MIT License](LICENSE).
