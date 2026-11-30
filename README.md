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
| PDF processing | PyMuPDF |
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

The generic integration test works with any PDF. It checks only that every page
is extracted, in order, and numbered from 1, and it assumes no page count. A
second test verifies the page count of known publications, such as 264 pages for
`ATP 7-22.02.pdf`. It runs only when `AFT_SAMPLE_PDF` names one of them and is
skipped for any other PDF.

## PDF Extraction

`backend.ingestion` extracts raw text from every page of a PDF using
[PyMuPDF](https://pymupdf.readthedocs.io/). It preserves physical page numbers
(starting at 1) and page order, so later pipeline stages can cite source pages.
Text is returned exactly as extracted. It is not cleaned or chunked.

**Scanned pages:** extraction reads the PDF's text layer and does not perform OCR.
A scanned page with no text layer (just an image of the page) returns no
extractable text. Its `text` is empty or whitespace-only, it is reported as blank
in the logs and in `blank_page_numbers`, and it stays in the output under its page
number.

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

save_extraction_json(result, "../data/processed/atp-7-22-02.json")
```

`extract_pdf` returns an immutable `ExtractionResult` (`filename`, `total_pages`,
`pages`). Each page is a `PageText` (`page_number`, `text`, `is_blank`).

### JSON output

UTF-8, with non-ASCII characters written as-is:

```json
{
  "filename": "ATP 7-22.02.pdf",
  "total_pages": 264,
  "pages": [
    { "page_number": 1, "text": "Extracted page content" }
  ]
}
```

`filename` is the file name only, never the full local path. Blank pages are kept
with their raw (whitespace-only) text so page numbering never shifts.

### Errors

All errors derive from `PDFExtractionError`:

| Exception | Raised when |
| --- | --- |
| `PDFNotFoundError` (also a `FileNotFoundError`) | The path does not exist or is not a file |
| `PDFExtractionError` | The file exists but cannot be read (for example, permission denied) |
| `InvalidPDFError` | The file is corrupted, empty, not a PDF, password-protected, or a page fails to extract |

If any page fails, the whole document fails. A partial result would break
page-accurate citations.

**Automatic repair:** PyMuPDF (through MuPDF) silently repairs some damaged PDFs
when opening them. For example, it rebuilds a broken cross-reference table. Such a
file opens and extracts without raising an error, so `InvalidPDFError` is raised
only for damage MuPDF cannot repair. Repaired files are not currently flagged. If
a publication's output looks wrong, open it in PyMuPDF and check
`doc.is_repaired`.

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
