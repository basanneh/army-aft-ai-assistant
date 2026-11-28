# Army Fitness AI

An unofficial AI-powered Army Fitness Test (AFT)
and Holistic Health and Fitness (H2F) assistant.

> **Disclaimer:** This project is not affiliated with or endorsed by the U.S. Army
> or Department of Defense. Always refer to official Army publications for
> authoritative regulations and scoring standards.

## Project Status

Early development. The repository currently contains the project skeleton and a
configured Python backend environment. Application features are not yet
implemented.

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
│   ├── pyproject.toml      # Dependencies and tool configuration (Ruff, Pytest, Coverage)
│   ├── uv.lock             # Locked dependency versions
│   └── .python-version     # Python version pin (3.12)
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
git clone <repository-url>
cd army-aft-ai-assistant/backend

# Create .venv and install all dependencies (including the dev group) from uv.lock
uv sync
```

`uv sync` reads `.python-version`, installs Python 3.12 if needed, creates
`backend/.venv`, and installs exactly the versions pinned in `uv.lock`.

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

> The `tests/` directory does not exist yet. Until tests are added, `pytest`
> reports that no tests were collected and exits with a non-zero code.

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
