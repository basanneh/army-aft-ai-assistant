# The API image (AFT-025): CPU only, no PDF libraries, no models, no secrets.
# Built and configured by ../compose.yaml; see the README, "Containers".
#
# Every base image has a tag for readers and a digest, which is what is pulled.

FROM ghcr.io/astral-sh/uv:0.13.10@sha256:a3ea1357342c1a4bf9a0c53a3deb1b55379aefa037338d8113d5771efa01774f AS uv

FROM python:3.12.16-slim-trixie@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76 AS base

FROM base AS build
COPY --from=uv /uv /usr/local/bin/uv
# Compiled now, because the running container cannot write bytecode.
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /build

# Dependencies first: this layer changes only with the lockfile. --locked fails
# if uv.lock does not match pyproject.toml. The default groups are left out
# because "pdf" (PyMuPDF) and "dev" are among them.
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-default-groups --group embeddings --group db \
    --no-install-project

COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-default-groups --group embeddings --group db \
    --no-editable

FROM base
# Nothing is installed at run time, and pip has known vulnerabilities (AFT-026).
# ensurepip holds a second copy. Both stay in the base image's layers, but not in the
# file system of a container.
RUN python -m pip uninstall --yes --quiet --root-user-action=ignore pip \
    && rm -r "$(python -c 'import ensurepip; print(ensurepip.__path__[0])')"
RUN groupadd --gid 10001 app \
    && useradd --uid 10001 --gid app --no-create-home --home-dir /tmp \
       --shell /usr/sbin/nologin app \
    # A new model volume takes its owner from this directory.
    && install -d -o app -g app /models
# Owned by root: the application cannot change its own code.
COPY --from=build /app/.venv /app/.venv
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/models
WORKDIR /app
USER 10001:10001
EXPOSE 8000
# One worker: each one loads its own model and has its own request limit. The
# access log stays off because it records query strings.
CMD ["uvicorn", "--factory", "backend.api.app:create_app", \
     "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
