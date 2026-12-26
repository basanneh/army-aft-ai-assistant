"""Typed prompt errors and bounded descriptions of caller-supplied values.

Messages name only developer-controlled identifiers (registered task names,
versions and declared variable names). Caller-supplied values, including
unknown task names, versions and unexpected variable names, are described with
:func:`describe`, which never echoes an unrestricted value. Variable values are
never included in any message.
"""

from __future__ import annotations

import re

_SAFE_TOKEN = re.compile(r"[A-Za-z0-9_.\-]{1,64}")


def describe(value: object) -> str:
    """Return a bounded, safe description of a caller-supplied identifier.

    Short strings made only of letters, digits, ``_``, ``.`` and ``-`` are
    quoted as given. Anything else (other characters, over 64 characters,
    non-strings) is reported without its content.
    """
    if isinstance(value, str) and _SAFE_TOKEN.fullmatch(value):
        return repr(value)
    if isinstance(value, str):
        return f"<unprintable string of length {len(value)}>"
    return f"<{type(value).__name__}>"


class PromptError(Exception):
    """Base class for all prompt template failures."""


class PromptDefinitionError(PromptError):
    """A template or registry definition is invalid: malformed name, version or
    template text, a variable in a system template, a duplicate name/version
    pair, or an invalid default version configuration."""


class PromptNotFoundError(PromptError):
    """The requested prompt task name is not registered."""


class PromptVersionError(PromptError):
    """An explicitly requested version is empty, not a string or unknown.
    There is never a silent fallback to another version."""


class PromptVariableError(PromptError):
    """Rendering variables are missing, unexpected, not strings or blank."""
