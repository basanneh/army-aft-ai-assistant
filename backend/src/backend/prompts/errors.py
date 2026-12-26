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

_BUILTIN_TYPE_NAMES: dict[type, str] = {
    t: t.__name__
    for t in (int, float, complex, bool, bytes, bytearray, list, tuple, dict, set)
}
_BUILTIN_TYPE_NAMES[type(None)] = "NoneType"


def as_plain_str(value: object) -> str | None:
    """Return ``value`` as an exact built-in ``str``, or ``None`` if it is not
    a string.

    Uses ``type()``, which cannot be faked by overriding ``__class__``, and
    ``str.__str__``, which copies the characters without calling any method
    a ``str`` subclass defines (``__str__``, ``__repr__``, ``__len__``,
    ``__eq__``, ``__hash__``...). Every caller-supplied string is normalized
    with it before being checked, compared or described.
    """
    if issubclass(type(value), str):
        return str.__str__(value)  # type: ignore[arg-type]
    return None


def describe(value: object) -> str:
    """Return a bounded, safe description of a caller-supplied identifier.

    Short strings made only of letters, digits, ``_``, ``.`` and ``-`` are
    quoted as given. Other strings are reported by length only, built-in
    non-strings by type name only, and anything else as ``<non-string value>``.
    No caller-defined method is ever invoked.
    """
    text = as_plain_str(value)
    if text is not None:
        if _SAFE_TOKEN.fullmatch(text):
            return repr(text)
        return f"<unprintable string of length {len(text)}>"
    name = _BUILTIN_TYPE_NAMES.get(type(value))
    return f"<{name}>" if name is not None else "<non-string value>"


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
