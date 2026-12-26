"""Prompt template definitions (AFT-020).

A :class:`PromptTemplate` holds only immutable data: four strings and a
derived ``frozenset`` of variable names. No ``string.Template`` object is
stored or exposed; templates are compiled locally at validation and rendering
time, so callers cannot change a registered definition through shared mutable
state.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from string import Template

from backend.prompts.errors import PromptDefinitionError, as_plain_str

_NAME = re.compile(r"[a-z][a-z0-9_]{0,63}")
_VERSION = re.compile(r"(0|[1-9][0-9]{0,5})\.(0|[1-9][0-9]{0,5})\.(0|[1-9][0-9]{0,5})")


@dataclass(frozen=True, slots=True)
class PromptIdentity:
    """The task name and exact version of a prompt definition. Application
    metadata for evaluation and observability; never sent to the LLM."""

    name: str
    version: str


@dataclass(frozen=True, slots=True)
class PromptTemplate:
    """One immutable, versioned prompt definition.

    The version identifies the complete definition: system and user text
    together. Changing either text requires a new version.

    ``system_template`` is developer text only and may not contain variables;
    write a literal dollar sign as ``$$``. ``user_template`` holds the
    ``$name`` placeholders, and ``required_variables`` is derived from it.
    """

    name: str
    version: str
    system_template: str
    user_template: str
    required_variables: frozenset[str] = field(init=False)

    def __post_init__(self) -> None:
        for attr in ("name", "version", "system_template", "user_template"):
            plain = as_plain_str(getattr(self, attr))
            if plain is None:
                raise PromptDefinitionError(f"prompt {attr} must be a string")
            # Store exact str copies: no subclass state or methods survive.
            object.__setattr__(self, attr, plain)
        if not _NAME.fullmatch(self.name):
            raise PromptDefinitionError(
                "prompt name must be lowercase letters, digits and underscores, "
                "starting with a letter (at most 64 characters)"
            )
        if not _VERSION.fullmatch(self.version):
            raise PromptDefinitionError(
                f"prompt {self.name!r} version must be MAJOR.MINOR.PATCH"
            )
        label = f"prompt {self.name!r} version {self.version!r}"
        system = _compile(self.system_template, f"{label} system template")
        user = _compile(self.user_template, f"{label} user template")
        if system.get_identifiers():
            raise PromptDefinitionError(
                f"{label} system template must not contain variables; "
                "write a literal dollar sign as $$"
            )
        object.__setattr__(
            self, "required_variables", frozenset(user.get_identifiers())
        )

    @property
    def identity(self) -> PromptIdentity:
        return PromptIdentity(name=self.name, version=self.version)


def _compile(source: str, label: str) -> Template:
    if not source.strip():
        raise PromptDefinitionError(f"{label} must not be empty")
    template = Template(source)
    if not template.is_valid():
        raise PromptDefinitionError(
            f"{label} has an invalid placeholder; write a literal dollar sign as $$"
        )
    return template
