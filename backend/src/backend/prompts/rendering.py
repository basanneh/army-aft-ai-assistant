"""Strict, offline prompt rendering (AFT-020).

Rendering uses ``string.Template.substitute`` (never ``safe_substitute``):

- the supplied variables must match the template's variables exactly;
- every value must be a string with a non-whitespace character;
- every value is XML-escaped (``&``, ``<``, ``>``) exactly once, here, so
  supplied text cannot close or open the template's structural tags;
- substitution is a single pass, so ``$name`` text inside a value is never
  substituted again;
- whitespace, newlines and Markdown in values are kept unchanged.

Escaping is structural hygiene, not a complete prompt-injection defense: an
escaped value can still contain persuasive instructions.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from string import Template
from xml.sax.saxutils import escape

from backend.prompts.errors import PromptVariableError, describe
from backend.prompts.templates import PromptIdentity, PromptTemplate

_MAX_LISTED = 5


@dataclass(frozen=True, slots=True)
class RenderedPrompt:
    """A rendered system prompt and user message, with the prompt identity."""

    identity: PromptIdentity
    system: str
    user: str


def render_prompt(
    template: PromptTemplate, variables: Mapping[str, object]
) -> RenderedPrompt:
    """Render ``template`` with ``variables``. Performs no I/O."""
    if not isinstance(template, PromptTemplate):
        raise TypeError("template must be a PromptTemplate")
    if not isinstance(variables, Mapping):
        raise PromptVariableError("prompt variables must be a mapping")

    required = template.required_variables
    supplied = set(variables)
    label = f"prompt {template.name!r} version {template.version!r}"
    problems = []
    missing = required - supplied
    if missing:
        problems.append(f"missing variables {sorted(missing)}")
    unexpected = supplied - required
    if unexpected:
        problems.append(f"unexpected variables {_describe_all(unexpected)}")
    if problems:
        raise PromptVariableError(f"{label}: " + "; ".join(problems))

    escaped: dict[str, str] = {}
    for name in sorted(required):
        value = variables[name]
        if not isinstance(value, str):
            raise PromptVariableError(f"{label}: variable {name!r} must be a string")
        if not value.strip():
            raise PromptVariableError(
                f"{label}: variable {name!r} must not be empty or whitespace-only"
            )
        escaped[name] = escape(str.__str__(value))

    return RenderedPrompt(
        identity=template.identity,
        # No variables: substitute() only turns $$ into $.
        system=Template(template.system_template).substitute({}),
        user=Template(template.user_template).substitute(escaped),
    )


def _describe_all(names: set[object]) -> str:
    described = sorted(describe(name) for name in names)
    shown = ", ".join(described[:_MAX_LISTED])
    extra = len(described) - _MAX_LISTED
    return f"[{shown}{f', and {extra} more' if extra > 0 else ''}]"
