"""Versioned, read-only prompt registry with task-specific defaults (AFT-020)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from types import MappingProxyType

from backend.prompts.errors import (
    PromptDefinitionError,
    PromptNotFoundError,
    PromptVersionError,
    describe,
)
from backend.prompts.templates import PromptTemplate


def _version_key(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


class PromptRegistry:
    """Prompt definitions keyed by task name and version, fixed at construction.

    - Every task needs an explicit default in ``defaults``: there is no global
      default prompt, and the highest version is never chosen automatically.
    - A repeated name/version pair raises instead of overwriting.
    - There is no method to add or replace a definition after construction;
      to change a prompt, register a new version and build a new registry.
    """

    __slots__ = ("_defaults", "_templates")

    _templates: Mapping[str, Mapping[str, PromptTemplate]]
    _defaults: Mapping[str, str]

    def __init__(
        self, templates: Iterable[PromptTemplate], defaults: Mapping[str, str]
    ) -> None:
        by_task: dict[str, dict[str, PromptTemplate]] = {}
        for template in templates:
            if not isinstance(template, PromptTemplate):
                raise PromptDefinitionError(
                    "registry entries must be PromptTemplate instances"
                )
            versions = by_task.setdefault(template.name, {})
            if template.version in versions:
                raise PromptDefinitionError(
                    f"duplicate prompt definition: {template.name!r} "
                    f"version {template.version!r}"
                )
            versions[template.version] = template

        if not isinstance(defaults, Mapping):
            raise PromptDefinitionError("prompt defaults must be a mapping")
        chosen = dict(defaults)
        for task, version in chosen.items():
            if task not in by_task:
                raise PromptDefinitionError(
                    f"default configured for unregistered prompt {describe(task)}"
                )
            if not isinstance(version, str) or version not in by_task[task]:
                raise PromptDefinitionError(
                    f"default version {describe(version)} of prompt {task!r} "
                    "is not registered"
                )
        without_default = sorted(set(by_task) - set(chosen))
        if without_default:
            raise PromptDefinitionError(
                f"prompt {without_default[0]!r} has no default version"
            )

        object.__setattr__(
            self,
            "_templates",
            MappingProxyType(
                {task: MappingProxyType(dict(v)) for task, v in by_task.items()}
            ),
        )
        object.__setattr__(self, "_defaults", MappingProxyType(chosen))

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("PromptRegistry is read-only")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("PromptRegistry is read-only")

    def get(self, name: str, version: str | None = None) -> PromptTemplate:
        """Return the exact version requested, or the task's default when
        ``version`` is ``None``. Never falls back to another version."""
        versions = self._versions(name)
        if version is None:
            return versions[self._defaults[name]]
        if not isinstance(version, str):
            raise PromptVersionError("prompt version must be a string or None")
        if not version.strip():
            raise PromptVersionError(
                f"explicit version for prompt {name!r} must not be empty"
            )
        if version not in versions:
            raise PromptVersionError(
                f"prompt {name!r} has no version {describe(version)}"
            )
        return versions[version]

    def tasks(self) -> tuple[str, ...]:
        return tuple(sorted(self._templates))

    def versions(self, name: str) -> tuple[str, ...]:
        """Registered versions of a task, in ascending version order."""
        return tuple(sorted(self._versions(name), key=_version_key))

    def default_version(self, name: str) -> str:
        self._versions(name)
        return self._defaults[name]

    def _versions(self, name: object) -> Mapping[str, PromptTemplate]:
        if not isinstance(name, str) or name not in self._templates:
            raise PromptNotFoundError(f"unknown prompt template {describe(name)}")
        return self._templates[name]
