"""Pure, dependency-free parsers for Army publication identifiers and labels.

Shared by metadata enrichment (``metadata.py``) and checkpoint validation
(``schema.py``), so the rules that *produce* a value and the rules that
*validate* it are the same code. Moved unchanged from ``metadata.py`` (AFT-005)
to avoid an import cycle; ``metadata.py`` re-exports the public names.
"""

import re
from collections.abc import Mapping
from datetime import datetime
from types import MappingProxyType
from typing import Literal

PrintedPageKind = Literal["roman", "arabic", "chapter", "appendix", "named"]
DatePrecision = Literal["day", "month"]

# Static, well-known Army publication type codes. Used only when the document
# itself does not state the type name; provenance is then "code-map".
PUBLICATION_TYPE_NAMES: Mapping[str, str] = MappingProxyType(
    {
        "ADP": "Army Doctrine Publication",
        "ADRP": "Army Doctrine Reference Publication",
        "AR": "Army Regulation",
        "ATP": "Army Techniques Publication",
        "ATTP": "Army Tactics, Techniques, and Procedures",
        "DA PAM": "Department of the Army Pamphlet",
        "FM": "Field Manual",
        "TC": "Training Circular",
    }
)

_MONTHS = (
    "January|February|March|April|May|June|July|August|September|October|"
    "November|December"
)
EXACT_DATE = re.compile(rf"\b(\d{{1,2}})\s+({_MONTHS})\s+(\d{{4}})\b")
MONTH_YEAR = re.compile(rf"\b({_MONTHS})\s+(\d{{4}})\b")

PUBLICATION_NUMBER = re.compile(
    r"\b(?P<type>ATP|ATTP|ADP|ADRP|FM|AR|TC|DA\s+PAM)\s+"
    r"(?P<num>\d{1,3}(?:-\d{1,3})*(?:\.\d{1,3})?)\b"
)

_LABEL_PATTERNS: tuple[tuple[PrintedPageKind, re.Pattern[str]], ...] = (
    ("chapter", re.compile(r"(\d{1,2})-(\d{1,3})")),
    ("appendix", re.compile(r"([A-Z])-(\d{1,3})")),
    ("named", re.compile(r"([A-Z][A-Za-z]+(?: [A-Z][a-z]+)*)-(\d{1,3})")),
    ("roman", re.compile(r"[ivxlcdm]+|[IVXLCDM]+")),
    ("arabic", re.compile(r"\d{1,4}")),
)

_ROMAN_VALUES = (
    (1000, "m"),
    (900, "cm"),
    (500, "d"),
    (400, "cd"),
    (100, "c"),
    (90, "xc"),
    (50, "l"),
    (40, "xl"),
    (10, "x"),
    (9, "ix"),
    (5, "v"),
    (4, "iv"),
    (1, "i"),
)


def _int_to_roman(value: int) -> str:
    parts = []
    for amount, symbol in _ROMAN_VALUES:
        count, value = divmod(value, amount)
        parts.append(symbol * count)
    return "".join(parts)


def roman_to_int(numeral: str) -> int | None:
    """Convert a canonical roman numeral (any case) to an int, else ``None``.

    Strict: only the canonical form is accepted (``iv``, not ``iiii``), so
    arbitrary letter runs are not mistaken for page numbers.
    """
    lower = numeral.lower()
    if not lower or set(lower) - set("ivxlcdm"):
        return None
    single = {symbol: amount for amount, symbol in _ROMAN_VALUES if len(symbol) == 1}
    total = 0
    for current, following in zip(lower, lower[1:] + " ", strict=True):
        value = single[current]
        total += -value if following != " " and value < single[following] else value
    if not 0 < total < 4000 or _int_to_roman(total) != lower:
        return None
    return total


def parse_label(text: str) -> tuple[PrintedPageKind, str | None, int] | None:
    """Parse a printed page label into ``(kind, prefix, number)``.

    The whole (normalized) text must match one pattern; otherwise ``None``.
    """
    text = text.strip()
    for kind, pattern in _LABEL_PATTERNS:
        match = pattern.fullmatch(text)
        if not match:
            continue
        if kind == "roman":
            number = roman_to_int(text)
            return None if number is None else (kind, None, number)
        if kind == "arabic":
            number = int(text)
            return (kind, None, number) if number > 0 else None
        prefix, number_text = match.groups()
        number = int(number_text)
        return (kind, prefix, number) if number > 0 else None
    return None


def parse_date(text: str) -> tuple[str, DatePrecision] | None:
    """Find a date in ``text``: an exact date if present, else month and year.

    Returns ``(iso_value, precision)``. Precision is preserved: "October 2020"
    -> ``("2020-10", "month")``, never a made-up day. Impossible dates (e.g.
    31 February) are rejected, not coerced, and never demoted to their month.
    """
    invalid_spans = []
    for match in EXACT_DATE.finditer(text):
        try:
            parsed = datetime.strptime(" ".join(match.groups()), "%d %B %Y")
        except ValueError:
            invalid_spans.append(match.span())
            continue
        return parsed.strftime("%Y-%m-%d"), "day"
    for match in MONTH_YEAR.finditer(text):
        # "February 2020" inside an invalid "31 February 2020" is not a date.
        if any(start <= match.start() < end for start, end in invalid_spans):
            continue
        parsed = datetime.strptime(" ".join(match.groups()), "%B %Y")
        return parsed.strftime("%Y-%m"), "month"
    return None


def parse_publication_number(text: str) -> tuple[str, str] | None:
    """Return ``(type_code, "TYPE number")`` for the first publication number."""
    match = PUBLICATION_NUMBER.search(text)
    if not match:
        return None
    type_code = " ".join(match["type"].split())  # "DA  PAM" -> "DA PAM"
    return type_code, f"{type_code} {match['num']}"


def slugify_identifier(text: str) -> str:
    """``"ATP 7-22.02"`` -> ``"atp-7-22-02"``."""
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
