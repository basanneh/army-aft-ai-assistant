"""Writes a small synthetic publication for the smoke test (AFT-026).

It uses the unit tests' builders, so it always matches the current schema.
Invented text: not Army guidance, and nothing from a real publication.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

from test_vector_ingestion import make_checkpoint


def main() -> None:
    target = Path(sys.argv[1])
    checkpoint = make_checkpoint(target, number=1)
    shutil.copy(checkpoint.contextual, target / "doc.contextual.json")
    shutil.copy(checkpoint.chunked, target / "doc.chunked.json")


if __name__ == "__main__":
    main()
