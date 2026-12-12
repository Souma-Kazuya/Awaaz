"""Loads official government scheme fact sheets from the data/ directory."""

from functools import lru_cache
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"


@lru_cache(maxsize=1)
def load_knowledge_base() -> str:
    """Read all markdown fact sheets in data/ and return them as one context string."""
    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Knowledge base directory not found: {DATA_DIR}")

    md_files = sorted(DATA_DIR.glob("*.md"))
    if not md_files:
        raise FileNotFoundError(f"No markdown files found in: {DATA_DIR}")

    sections: list[str] = []
    for path in md_files:
        content = path.read_text(encoding="utf-8").strip()
        if content:
            sections.append(content)

    return "\n\n---\n\n".join(sections)
