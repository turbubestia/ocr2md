"""Input resolution: wildcard detection and candidate expansion (M1, M2).

A CLI argument is treated as a wildcard pattern only when it contains one of
the glob characters ``*``, ``?``, ``[``. Expansion resolves the pattern
against the directory part of the argument, keeps only files with supported
extensions, and returns candidates sorted by path. The argument's relative
form is preserved so the end-of-run summary can label documents as matched.
"""

from __future__ import annotations

from pathlib import Path

PDF_EXTENSION = ".pdf"
IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png"})
SUPPORTED_EXTENSIONS = IMAGE_EXTENSIONS | {PDF_EXTENSION}

# Characters that turn the CLI argument into a pattern (M1).
WILDCARD_CHARACTERS = frozenset("*?[")


def is_pattern(argument: str) -> bool:
    """True when the argument must be treated as a wildcard pattern (M1)."""
    return any(character in argument for character in WILDCARD_CHARACTERS)


def expand_candidates(pattern: str) -> list[Path]:
    """Resolve a wildcard pattern to sorted candidate file paths (M2).

    Matching is non-recursive and resolved against the pattern's directory
    part. Directories and files with unsupported extensions are ignored
    silently. An empty list means "no matches" — the caller turns that into
    the zero-match error.
    """
    path = Path(pattern)
    parent, name = path.parent, path.name
    if not name or not parent.is_dir():
        return []
    candidates = [
        match
        for match in parent.glob(name)
        if match.is_file() and match.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return sorted(candidates)