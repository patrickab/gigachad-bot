"""Turns text into slugs and checks names that become part of a path."""

import re


def slugify(text: str, fallback: str = "item") -> str:
    """*text* in lowercase words joined by single dashes, 64 characters at most, *fallback* when nothing is left."""
    s = re.sub(r"[^\w\s-]", "", text.lower()).strip()
    s = re.sub(r"[-\s]+", "-", s)
    return (s or fallback)[:64]


def segment(name: str) -> str:
    """*name* unchanged when it is one visible path segment, else ValueError."""
    invalid = any(ord(character) < 32 or character in "/\\" for character in name)
    if not name or invalid or name in {".", ".."} or name.startswith("."):
        raise ValueError(f"Invalid name: {name!r}")
    return name

