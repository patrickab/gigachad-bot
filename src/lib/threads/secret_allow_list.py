"""The owner's file of secrets that agents' tools may use by name without asking; an edit applies at once.

Its lines are `NAME=<value>`, the value literal or a `bw://` or `op://` reference; blank lines and `#` comments are skipped.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import stat

from lib.threads.thread_secrets import fetch_reference

NAME_PATTERN = re.compile(r"[A-Z_][A-Z0-9_]*")
REFERENCE_PREFIXES = ("bw://", "op://")
SHARED_MODE_BITS = stat.S_IRWXG | stat.S_IRWXO


class AllowListRefused(ValueError):
    """The allow-list file is shared with group or others, or holds a malformed line or a repeated name."""


class SecretNameUnknown(LookupError):
    pass


def allow_list_path() -> Path:
    configured = os.environ.get("GIGACHAD_SECRETS_FILE")
    return Path(configured) if configured else Path.home() / ".config" / "gigachad" / "secrets.env"


def allowed_names() -> list[str]:
    return sorted(_read_entries())


def resolve(name: str) -> str:
    """The secret *name* stands for; `SecretUnresolvable` when its reference cannot be fetched now."""
    entries = _read_entries()
    if name not in entries:
        raise SecretNameUnknown(f"{name!r} is not on the secret allow list")
    value = entries[name]
    if value.startswith(REFERENCE_PREFIXES):
        return fetch_reference(value)
    return value


def _read_entries() -> dict[str, str]:
    path = allow_list_path()
    try:
        mode = path.stat().st_mode
    except FileNotFoundError:
        return {}
    if mode & SHARED_MODE_BITS:
        raise AllowListRefused(f"{path} has mode {stat.filemode(mode)}: group and others must have no access (chmod 600)")
    return parse(path.read_text(), path)


def parse(text: str, path: Path) -> dict[str, str]:
    """Every name with its value as written; *path* only names the file in a refusal."""
    # No refusal quotes a line: it may hold a secret.
    entries: dict[str, str] = {}
    for line_number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        name, has_separator, value = stripped.partition("=")
        name, value = name.strip(), value.strip()
        is_well_formed = has_separator and NAME_PATTERN.fullmatch(name) is not None and value != ""
        if not is_well_formed:
            raise AllowListRefused(f"{path} line {line_number}: expected NAME=<value> with NAME matching [A-Z_][A-Z0-9_]*")
        if name in entries:
            raise AllowListRefused(f"{path} line {line_number}: {name} is listed twice")
        entries[name] = value
    return entries
