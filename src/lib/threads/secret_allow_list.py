"""The owner's allow list of secrets genai-host's tools may use by name, without asking (contract gigachad-tool-server).

- File `${GIGACHAD_SECRETS_FILE:-~/.config/gigachad/secrets.env}`, outside every repository; missing = empty list;
  re-read on every use, so an edit applies at once
- Lines `NAME=<value>`, blank lines and `#` comments skipped; a value starting `bw://` or `op://` is a reference
  fetched at use through `lib.threads.thread_secrets.fetch_reference`, anything else is the literal value
- A file group or others may read or write, a malformed line or a repeated name refuses the whole file
  (`AllowListRefused`); its message names the file and the line number or mode, never a line's text (it may hold a value)
- Role restrictions are genai-host's: this module knows every allow-listed name
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import stat

from lib.threads.thread_secrets import fetch_reference

NAME_PATTERN = re.compile(r"[A-Z_][A-Z0-9_]*")
REFERENCE_PREFIXES = ("bw://", "op://")
# Group and other permission bits: the file holds literal secrets, only its owner may touch it.
SHARED_MODE_BITS = stat.S_IRWXG | stat.S_IRWXO


class AllowListRefused(ValueError):
    """The allow-list file is shared with group or others, or holds a malformed line or a repeated name."""


class SecretNameUnknown(LookupError):
    """The name is not on the allow list."""


def allow_list_path() -> Path:
    configured = os.environ.get("GIGACHAD_SECRETS_FILE")
    return Path(configured) if configured else Path.home() / ".config" / "gigachad" / "secrets.env"


def allowed_names() -> list[str]:
    """The allow list's names, sorted."""
    return sorted(_read_entries())


def resolve(name: str) -> str:
    """The value of the allow-listed *name*: its literal, or its reference fetched now (`SecretUnresolvable`)."""
    entries = _read_entries()
    if name not in entries:
        raise SecretNameUnknown(f"{name!r} is not on the secret allow list")
    value = entries[name]
    if value.startswith(REFERENCE_PREFIXES):
        return fetch_reference(value)
    return value


def _read_entries() -> dict[str, str]:
    """Every name with its value as written (literal or reference)."""
    path = allow_list_path()
    try:
        mode = path.stat().st_mode
    except FileNotFoundError:
        return {}
    if mode & SHARED_MODE_BITS:
        raise AllowListRefused(f"{path} has mode {stat.filemode(mode)}: group and others must have no access (chmod 600)")
    return parse(path.read_text(), path)


def parse(text: str, path: Path) -> dict[str, str]:
    """The entries of an allow list's *text*; *path* only names the file in a refusal."""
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
