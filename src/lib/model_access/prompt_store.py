"""Prompt store backed by the database-native ``prompt`` namespace.

Reads ``templates/prompts/*.md`` files with YAML frontmatter and resolves ``{{block}}``
includes from ``templates/prompts/_blocks/*.md``.
"""

from __future__ import annotations

from contextlib import suppress
from functools import cached_property
import logging
from pathlib import Path
import re
from typing import TYPE_CHECKING

import yaml

import config
from lib.storage.data_store import (
    ABSENT,
    DataStore,
    StorageConflictError,
    StorageNotFoundError,
    create_text,
    overwrite_text,
    read_text_or,
)
from lib.storage.storage_namespace import PROMPT

if TYPE_CHECKING:
    from collections.abc import Iterator

log = logging.getLogger(__name__)

_FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n?", re.DOTALL)
_INCLUDE_RE = re.compile(r"\{\{(\S+?)\}\}")
ORDER_KEY = f"{PROMPT}/_order"


def _parse_frontmatter(raw: str) -> tuple[dict[str, object], str]:
    """Return (metadata-dict, body) from a markdown-with-frontmatter string."""
    m = _FRONTMATTER_RE.match(raw)
    if not m:
        return {}, raw
    try:
        meta = yaml.safe_load(m.group(1)) or {}
    except yaml.YAMLError:
        meta = {}
    if not isinstance(meta, dict):
        meta = {}
    return meta, raw[m.end() :]


def seed_prompts(store: DataStore) -> None:
    """Initialize editable prompts once from the shipped defaults.

    An existing collection is authoritative, including deleted prompts. Defaults
    remain source assets; all subsequent editor writes go to persistent storage.
    The files appear at once: `lib.machine_sync.settings_sync` takes one missing from the collection for a deleted one.
    """
    source = config.TEMPLATES / "prompts"
    if not source.is_dir() or store.exists(PROMPT):
        return
    keys = {path: f"{PROMPT}/{path.relative_to(source).as_posix()}" for path in source.rglob("*")}
    # Another host's prompts may have arrived since the check above: they stay, the exchange brings the rest
    with suppress(StorageConflictError):
        store.apply([(key, path.read_bytes(), ABSENT) for path, key in keys.items() if path.is_file()], [])
    # The folders outlive their last prompt, so an emptied collection is not seeded again
    for key in (PROMPT, *(key for path, key in keys.items() if path.is_dir())):
        store.mkdir(key)


class PromptNameConflict(Exception):
    """Another prompt already has the slug of the new one."""


class PromptStore:
    """Reads, resolves, and manages stored prompt definitions. The library is read on first use."""

    def __init__(self, data_store: DataStore) -> None:
        self._store = data_store

    @staticmethod
    def _key(slug: str) -> str:
        return f"{PROMPT}/{slug}.md"

    @cached_property
    def _order(self) -> list[str]:
        order = read_text_or(self._store, ORDER_KEY)
        return order.split() if order is not None else []

    @cached_property
    def _block_cache(self) -> dict[str, str]:
        return {stem: raw.strip() for stem, raw in self._md_entries(f"{PROMPT}/_blocks")}

    @cached_property
    def _prompt_cache(self) -> dict[str, str]:
        """Resolved text by prompt name."""
        return {str(meta.get("name", stem)): self._resolve(body).strip() for _, stem, meta, body in self._ranked_prompts()}

    def _rank(self, stem: str) -> tuple:
        """Sort key: position in the ``_order`` manifest; unlisted prompts fall to the end, alphabetical."""
        return (0, self._order.index(stem)) if stem in self._order else (1, stem.lower())

    def _md_entries(self, prefix: str) -> Iterator[tuple[str, str]]:
        """Yield `(stem, raw text)` of every `.md` file directly under *prefix*, ordered by key, read in one round trip."""
        keys = sorted(entry.key for entry in self._store.list(prefix) if not entry.is_dir and entry.key.endswith(".md"))
        stored = self._store.read_many(keys)
        for key in keys:
            if key not in stored:
                raise StorageNotFoundError(key)
            yield Path(key).stem, stored[key][0].decode("utf-8")

    def _ranked_prompts(self) -> list[tuple[tuple, str, dict[str, object], str]]:
        """Every prompt as `(rank, stem, frontmatter, body)` in display order."""
        parsed = []
        for stem, raw in self._md_entries(PROMPT):
            meta, body = _parse_frontmatter(raw)
            parsed.append((self._rank(stem), stem, meta, body))
        return sorted(parsed)

    def _resolve(self, body: str) -> str:
        def _repl(m: re.Match[str]) -> str:
            name = m.group(1)
            if name in self._block_cache:
                return self._block_cache[name]
            log.warning("prompt include {{%s}} not found in _blocks/", name)
            return m.group(0)

        return _INCLUDE_RE.sub(_repl, body)

    def prompt_map(self) -> dict[str, str]:
        return dict(self._prompt_cache)

    def blocks(self) -> dict[str, str]:
        return dict(self._block_cache)

    def get_raw(self, slug: str) -> str | None:
        """Return the raw (unresolved) file content for a prompt by filename slug."""
        return read_text_or(self._store, self._key(slug))

    @staticmethod
    def _name(slug: str, content: str) -> str:
        """The name the frontmatter of *content* gives, else *slug*."""
        meta, _ = _parse_frontmatter(content)
        return str(meta.get("name", slug))

    def create(self, slug: str, content: str) -> str:
        """Write a new prompt file, raising PromptNameConflict when *slug* is taken. Returns the resolved name."""
        try:
            create_text(self._store, self._key(slug), content)
        except FileExistsError as exc:
            raise PromptNameConflict(f'A prompt is already stored as "{slug}", choose another name') from exc
        return self._name(slug, content)

    def save(self, slug: str, content: str) -> str:
        """Create or overwrite a prompt file. Returns the resolved name."""
        overwrite_text(self._store, self._key(slug), content)
        return self._name(slug, content)

    def delete(self, slug: str) -> bool:
        key = self._key(slug)
        if not self._store.exists(key):
            return False
        self._store.delete(key)
        if slug in self._order:
            self.set_order([s for s in self._order if s != slug])
        return True

    def set_order(self, slugs: list[str]) -> None:
        """Persist the prompt display order. Slugs not listed fall to the end, alphabetical."""
        overwrite_text(self._store, ORDER_KEY, "\n".join(slugs) + "\n")

    def list_prompts(self) -> list[dict[str, object]]:
        """Return metadata for all prompts (for the UI)."""
        return [
            {
                "slug": stem,
                "name": meta.get("name", stem),
                "includes": _INCLUDE_RE.findall(body),  # derived from body, not frontmatter
            }
            for _, stem, meta, body in self._ranked_prompts()
        ]
