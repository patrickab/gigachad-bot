"""The document and asset stores in memory (package storage)."""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
import hashlib
from pathlib import Path
from typing import Any

from lib.storage.data_store import ABSENT, Entry, Revision, StorageConflictError, StorageNotFoundError


class MemoryDataStore:
    """Document store over a dict: revisions are content hashes and enforced, listing ignores depth."""

    def __init__(self) -> None:
        self._documents: dict[str, bytes] = {}
        self._modified: dict[str, datetime] = {}

    def read_bytes(self, key: str) -> tuple[bytes, Revision]:
        try:
            content = self._documents[key]
        except KeyError as exc:
            raise StorageNotFoundError(key) from exc
        return content, Revision(hashlib.sha256(content).hexdigest())

    def read_many(self, keys: Iterable[str]) -> dict[str, tuple[bytes, Revision]]:
        return {key: self.read_bytes(key) for key in keys if key in self._documents}

    def _require_revision(self, key: str, expected: Revision | None) -> None:
        current = self.read_bytes(key)[1] if key in self._documents else ABSENT
        if expected is not None and current != expected:
            raise StorageConflictError(key)

    def write_bytes(
        self, key: str, content: bytes, *, expected: Revision | None = None, meta: dict[str, Any] | None = None
    ) -> Revision:
        del meta
        self._require_revision(key, expected)
        self._documents[key] = content
        self._modified[key] = datetime.now(UTC)
        return Revision(hashlib.sha256(content).hexdigest())

    def create_bytes(self, key: str, content: bytes) -> Revision:
        if key in self._documents:
            raise FileExistsError(key)
        return self.write_bytes(key, content)

    def apply(
        self, writes: list[tuple[str, bytes, Revision | None]], deletes: list[str], *,
        meta: dict[str, dict[str, Any]] | None = None, expected_deletes: dict[str, Revision] | None = None,
        continued: dict[str, Revision] | None = None,
    ) -> list[Revision]:
        del meta, continued
        for key, _content, expected in writes:
            self._require_revision(key, expected)
        for key, expected in (expected_deletes or {}).items():
            self._require_revision(key, expected)
        revisions = [self.write_bytes(key, content, expected=expected) for key, content, expected in writes]
        for key in deletes:
            self.delete(key)
        return revisions

    def list(self, prefix: str = "", *, recursive: bool = False) -> list[Entry]:
        del recursive
        scope = f"{prefix}/" if prefix else ""
        return [
            Entry(key=key, is_dir=False, size=len(value), modified=self._modified.get(key))
            for key, value in self._documents.items()
            if key.startswith(scope)
        ]

    def exists(self, key: str) -> bool:
        return key in self._documents

    def is_file(self, key: str) -> bool:
        return key in self._documents

    def stat(self, key: str) -> Entry | None:
        if key in self._documents:
            content, revision = self.read_bytes(key)
            return Entry(key, is_dir=False, size=len(content), revision=revision, modified=self._modified.get(key))
        is_implied_directory = any(existing.startswith(f"{key}/") for existing in self._documents)
        return Entry(key, is_dir=True) if is_implied_directory else None

    def mkdir(self, key: str) -> None:
        del key

    def delete(self, key: str, *, recursive: bool = False) -> None:
        del recursive
        for existing in [k for k in self._documents if k == key or k.startswith(f"{key}/")]:
            del self._documents[existing]


@dataclass
class StoredAsset:
    logical_path: str
    content: bytes
    kind: str
    mime: str | None

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.content).hexdigest()


class MemoryAssetStore:
    """Asset store over a dict keyed by logical path, recording every key it is asked to read."""

    def __init__(self) -> None:
        self.assets: dict[str, StoredAsset] = {}
        self.read_keys: list[str] = []

    def read(self, key: str) -> StoredAsset:
        self.read_keys.append(key)
        try:
            return self.assets[key]
        except KeyError as exc:
            raise StorageNotFoundError(key) from exc

    def stat(self, key: str) -> StoredAsset | None:
        return self.assets.get(key)

    def list(self, prefix: str = "", *, kind: str | None = None) -> list[StoredAsset]:
        return [asset for key, asset in self.assets.items() if key.startswith(prefix) and kind in (None, asset.kind)]

    def write(self, kind: str, key: str, content: bytes, *, mime: str | None = None) -> StoredAsset:
        self.assets[key] = StoredAsset(key, content, kind, mime)
        return self.assets[key]

    def delete(self, key: str) -> None:
        self.assets.pop(key, None)

    def mirror(self, asset: StoredAsset, root: Path) -> None:
        """Nextcloud mirroring is out of scope for in-memory tests."""


class MirroringAssets(MemoryAssetStore):
    """Writes mirrors to disk like `AssetStore.mirror`."""

    def mirror(self, asset, root):
        path = root.joinpath(*asset.logical_path.split("/"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(asset.content)
        return path
