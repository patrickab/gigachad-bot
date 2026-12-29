"""The document and asset stores in memory, and hooks that let a competing action run amid a store's calls."""

from collections.abc import Callable, Iterable
from datetime import UTC, datetime
import hashlib
from pathlib import Path
from threading import Thread
from typing import Any
from uuid import uuid4

import pytest

from lib.foundation.mime import mime_for
from lib.storage.asset_store import Asset, AssetStore
from lib.storage.data_store import ABSENT, Entry, Revision, StorageConflictError, StorageNotFoundError


def compete_once(
    monkeypatch: pytest.MonkeyPatch, store: object, methods: tuple[str, ...], competing_action: Callable[[], object], *,
    is_moment: Callable[..., bool] = lambda *_: True, is_after: bool = False,
) -> None:
    """Run *competing_action* once, at the next call of one of *methods* whose positional arguments *is_moment* accepts.

    It runs right before that call, or with *is_after* right after it, also when the call raises.
    """
    pending = [competing_action]

    def compete_if_due(args: tuple[object, ...]) -> None:
        if pending and is_moment(*args):
            pending.pop()()

    def hooked(call: Callable[..., Any]) -> Callable[..., Any]:
        def run(*args: object, **kwargs: object) -> object:
            if not is_after:
                compete_if_due(args)
            try:
                return call(*args, **kwargs)
            finally:
                if is_after:
                    compete_if_due(args)
        return run

    for method in methods:
        monkeypatch.setattr(store, method, hooked(getattr(store, method)))


def write_as_the_replacement_arrives(monkeypatch: pytest.MonkeyPatch, assets: AssetStore, replacement: Thread) -> None:
    """Start *replacement* right before the next write of extracted markdown."""
    def arrive() -> None:
        replacement.start()
        replacement.join(timeout=0.5)  # ends early unless the store keeps it out

    compete_once(monkeypatch, assets, ("write",), arrive, is_moment=lambda kind, *_: kind == "mineru_markdown")


class MemoryDataStore:
    """Document store in memory. It enforces revisions, lists every depth and keeps no meta."""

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


class StoredAsset(Asset):
    """An asset as the store would hold it for *content*."""

    def __init__(self, logical_path: str, content: bytes, kind: str, mime: str | None) -> None:
        super().__init__(
            id=uuid4(),
            kind=kind,
            logical_path=logical_path,
            mime=mime or mime_for(logical_path),
            sha256=hashlib.sha256(content).hexdigest(),
            size_bytes=len(content),
            version=1,
            content=content,
        )


class MemoryAssetStore(AssetStore):
    """Asset store in memory. `read_keys` holds every key it was asked to read."""

    def __init__(self) -> None:
        self.assets: dict[str, Asset] = {}
        self.read_keys: list[str] = []

    def read(self, logical_path: str) -> Asset:
        self.read_keys.append(logical_path)
        try:
            return self.assets[logical_path]
        except KeyError as exc:
            raise StorageNotFoundError(logical_path) from exc

    def stat(self, logical_path: str) -> Asset | None:
        return self.assets.get(logical_path)

    def list(self, prefix: str = "", *, kind: str | None = None) -> list[Asset]:
        return [asset for key, asset in self.assets.items() if key.startswith(prefix) and kind in (None, asset.kind)]

    def write(self, kind: str, logical_path: str, content: bytes, *, mime: str | None = None) -> Asset:
        self.assets[logical_path] = StoredAsset(logical_path, content, kind, mime)
        return self.assets[logical_path]

    def delete(self, logical_path: str) -> None:
        self.assets.pop(logical_path, None)

    def mirror(self, asset: Asset, root: Path) -> Path:
        """Write nothing, only answer where the copy would lie."""
        return root / asset.logical_path


class MirroringAssets(MemoryAssetStore):
    """Writes mirrors to disk like `AssetStore.mirror`."""

    def mirror(self, asset, root):
        path = root.joinpath(*asset.logical_path.split("/"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(asset.content)
        return path
