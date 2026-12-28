"""The stored files of a chat's plots, and what older chats' sandbox runs left behind.

- A plot's figure and the image of its draft are files of their own, content-addressed under `sandbox/assets/`: a chat is sent
  whole on every load and save, so its messages name the file
- Older chats also have records of runs of the retired workspace agent. Nothing writes these any more, they go with their chat
- A stored file stays while a sandbox record names it or a stored chat's messages show it (`lib.content.chat_store`)
"""

from __future__ import annotations

import asyncio
from contextlib import suppress
import hashlib
import json
from typing import Any

from lib.content.chat_store import ChatStore
from lib.content.sandbox_store import SandboxStore
from lib.foundation.file_lock import async_file_lock
from lib.storage.asset_store import AssetStore
from lib.storage.data_store import DataStore, StorageNotFoundError
from lib.storage.storage_namespace import DEFAULT_SANDBOX_SCOPE, sandbox_asset

PLOTLY_MEDIA_TYPE = "application/vnd.plotly.v1+json"
_SCOPES = (DEFAULT_SANDBOX_SCOPE, "workspace_agent", "sandbox_plot")
# Keeps every backend worker from storing a file while another deletes the unused ones.
FILES_LOCK = "sandbox-files"


class SandboxFiles:
    def __init__(self, data_store: DataStore, asset_store: AssetStore) -> None:
        self._data_store = data_store
        self._assets = asset_store

    async def store_figure(self, figure: dict[str, Any]) -> str:
        """Store a Plotly figure and return its key, by which a chat shows and keeps it."""
        return await self._store(json.dumps(figure, separators=(",", ":")).encode(), PLOTLY_MEDIA_TYPE)

    async def store_image(self, png: bytes) -> str:
        """Store the image of a plot's draft and return its key."""
        return await self._store(png, "image/png")

    async def _store(self, content: bytes, mime: str) -> str:
        key = sandbox_asset(hashlib.sha256(content).hexdigest())

        def store() -> None:
            if not self._assets.list(key):
                self._assets.write("sandbox", key, content, mime=mime)

        async with async_file_lock(FILES_LOCK):
            await asyncio.to_thread(store)
        return key

    async def delete_chat_state(self, *, chat_id: str) -> None:
        """Delete the chat's sandbox records and the files nothing uses without them."""
        chat_id = chat_id.strip()
        if not chat_id:
            raise ValueError("chat_id must not be empty")
        for scope in _SCOPES:
            async with async_file_lock(FILES_LOCK):
                # Store IO blocks on Postgres, so it runs off the event loop.
                shas = await asyncio.to_thread(SandboxStore(self._data_store, scope=scope).delete_chat_state, chat_id)
                await asyncio.to_thread(self._delete_unused, shas)

    async def delete_unused_assets(self, shas: set[str]) -> None:
        """Delete the files among *shas* that no sandbox record names and no stored chat shows."""
        async with async_file_lock(FILES_LOCK):
            await asyncio.to_thread(self._delete_unused, shas)

    def _delete_unused(self, shas: set[str]) -> None:
        if not shas:
            return
        for sha256 in self._unused(shas):
            with suppress(StorageNotFoundError):
                self._assets.delete(sandbox_asset(sha256))

    def _unused(self, shas: set[str]) -> set[str]:
        """Those of *shas* that nothing uses, none while a stored chat is unreadable: it could show any of them."""
        shown: set[str] = set()
        for meta in ChatStore(data_store=self._data_store).tree_metas().values():
            if meta is None:
                return set()
            shown.update(meta["sandbox_assets"])
        return shas - shown - SandboxStore(self._data_store).referenced_shas()
