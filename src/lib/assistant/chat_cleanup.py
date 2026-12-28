"""Deletes what deleted chats leave behind: uploads, derived data and sandbox files."""

import asyncio
from collections.abc import Callable
import logging

from lib.assistant.sandbox_files import SandboxFiles
from lib.content.references import References, Released

log = logging.getLogger(__name__)


class ChatCleanup:
    def __init__(self, references: References, sandbox: SandboxFiles) -> None:
        self._references = references
        self._sandbox = sandbox

    async def after[T](self, run: Callable[[Released], T]) -> T:
        """Run *run*, which deletes chats and records them in the `Released` it gets, then clean up after them.

        A failing *run* cleans up nothing. A failure with sandbox files is only logged: the chats are gone by then.
        """
        released = Released()
        result = await asyncio.to_thread(run, released)
        await asyncio.to_thread(self._references.release, released)
        for chat_id, _ in released.chats:
            try:
                await self._sandbox.delete_chat_state(chat_id=chat_id)
            except Exception:
                log.exception("sandbox cleanup failed for chat %s after history deletion", chat_id)
        # A merged branch's records are gone already, so only the messages of the deleted chats still name its files.
        if released.sandbox_assets:
            try:
                await self._sandbox.delete_unused_assets(released.sandbox_assets)
            except Exception:
                log.exception("sandbox file cleanup failed after history deletion")
        return result
