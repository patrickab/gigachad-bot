"""The stored figures of a chat's plots: one file per figure, gone with the last chat that shows it."""

import asyncio
import json

import pytest

from lib.assistant.sandbox_files import FILES_LOCK, SandboxFiles
from lib.content.chat_store import ChatStore
from lib.foundation.file_lock import async_file_lock
from lib.storage.asset_store import AssetStore
from lib.storage.postgres_data_store import PostgresDataStore
from tests.support.database import (  # noqa: F401
    clean_database_fixture,
    data_store_fixture,
    database_url_fixture,
    postgres_pool_fixture,
)


async def test_storing_a_figure_waits_for_another_worker_that_clears_files(data_store: PostgresDataStore) -> None:
    assets = AssetStore(data_store._scope)
    async with async_file_lock(FILES_LOCK):
        storing = asyncio.create_task(SandboxFiles(data_store, assets).store_figure({"data": []}))
        finished, _ = await asyncio.wait({storing}, timeout=0.5)
        assert not finished

    assert assets.stat(await storing) is not None


@pytest.mark.parametrize("name", ["show_plot", "sandbox_plot"])
async def test_a_stored_figure_goes_with_the_last_chat_that_shows_it(data_store: PostgresDataStore, name: str) -> None:
    assets = AssetStore(data_store._scope)
    files = SandboxFiles(data_store, assets)
    figure = {"data": [{"type": "bar"}]}
    key = await files.store_figure(figure)
    assert await files.store_figure(figure) == key
    assert json.loads(assets.read(key).content) == figure

    shown = {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "name": name, "detail": {"figureAsset": key}}]}
    ChatStore(data_store=data_store).save("c.json", {"chat_id": "c", "messages": [shown]})
    sha256 = key.rsplit("/", 1)[1]
    await files.delete_unused_assets({sha256})
    assert assets.stat(key) is not None

    ChatStore(data_store=data_store).delete("c.json")
    await files.delete_unused_assets({sha256})
    assert assets.stat(key) is None
