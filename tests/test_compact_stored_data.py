"""scripts/compact_stored_data.py on a real database: what it shrinks, what it leaves alone, and that a second run finds nothing."""

import json

import pytest

from lib.content.canvas_store import CanvasMutationStore, canonical_snapshot
from lib.content.chat_store import ChatStore
from lib.storage.asset_store import AssetStore
from lib.storage.changes import UserScope
from lib.storage.postgres_data_store import PostgresDataStore
from scripts.compact_stored_data import compact
from tests.support.database import clean_database_fixture, create_user, database_url_fixture, postgres_pool_fixture  # noqa: F401

pytestmark = pytest.mark.usefixtures("clean_database")

INK = [[1.23456, 2.0, 0.123456], [3.999999, 4.5, 0.5]]
CANVAS = {"version": 1, "strokes": [{"points": INK, "color": "red"}, {"id": "named", "points": INK}], "unknown": {"kept": 1.23456}}
FIGURE = {"data": [{"y": [1.5, 2.5]}], "layout": {"title": "Grüße"}}


@pytest.fixture
def scope(postgres_pool) -> UserScope:
    return UserScope(postgres_pool, create_user(postgres_pool, "ink@example.test"))


def _row(scope: UserScope, key: str) -> tuple:
    with scope.connection() as connection:
        return connection.execute(
            "SELECT version, updated_at, meta FROM documents WHERE user_id = %s AND key = %s", (scope.user_id, key)
        ).fetchone()


def test_ink_is_rounded_under_the_ids_open_windows_know(postgres_pool, scope):
    docs = PostgresDataStore(scope)
    content = json.dumps(CANVAS).encode()
    docs.write_bytes("note/ink.canvas", content, meta={"refs": [], "hosts": ["laptop"]})
    docs.write_bytes("note/broken.canvas", b"{")
    known_ids = [stroke["id"] for stroke in canonical_snapshot(content)["strokes"]]
    version, updated_at, _ = _row(scope, "note/ink.canvas")

    dry = compact(postgres_pool, apply=False)
    assert docs.read_bytes("note/ink.canvas")[0] == content
    assert compact(postgres_pool, apply=True) == dry

    snapshot, revision = CanvasMutationStore(scope).snapshot("note/ink.canvas")
    assert [stroke["id"] for stroke in snapshot["strokes"]] == known_ids
    assert [stroke["points"] for stroke in snapshot["strokes"]] == [[[1.23, 2.0, 0.123], [4.0, 4.5, 0.5]]] * 2
    assert (snapshot["strokes"][0]["color"], snapshot["unknown"], revision) == ("red", {"kept": 1.23456}, 0)
    new_version, new_updated_at, meta = _row(scope, "note/ink.canvas")
    assert (new_version, new_updated_at, meta["hosts"], meta["version"]) == (version + 1, updated_at, ["laptop"], new_version)
    assert docs.read_bytes("note/broken.canvas")[0] == b"{"
    assert compact(postgres_pool, apply=True) == {"canvases": (0, 0, 0), "chats": (0, 0, 0)}


def test_figures_move_to_files_that_their_chat_keeps(postgres_pool, scope):
    chats = ChatStore(data_store=PostgresDataStore(scope))
    call = {"id": "1", "name": "sandbox_plot", "detail": {"figure": FIGURE, "script": "fig"}}
    chats.save("plot.json", {"chat_id": "c", "messages": [{"role": "assistant", "content": "Look", "tool_calls": [call]}]})
    chats.save("plain.json", {"chat_id": "p", "messages": [{"role": "user", "content": "Hi"}]})

    assert compact(postgres_pool, apply=True)["chats"][0] == 1

    [message] = chats.load("plot.json")["messages"]
    detail = message["tool_calls"][0]["detail"]
    assert message["content"] == "Look"
    assert set(detail) == {"figureAsset", "script"}
    assert json.loads(AssetStore(scope).read(detail["figureAsset"]).content) == FIGURE
    # The cleanup of sandbox files reads what chats show from here
    [shown] = [meta["sandbox_assets"] for meta in chats.tree_metas().values() if meta["chat_id"] == "c"]
    assert shown == [detail["figureAsset"].rsplit("/", 1)[1]]
