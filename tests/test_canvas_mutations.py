"""Focused PostgreSQL coverage for canvas mutation sequencing and delivery."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from threading import Barrier
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from psycopg import Cursor
from psycopg_pool import ConnectionPool
import pytest

from backend.routes.canvases import follow_canvas, router, stream_batches, submit_mutations
from backend.routes.deps import get_canvas_store
from backend.routes.schemas import CanvasMutationBatchRequest
from backend.sync import ChangeBroker
from lib.canvas_store import CanvasMutation, CanvasMutationStore, InvalidCanvasSnapshot
from lib.changes import UserScope
from lib.db_schema import SCHEMA_DIRECTORY
from tests.conftest import create_user

pytestmark = pytest.mark.usefixtures("clean_database")


def _canvas(pool: ConnectionPool, user_id: UUID, key: str, content: bytes | dict) -> None:
    with pool.connection() as connection:
        connection.execute(
            "INSERT INTO documents (user_id, key, content) VALUES (%s, %s, %s)",
            (user_id, key, content if isinstance(content, bytes) else json.dumps(content).encode()),
        )


def _stored(pool: ConnectionPool, user_id: UUID, key: str) -> bytes:
    with pool.connection() as connection:
        return bytes(connection.execute(
            "SELECT content FROM documents WHERE user_id = %s AND key = %s", (user_id, key)
        ).fetchone()[0])


def _text(text: str) -> CanvasMutation:
    return CanvasMutation(uuid4(), "upsert", "text", str(uuid4()), {"x": 1, "y": 2, "width": 240, "height": 80, "text": text})


EMPTY = {"version": 1, "frames": [], "strokes": [], "attachments": [], "texts": []}


def test_blank_canvas_reads_empty_and_accepts_its_first_mutation(postgres_pool):
    user_id = create_user(postgres_pool, "blank@example.test")
    key = "notes/blank.canvas"
    _canvas(postgres_pool, user_id, key, b"")
    store = CanvasMutationStore(UserScope(postgres_pool, user_id))
    mutation = _text("first")

    assert store.snapshot(key) == (EMPTY, 0)
    assert store.apply(key, [mutation]) == 1
    assert store.snapshot(key) == ({**EMPTY, "texts": [{**mutation.value, "id": mutation.entity_id}]}, 1)


def test_malformed_canvas_fails_closed_on_read_and_write(postgres_pool):
    user_id = create_user(postgres_pool, "malformed@example.test")
    key = "notes/malformed.canvas"
    _canvas(postgres_pool, user_id, key, b"{")
    store = CanvasMutationStore(UserScope(postgres_pool, user_id))

    with pytest.raises(InvalidCanvasSnapshot):
        store.snapshot(key)
    with pytest.raises(InvalidCanvasSnapshot):
        store.apply(key, [_text("never written")])
    assert _stored(postgres_pool, user_id, key) == b"{"


def test_retried_mutations_are_acknowledged_at_their_original_revision(postgres_pool):
    user_id = create_user(postgres_pool, "alice@example.test")
    key = "notes/board.canvas"
    _canvas(postgres_pool, user_id, key, EMPTY)
    store = CanvasMutationStore(UserScope(postgres_pool, user_id))
    first, second = _text("first"), _text("second")

    assert store.apply(key, [first]) == 1
    assert store.apply(key, [first, second]) == 2  # partial retry: only `second` is new
    assert store.apply(key, [first]) == 1
    assert store.apply(key, [first, second]) == 2

    assert [(batch.revision, [m.mutation_id for m in batch.mutations]) for batch in store.replay(key, 0)] == [
        (1, [first.mutation_id]),
        (2, [second.mutation_id]),
    ]
    assert [text["text"] for text in store.snapshot(key)[0]["texts"]] == ["first", "second"]


<<<<<<< e179ade430d622544e4d54d78ef357be50a882e1
def test_a_batch_leaves_what_its_mutations_leave_one_by_one(postgres_pool):
    user_id = create_user(postgres_pool, "batch@example.test")
    batched, single = "notes/batched.canvas", "notes/single.canvas"
    box = {"width": 1, "height": 1}
    start = {**EMPTY, "texts": [{"id": name, "text": name, **box} for name in ("a", "b", "c")]}
    for key in (batched, single):
        _canvas(postgres_pool, user_id, key, start)
    store = CanvasMutationStore(UserScope(postgres_pool, user_id))

    def mutations() -> list[CanvasMutation]:
        applied = CanvasMutation(uuid4(), "delete", "text", "c")
        repeated = CanvasMutation(uuid4(), "upsert", "text", "d", {"text": "d", **box})
        return [
            applied,
            CanvasMutation(uuid4(), "delete", "text", "a"),
            CanvasMutation(uuid4(), "upsert", "stroke", "s", {"points": []}),
            CanvasMutation(uuid4(), "upsert", "text", "a", {"text": "again", **box}),
            repeated,
            CanvasMutation(uuid4(), "upsert", "frame", "f", {"kind": "page"}),
            CanvasMutation(uuid4(), "upsert", "text", "b", {"text": "changed", **box}),
            repeated,
        ]

    for key, apply in (
        (batched, lambda batch: store.apply(batched, batch)),
        (single, lambda batch: [store.apply(single, [mutation]) for mutation in batch]),
    ):
        applied, *rest = mutations()
        store.apply(key, [applied])
        apply([applied, *rest])

    document, revision = store.snapshot(batched)
    assert document == store.snapshot(single)[0]
    assert [text["id"] for text in document["texts"]] == ["b", "a", "d"]
    assert revision == 2
    logged = [(m.kind, m.entity, m.entity_id, m.value) for batch in store.replay(batched, 1) for m in batch.mutations]
    assert logged == [
        (m.kind, m.entity, m.entity_id, m.value) for batch in store.replay(single, 1) for m in batch.mutations
    ]
=======
def test_apply_runs_as_many_statements_for_a_large_batch_as_for_a_small_one(postgres_pool, monkeypatch):
    user_id = create_user(postgres_pool, "batch@example.test")
    key = "notes/board.canvas"
    _canvas(postgres_pool, user_id, key, EMPTY)
    store = CanvasMutationStore(UserScope(postgres_pool, user_id))
    statements = []
    execute = Cursor.execute

    def counting_execute(cursor, query, *args, **kwargs):
        statements.append(query)
        return execute(cursor, query, *args, **kwargs)

    monkeypatch.setattr(Cursor, "execute", counting_execute)

    def statement_count(batch_size: int) -> int:
        statements.clear()
        store.apply(key, [_text(str(index)) for index in range(batch_size)])
        return len(statements)

    assert statement_count(1) == statement_count(100)


def test_a_batch_ends_like_its_mutations_applied_one_by_one(postgres_pool):
    user_id = create_user(postgres_pool, "mixed@example.test")
    store = CanvasMutationStore(UserScope(postgres_pool, user_id))

    def mutation(key: str, label: str, kind: str, entity_id: str) -> CanvasMutation:
        value = {"text": label, "width": 1, "height": 1} if kind == "upsert" else None
        return CanvasMutation(uuid5(NAMESPACE_URL, f"{key}:{label}"), kind, "text", entity_id, value)

    def run(key: str, one_by_one: bool) -> tuple[dict, list]:
        _canvas(postgres_pool, user_id, key, EMPTY)
        retried = mutation(key, "retried", "upsert", "a")
        store.apply(key, [retried, mutation(key, "other", "upsert", "b")])
        recreated = mutation(key, "recreated", "upsert", "a")
        batch = [
            mutation(key, "replaced", "upsert", "a"),
            retried,
            mutation(key, "new", "upsert", "c"),
            mutation(key, "deleted", "delete", "a"),
            recreated,
            recreated,
            mutation(key, "gone", "delete", "c"),
            mutation(key, "never there", "delete", "d"),
        ]
        for part in [[item] for item in batch] if one_by_one else [batch]:
            store.apply(key, part)
        log = [
            (item.kind, item.entity_id, item.value)
            for replayed in store.replay(key, 0)
            for item in replayed.mutations
        ]
        return store.snapshot(key)[0], log

    document, log = run("notes/batched.canvas", one_by_one=False)

    assert (document, log) == run("notes/single.canvas", one_by_one=True)
    assert [text["text"] for text in document["texts"]] == ["other", "recreated"]
>>>>>>> 19d981bcb4e370e7e5a33be0ed2643cee8591995


def test_legacy_canvas_reads_with_the_ids_its_first_write_persists(postgres_pool):
    user_id = create_user(postgres_pool, "legacy@example.test")
    key = "notes/legacy.canvas"
    legacy_stroke = {"points": [[2, 3], [5, 8]], "color": "#123", "width": 4}
    _canvas(postgres_pool, user_id, key, {
        "version": 1,
        "viewport": {"scale": 1, "centerX": 4, "centerY": 8},
        "pages": [{"id": "page-1", "x": 0, "y": 0}],
        "imageEmbeds": [{"id": "image-1", "path": "images/a.png", "x": 10, "y": 20, "width": 320}],
        "pdfEmbeds": [{"id": "pdf-1", "path": "files/a.pdf", "x": 30, "y": 40, "width": 500}],
        "strokes": [legacy_stroke, legacy_stroke],
        "texts": [{"id": "text-1", "x": 1, "y": 2, "text": "legacy"}],
    })
    store = CanvasMutationStore(UserScope(postgres_pool, user_id))

    read, _ = store.snapshot(key)
    stroke_ids = [stroke["id"] for stroke in read["strokes"]]
    assert len(set(stroke_ids)) == 2
    # Erasing a legacy stroke by the ID the client read must persist.
    store.apply(key, [CanvasMutation(uuid4(), "delete", "stroke", stroke_ids[0])])

    assert json.loads(_stored(postgres_pool, user_id, key)) == {
        "version": 1,
        "viewport": {"scale": 1, "centerX": 4, "centerY": 8},
        "frames": [
            {"id": "page-1", "kind": "page", "x": 0, "y": 0, "width": 794},
            {"id": "image-1", "kind": "image", "path": "images/a.png", "x": 10, "y": 20, "width": 320},
        ],
        "attachments": [{"id": "pdf-1", "kind": "pdf", "path": "files/a.pdf", "x": 30, "y": 40, "width": 500}],
        "strokes": [{**legacy_stroke, "id": stroke_ids[1]}],
        "texts": [{"id": "text-1", "x": 1, "y": 2, "text": "legacy", "width": 240, "height": 80}],
    }


def test_unknown_top_level_field_survives_a_batch_but_is_not_answered(postgres_pool):
    user_id = create_user(postgres_pool, "unknown@example.test")
    key = "notes/newer.canvas"
    _canvas(postgres_pool, user_id, key, {**EMPTY, "viewport": None, "layers": [{"name": "ink"}]})
    store = CanvasMutationStore(UserScope(postgres_pool, user_id))
    mutation = _text("first")
    store.apply(key, [mutation])

    written = {**EMPTY, "texts": [{**mutation.value, "id": mutation.entity_id}]}
    assert json.loads(_stored(postgres_pool, user_id, key)) == {**written, "layers": [{"name": "ink"}]}
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_canvas_store] = lambda: store
    assert TestClient(app).get(f"/api/canvases/{key}").json() == {"revision": 1, "document": written}


def test_concurrent_batches_all_land_in_the_order_of_the_log(postgres_pool):
    user_id = create_user(postgres_pool, "concurrent@example.test")
    key = "notes/board.canvas"
    _canvas(postgres_pool, user_id, key, EMPTY)
    store = CanvasMutationStore(UserScope(postgres_pool, user_id))
    writers, batches_per_writer = 4, 5
    start = Barrier(writers)

    def write(writer: int) -> list[int]:
        start.wait(timeout=10)
        return [
            store.apply(key, [
                _text(f"{writer}-{batch}"),
                CanvasMutation(uuid4(), "upsert", "text", "shared", {"text": f"last {writer}-{batch}", "width": 1, "height": 1}),
            ])
            for batch in range(batches_per_writer)
        ]

    with ThreadPoolExecutor(writers) as executor:
        revisions = [revision for written in executor.map(write, range(writers)) for revision in written]

    batch_count = writers * batches_per_writer
    assert sorted(revisions) == list(range(1, batch_count + 1))
    document, revision = store.snapshot(key)
    replayed = {mutation.entity_id: mutation.value for batch in store.replay(key, 0) for mutation in batch.mutations}
    assert (document, revision) == ({**EMPTY, "texts": list(replayed.values())}, batch_count)
    assert {f"{writer}-{batch}" for writer in range(writers) for batch in range(batches_per_writer)} < {
        text["text"] for text in document["texts"]
    }


def test_canvas_access_is_user_scoped(postgres_pool):
    alice = create_user(postgres_pool, "alice@example.test")
    bob = create_user(postgres_pool, "bob@example.test")
    key = "notes/private.canvas"
    _canvas(postgres_pool, alice, key, EMPTY)
    scope = UserScope(postgres_pool, bob)
    store = CanvasMutationStore(scope)

    for attempt in (
        submit_mutations(key, CanvasMutationBatchRequest(mutations=[]), store),
        follow_canvas(scope, key, 0),
    ):
        with pytest.raises(HTTPException) as error:
            asyncio.run(attempt)
        assert error.value.status_code == 404
    assert _stored(postgres_pool, alice, key) == json.dumps(EMPTY).encode()


def _logged_revisions(pool: ConnectionPool, key: str) -> list[int]:
    with pool.connection() as connection:
        rows = connection.execute(
            "SELECT revision FROM canvas_mutations WHERE canvas_key = %s ORDER BY revision", (key,)
        ).fetchall()
    return [revision for revision, in rows]


def _age_log(pool: ConnectionPool) -> None:
    with pool.connection() as connection:
        connection.execute("UPDATE canvas_mutations SET created_at = created_at - interval '31 days'")


async def test_old_log_rows_go_with_the_next_batch_and_a_follower_below_them_is_told_to_resync(postgres_pool):
    user_id = create_user(postgres_pool, "alice@example.test")
    key, idle = "notes/board.canvas", "notes/idle.canvas"
    _canvas(postgres_pool, user_id, key, EMPTY)
    _canvas(postgres_pool, user_id, idle, EMPTY)
    scope = UserScope(postgres_pool, user_id)
    store = CanvasMutationStore(scope)
    store.apply(key, [_text("from before the change")])
    # Take the schema back to before the retention, then run its step over the row that exists.
    with postgres_pool.connection() as connection:
        connection.execute("ALTER TABLE canvas_mutations DROP COLUMN is_prunable")
        connection.execute((SCHEMA_DIRECTORY / "0041_canvas_mutation_retention.sql").read_text())
    store.apply(key, [_text("old")])
    store.apply(idle, [_text("newest of an idle canvas")])
    _age_log(postgres_pool)

    store.apply(key, [_text("recent")])

    assert _logged_revisions(postgres_pool, key) == [1, 3]
    assert _logged_revisions(postgres_pool, idle) == [1]
    assert store.replay(key, 0) is None
    assert store.replay(key, 1) is None
    assert [batch.revision for batch in store.replay(key, 2)] == [3]
    events = stream_batches(await follow_canvas(scope, key, 1)).body_iterator
    assert [event["event"] async for event in events] == ["resync"]


async def test_canvas_stream_replays_then_delivers_live_batches(postgres_pool, database_url, monkeypatch):
    user_id = create_user(postgres_pool, "alice@example.test")
    key = "notes/board.canvas"
    _canvas(postgres_pool, user_id, key, EMPTY)
    store = CanvasMutationStore(UserScope(postgres_pool, user_id))
    replayed = _text("replayed")
    store.apply(key, [replayed])

    broker = ChangeBroker()
    monkeypatch.setattr("backend.routes.canvases.get_change_broker", lambda: broker)
    await broker.start(database_url)
    try:
        events = stream_batches(await follow_canvas(UserScope(postgres_pool, user_id), key, 0)).body_iterator
        first = json.loads((await asyncio.wait_for(anext(events), timeout=5))["data"])
        for _ in range(40):
            with postgres_pool.connection() as connection:
                if connection.execute(
                    "SELECT 1 FROM pg_stat_activity WHERE datname = current_database() AND query = 'LISTEN gigachad_changes'"
                ).fetchone():
                    break
            await asyncio.sleep(0.25)
        # Park the stream on its live wait so only the change notification can wake it.
        pending = asyncio.ensure_future(anext(events))
        await asyncio.sleep(0.5)
        live = _text("live")
        await asyncio.to_thread(store.apply, key, [live])
        second = json.loads((await asyncio.wait_for(pending, timeout=10))["data"])
        await events.aclose()
    finally:
        await broker.stop()

    assert (first["revision"], first["mutations"][0]["mutationId"]) == (1, str(replayed.mutation_id))
    assert (second["revision"], second["mutations"][0]["mutationId"]) == (2, str(live.mutation_id))
