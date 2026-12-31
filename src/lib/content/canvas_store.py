"""Stores canvases that several pages edit at once: applies their mutations and keeps the log others catch up from.

The log reaches back `LOG_RETENTION`. A mutation sent again after that counts as new.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from itertools import groupby
import json
from typing import TYPE_CHECKING, Any, Literal
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

from psycopg.types.json import Jsonb

from lib.content.references import UNSUPPORTED_CANVAS_COLLECTIONS, canvas_meta
from lib.foundation.json_io import dump_json, load_json
from lib.storage.changes import UserScope
from lib.storage.data_store import InvalidStorageKey, validate_key

if TYPE_CHECKING:
    from psycopg import Connection

LOG_RETENTION = timedelta(days=30)

Entity = Literal["stroke", "frame", "attachment", "text", "shape", "connection"]
MutationKind = Literal["upsert", "delete"]
_COLLECTIONS: dict[Entity, str] = {
    "frame": "frames",
    "stroke": "strokes",
    "attachment": "attachments",
    "text": "texts",
    "shape": "shapes",
    "connection": "connections",
}
# What notes saved before these sizes were stored get, in px.
_DEFAULT_TEXT_WIDTH = 240
_DEFAULT_TEXT_HEIGHT = 80


class CanvasError(RuntimeError):
    pass


class CanvasNotFound(CanvasError):
    """The user has no canvas under this key."""


class InvalidCanvasSnapshot(CanvasError):
    """The stored content is not a canvas this version can read."""


class InvalidCanvasMutation(CanvasError):
    """A mutation whose id and value do not fit its kind."""


@dataclass(frozen=True)
class CanvasMutation:
    mutation_id: UUID
    kind: MutationKind
    entity: Entity
    entity_id: str
    value: dict[str, Any] | None = None

    def event_data(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "mutationId": str(self.mutation_id),
            "kind": self.kind,
            "entity": self.entity,
            "id": self.entity_id,
        }
        if self.value is not None:
            result["value"] = self.value
        return result


@dataclass(frozen=True)
class CanvasBatch:
    canvas_key: str
    revision: int
    mutations: tuple[CanvasMutation, ...]

    def event_data(self) -> dict[str, Any]:
        return {
            "canvasKey": self.canvas_key,
            "revision": self.revision,
            "mutations": [mutation.event_data() for mutation in self.mutations],
        }


def normalize_canvas_key(canvas_key: str) -> str:
    """The canonical form of *canvas_key*; raises `CanvasNotFound` for a key that cannot name a canvas."""
    try:
        key = validate_key(canvas_key)
    except InvalidStorageKey as exc:
        raise CanvasNotFound("Canvas not found") from exc
    if not is_canvas_key(key):
        raise CanvasNotFound("Canvas not found")
    return key


def is_canvas_key(key: str) -> bool:
    return key.endswith(".canvas")


def _entities(value: object, name: str) -> list[dict[str, Any]]:
    if value is None:
        return []
    if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
        raise InvalidCanvasSnapshot(f"Canvas {name} must be an array of objects")
    return value


def _refuse_unsupported_collections(canvas: dict[str, Any]) -> None:
    """Raise `InvalidCanvasSnapshot` when *canvas* or a canvas nested in it has the earliest shape."""
    for name in UNSUPPORTED_CANVAS_COLLECTIONS:
        if name in canvas:
            raise InvalidCanvasSnapshot(f'Canvas is stored in an old format that is no longer supported: it holds "{name}"')
    for attachment in _entities(canvas.get("attachments"), "attachments"):
        if isinstance(nested := attachment.get("canvas"), dict):
            _refuse_unsupported_collections(nested)


def _with_ids(entity: Entity, values: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Deterministic, so that every read of an old canvas names an entity as its first write will store it.
    used: set[str] = set()
    for index, item in enumerate(values):
        entity_id = item.get("id")
        if not isinstance(entity_id, str) or not entity_id or entity_id in used:
            payload = json.dumps({k: v for k, v in item.items() if k != "id"}, separators=(",", ":"), sort_keys=True)
            item["id"] = entity_id = str(uuid5(NAMESPACE_URL, f"gigachad-canvas-v1:{entity}:{index}:{payload}"))
        used.add(entity_id)
    return values


def canonical_snapshot(content: bytes) -> dict[str, Any]:
    """The canvas in *content*, every entity with an id and every note with a size; blank content is an empty canvas.

    - Unknown top-level fields stay, so a write does not lose what a newer version stored
    - A canvas of the earliest shape is refused, since reading it without its old lists would lose them
    """
    if not content.strip():
        return {"version": 1, **{collection: [] for collection in _COLLECTIONS.values()}}
    try:
        document = load_json(content)
    except ValueError as exc:
        raise InvalidCanvasSnapshot("Canvas snapshot is not valid JSON") from exc
    if not isinstance(document, dict) or document.get("version") != 1:
        raise InvalidCanvasSnapshot("Canvas snapshot has an unsupported shape")
    _refuse_unsupported_collections(document)
    texts = [
        {**text, "width": _DEFAULT_TEXT_WIDTH if text.get("width") is None else text["width"],
         "height": _DEFAULT_TEXT_HEIGHT if text.get("height") is None else text["height"]}
        for text in _entities(document.get("texts"), "texts")
    ]
    if not isinstance(document.get("viewport"), dict):
        document.pop("viewport", None)
    return {
        **document,
        "version": 1,
        "frames": _with_ids("frame", _entities(document.get("frames"), "frames")),
        "strokes": _with_ids("stroke", _entities(document.get("strokes"), "strokes")),
        "attachments": _with_ids("attachment", _entities(document.get("attachments"), "attachments")),
        "texts": _with_ids("text", texts),
        "shapes": _with_ids("shape", _entities(document.get("shapes"), "shapes")),
        "connections": _with_ids("connection", _entities(document.get("connections"), "connections")),
    }


def _canonical_mutation(mutation: CanvasMutation) -> CanvasMutation:
    if not mutation.entity_id:
        raise InvalidCanvasMutation("Canvas mutation id is required")
    if mutation.kind == "delete":
        if mutation.value is not None:
            raise InvalidCanvasMutation("Delete mutations cannot carry a value")
        return mutation
    if mutation.value is None:
        raise InvalidCanvasMutation("Upsert mutations require a value")
    if mutation.value.get("id", mutation.entity_id) != mutation.entity_id:
        raise InvalidCanvasMutation("Mutation value id must match mutation id")
    value = {**mutation.value, "id": mutation.entity_id}
    return CanvasMutation(mutation.mutation_id, mutation.kind, mutation.entity, mutation.entity_id, value)


def _apply_mutations(document: dict[str, Any], mutations: list[CanvasMutation]) -> None:
    """Apply *mutations* in order: a replaced entity keeps its place, a new or re-created one goes last."""
    touched = {_COLLECTIONS[mutation.entity] for mutation in mutations}
    items_by_id = {collection: {item["id"]: item for item in document[collection]} for collection in touched}
    for mutation in mutations:
        items = items_by_id[_COLLECTIONS[mutation.entity]]
        if mutation.kind == "delete":
            items.pop(mutation.entity_id, None)
        else:
            items[mutation.entity_id] = mutation.value
    for collection, items in items_by_id.items():
        document[collection] = list(items.values())


_REVISION_SQL = "SELECT COALESCE(MAX(revision), 0) FROM canvas_mutations WHERE user_id = %s AND canvas_key = %s"


def _next_revision(connection: Connection, user_id: UUID, key: str) -> int:
    """The revision the next batch gets, reserved only while the caller holds the lock on the canvas's document row."""
    row = connection.execute(_REVISION_SQL, (user_id, key)).fetchone()
    assert row is not None, "an aggregate query answers one row"
    return row[0] + 1


def _log_mutations(
    connection: Connection, user_id: UUID, key: str, revision: int, mutations: list[CanvasMutation],
) -> list[CanvasMutation]:
    """Append *mutations* to the log and return those it did not hold yet, in order and without repeated ids."""
    inserted = connection.execute(
        """
        INSERT INTO canvas_mutations
            (mutation_id, user_id, canvas_key, revision, position, kind, entity, entity_id, value)
        SELECT mutation_id, %s, %s, %s, ordinality - 1, kind, entity, entity_id, value
        FROM unnest(%s::uuid[], %s::text[], %s::text[], %s::text[], %s::jsonb[])
            WITH ORDINALITY AS batch (mutation_id, kind, entity, entity_id, value, ordinality)
        ORDER BY ordinality
        ON CONFLICT (mutation_id) DO NOTHING
        RETURNING position
        """,
        (
            user_id, key, revision,
            [mutation.mutation_id for mutation in mutations],
            [mutation.kind for mutation in mutations],
            [mutation.entity for mutation in mutations],
            [mutation.entity_id for mutation in mutations],
            [Jsonb(mutation.value) if mutation.value is not None else None for mutation in mutations],
        ),
    ).fetchall()
    return [mutations[position] for position in sorted(position for position, in inserted)]


def _prune_log(connection: Connection, user_id: UUID, key: str, newest_revision: int) -> None:
    connection.execute(
        "DELETE FROM canvas_mutations WHERE user_id = %s AND canvas_key = %s"
        " AND is_prunable AND created_at < now() - %s AND revision < %s",
        (user_id, key, LOG_RETENTION, newest_revision),
    )


def log_rewrite(connection: Connection, user_id: UUID, canvas_key: str, before: bytes, after: bytes) -> None:
    """Log the entities that differ between the stored contents *before* and *after* as one revision, if any do.

    - Both hold the same entities in the same order
    - The caller holds the lock on the document row and records the change
    - Content that is no readable canvas is skipped
    """
    try:
        old, new = canonical_snapshot(before), canonical_snapshot(after)
    except InvalidCanvasSnapshot:
        return
    changed = [
        CanvasMutation(uuid4(), "upsert", entity, new_item["id"], new_item)
        for entity, collection in _COLLECTIONS.items()
        for old_item, new_item in zip(old[collection], new[collection], strict=True)
        if new_item != old_item
    ]
    if not changed:
        return
    _log_mutations(connection, user_id, canvas_key, _next_revision(connection, user_id, canvas_key), changed)


class CanvasMutationStore:
    """One user's canvases."""

    def __init__(self, scope: UserScope) -> None:
        self._scope = scope

    def snapshot(self, canvas_key: str) -> tuple[dict[str, Any], int]:
        """The canvas and its revision."""
        key = normalize_canvas_key(canvas_key)
        with self._scope.connection() as connection:
            # One statement, so that content and revision belong together.
            row = connection.execute(
                f"SELECT content, ({_REVISION_SQL}) FROM documents WHERE user_id = %s AND key = %s AND NOT is_dir",
                (self._scope.user_id, key, self._scope.user_id, key),
                binary=True,
            ).fetchone()
        if row is None:
            raise CanvasNotFound("Canvas not found")
        return canonical_snapshot(bytes(row[0])), row[1]

    def replay(self, canvas_key: str, since_revision: int) -> list[CanvasBatch] | None:
        """One batch per revision after *since_revision*, None if the log no longer holds them all."""
        key = normalize_canvas_key(canvas_key)
        with self._scope.connection() as connection:
            if connection.execute(
                "SELECT 1 FROM documents WHERE user_id = %s AND key = %s AND NOT is_dir", (self._scope.user_id, key)
            ).fetchone() is None:
                raise CanvasNotFound("Canvas not found")
            rows = connection.execute(
                """
                SELECT revision, mutation_id, kind, entity, entity_id, value
                FROM canvas_mutations
                WHERE user_id = %s AND canvas_key = %s AND revision > %s
                ORDER BY revision, position
                """,
                (self._scope.user_id, key, since_revision),
            ).fetchall()
        batches = [
            CanvasBatch(key, revision, tuple(CanvasMutation(*row[1:]) for row in group))
            for revision, group in groupby(rows, key=lambda row: row[0])
        ]
        # Revisions are consecutive and the newest is never removed, so a removed one shows as a shortfall.
        is_history_complete = not batches or batches[-1].revision - since_revision == len(batches)
        return batches if is_history_complete else None

    def apply(self, canvas_key: str, mutations: list[CanvasMutation]) -> int:
        """Apply the mutations not seen before as one new revision and return the revision that holds them.

        When all were seen before, that is the revision they were first applied at.
        """
        key = normalize_canvas_key(canvas_key)
        requested = [_canonical_mutation(mutation) for mutation in mutations]
        user_id = self._scope.user_id
        with self._scope.connection() as connection, connection.transaction():
            row = connection.execute(
                "SELECT content FROM documents WHERE user_id = %s AND key = %s AND NOT is_dir FOR UPDATE",
                (user_id, key),
                binary=True,
            ).fetchone()
            if row is None:
                raise CanvasNotFound("Canvas not found")
            document = canonical_snapshot(bytes(row[0]))
            revision = _next_revision(connection, user_id, key)
            accepted = _log_mutations(connection, user_id, key, revision, requested)
            if not accepted:
                return connection.execute(
                    f"SELECT COALESCE(MAX(revision), ({_REVISION_SQL})) FROM canvas_mutations "
                    "WHERE user_id = %s AND canvas_key = %s AND mutation_id = ANY(%s)",
                    (user_id, key, user_id, key, [mutation.mutation_id for mutation in requested]),
                ).fetchone()[0]
            _apply_mutations(document, accepted)
            _prune_log(connection, user_id, key, revision)
            # `hosts` does not follow from the content, unlike the rest of `meta`, so it is carried over.
            version = connection.execute(
                """
                UPDATE documents SET content = %s, version = version + 1, updated_at = now(),
                    meta = %s::jsonb || jsonb_strip_nulls(jsonb_build_object('hosts', meta -> 'hosts'))
                        || jsonb_build_object('version', version + 1)
                WHERE user_id = %s AND key = %s
                RETURNING version
                """,
                (dump_json(document), Jsonb(canvas_meta(document)), user_id, key),
            ).fetchone()[0]
            self._scope.record(connection, kind="document", key=key, operation="write", version=version)
        return revision


def _packed_points(points: object) -> list[int] | None:
    """*points* as one flat list of steps from point to point, None when that would lose precision."""
    if not isinstance(points, list):
        return None
    steps: list[int] = []
    last = (0, 0, 0)
    for point in points:
        if not isinstance(point, list) or len(point) != 3 or any(type(value) not in (int, float) for value in point):
            return None
        x, y, pressure = point
        current = (round(x * 100), round(y * 100), round(pressure * 1000))
        if (current[0] / 100, current[1] / 100, current[2] / 1000) != (x, y, pressure):
            return None
        steps.extend(now - before for now, before in zip(current, last, strict=True))
        last = current
    return steps


def with_packed_points(document: dict[str, Any]) -> dict[str, Any]:
    """A smaller copy of *document* whose strokes hold `packedPoints` in place of `points`.

    - `packedPoints` is flat: x and y in hundredths, pressure in thousandths, each as the step from the point before
    - A stroke with finer points than that keeps `points`
    """
    strokes = []
    for stroke in document["strokes"]:
        packed = _packed_points(stroke.get("points"))
        rest = {name: value for name, value in stroke.items() if name != "points"}
        strokes.append(stroke if packed is None else {**rest, "packedPoints": packed})
    return {**document, "strokes": strokes}
