"""Transactional authority for collaborative ``.canvas`` mutation batches.

The materialized snapshot stays in ``documents``; ``canvas_mutations`` is the
ordered, idempotent log of accepted batches. The document row lock serializes
writers, and every accepted batch writes a ``changes`` row so the existing
change broker wakes canvas streams, which then replay the durable log.

A batch also removes its canvas's log rows older than `LOG_RETENTION`, never those of the newest revision or those
logged before the retention existed (`is_prunable`). The log can therefore have gaps: `replay` answers None instead of
a partial history. A mutation ID whose row was removed counts as new when it is sent again.

A rename (`lib.project_rename`) rewrites snapshots itself and logs what it changed
through `log_rewrite`, so open canvases receive the new paths.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from itertools import groupby
import json
from typing import TYPE_CHECKING, Any, Literal
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

from psycopg.types.json import Jsonb

from lib.changes import UserScope
from lib.data_store import InvalidStorageKey, validate_key
from lib.json_io import dump_json, load_json
from lib.references import canvas_meta

if TYPE_CHECKING:
    from psycopg import Connection

LOG_RETENTION = timedelta(days=30)

Entity = Literal["stroke", "frame", "attachment", "text"]
MutationKind = Literal["upsert", "delete"]
_COLLECTIONS: dict[Entity, str] = {
    "frame": "frames",
    "stroke": "strokes",
    "attachment": "attachments",
    "text": "texts",
}
# Pre-frame canvases stored their frames and attachments in these fields.
_LEGACY_COLLECTIONS = ("pages", "imageEmbeds", "pdfEmbeds")


class CanvasError(RuntimeError):
    """Base error for the canvas mutation module."""


class CanvasNotFound(CanvasError):
    """The authenticated user does not own the requested canvas snapshot."""


class InvalidCanvasSnapshot(CanvasError):
    """A stored canvas cannot be safely materialized as a mutation target."""


class InvalidCanvasMutation(CanvasError):
    """A mutation would violate the canvas's ID-keyed entity invariant."""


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
    """Return a logical canvas key, rejecting paths outside document storage."""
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


def _with_ids(entity: Entity, values: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Deterministic IDs make every read of an un-migrated canvas agree with the
    # IDs its first accepted batch persists.
    used: set[str] = set()
    for index, item in enumerate(values):
        entity_id = item.get("id")
        if not isinstance(entity_id, str) or not entity_id or entity_id in used:
            payload = json.dumps({k: v for k, v in item.items() if k != "id"}, separators=(",", ":"), sort_keys=True)
            item["id"] = entity_id = str(uuid5(NAMESPACE_URL, f"gigachad-canvas-v1:{entity}:{index}:{payload}"))
        used.add(entity_id)
    return values


def canonical_snapshot(content: bytes) -> dict[str, Any]:
    """Parse stored canvas bytes into the ID-keyed v1 shape; fail closed on anything else.

    Top-level fields this version does not know stay, so a write never loses what a newer version stored.
    """
    if not content.strip():
        return {"version": 1, "frames": [], "strokes": [], "attachments": [], "texts": []}
    try:
        document = load_json(content)
    except ValueError as exc:
        raise InvalidCanvasSnapshot("Canvas snapshot is not valid JSON") from exc
    if not isinstance(document, dict) or document.get("version") != 1:
        raise InvalidCanvasSnapshot("Canvas snapshot has an unsupported shape")
    # Legacy collections are upgraded on read. 794 is the A4 page width in px.
    frames = _entities(document["frames"], "frames") if "frames" in document else [
        *({**page, "kind": "page", "width": 794} for page in _entities(document.get("pages"), "pages")),
        *({**image, "kind": "image"} for image in _entities(document.get("imageEmbeds"), "imageEmbeds")),
    ]
    attachments = _entities(document["attachments"], "attachments") if "attachments" in document else [
        {**pdf, "kind": "pdf"} for pdf in _entities(document.get("pdfEmbeds"), "pdfEmbeds")
    ]
    # Text boxes saved before sizing existed get the default box size.
    texts = [
        {**text, "width": 240 if text.get("width") is None else text["width"],
         "height": 80 if text.get("height") is None else text["height"]}
        for text in _entities(document.get("texts"), "texts")
    ]
    for field in _LEGACY_COLLECTIONS:
        document.pop(field, None)
    if not isinstance(document.get("viewport"), dict):
        document.pop("viewport", None)
    return {
        **document,
        "version": 1,
        "frames": _with_ids("frame", frames),
        "strokes": _with_ids("stroke", _entities(document.get("strokes"), "strokes")),
        "attachments": _with_ids("attachment", attachments),
        "texts": _with_ids("text", texts),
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
<<<<<<< e179ade430d622544e4d54d78ef357be50a882e1
    """Apply *mutations* in order: an upsert keeps a present entity's place and appends an absent one."""
    # Canonical IDs are unique per collection, so an ID-keyed dict keeps every entity and its order.
    touched: dict[str, dict[str, dict[str, Any]]] = {}
    for mutation in mutations:
        collection = _COLLECTIONS[mutation.entity]
        if collection not in touched:
            touched[collection] = {item["id"]: item for item in document[collection]}
        if mutation.value is None:  # a delete: `_canonical_mutation` gives every upsert a value
            touched[collection].pop(mutation.entity_id, None)
        else:
            touched[collection][mutation.entity_id] = mutation.value
    for collection, items in touched.items():
=======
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
>>>>>>> 19d981bcb4e370e7e5a33be0ed2643cee8591995
        document[collection] = list(items.values())


_REVISION_SQL = "SELECT COALESCE(MAX(revision), 0) FROM canvas_mutations WHERE user_id = %s AND canvas_key = %s"


def _next_revision(connection: Connection, user_id: UUID, key: str) -> int:
    """The revision the next batch gets; the caller holds the lock on the canvas's document row."""
    row = connection.execute(_REVISION_SQL, (user_id, key)).fetchone()
    assert row is not None, "an aggregate query answers one row"
    return row[0] + 1


def _log_mutations(
    connection: Connection, user_id: UUID, key: str, revision: int, mutations: list[CanvasMutation],
) -> list[CanvasMutation]:
<<<<<<< e179ade430d622544e4d54d78ef357be50a882e1
    """Append *mutations* to the log and return those whose ID was not logged yet, in order.

    An ID repeated within *mutations* is logged once, at its first position.
    """
    inserted = connection.execute(
        """
        INSERT INTO canvas_mutations
            (mutation_id, user_id, canvas_key, revision, position, kind, entity, entity_id, value)
        SELECT mutation_id, %s, %s, %s, ordinality - 1, kind, entity, entity_id, value
        FROM unnest(%s::uuid[], %s::text[], %s::text[], %s::text[], %s::jsonb[])
            WITH ORDINALITY AS batch (mutation_id, kind, entity, entity_id, value, ordinality)
=======
    """Append *mutations* to the log in one statement and return those appended.

    A mutation whose ID is logged already, or came earlier in *mutations*, is skipped and leaves its position unused.
    """
    rows = connection.execute(
        """
        INSERT INTO canvas_mutations
            (mutation_id, user_id, canvas_key, revision, position, kind, entity, entity_id, value)
        SELECT (mutation ->> 'mutationId')::uuid, %s, %s, %s, ordinality - 1,
            mutation ->> 'kind', mutation ->> 'entity', mutation ->> 'id', mutation -> 'value'
        FROM jsonb_array_elements(%s) WITH ORDINALITY AS batch(mutation, ordinality)
>>>>>>> 19d981bcb4e370e7e5a33be0ed2643cee8591995
        ORDER BY ordinality
        ON CONFLICT (mutation_id) DO NOTHING
        RETURNING position
        """,
<<<<<<< e179ade430d622544e4d54d78ef357be50a882e1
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
=======
        (user_id, key, revision, Jsonb([mutation.event_data() for mutation in mutations])),
    ).fetchall()
    return [mutations[position] for position in sorted(row[0] for row in rows)]
>>>>>>> 19d981bcb4e370e7e5a33be0ed2643cee8591995


def log_rewrite(connection: Connection, user_id: UUID, canvas_key: str, before: bytes, after: bytes) -> None:
    """Log the entities a rewrite of the stored snapshot from *before* to *after* changed as one new revision.

    - The rewrite keeps every entity's place and canonical ID; the caller holds the document row's lock and records the change
    - A snapshot no client can open (`InvalidCanvasSnapshot`) gets no revision, nor does a rewrite that changed no entity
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
<<<<<<< e179ade430d622544e4d54d78ef357be50a882e1
    _log_mutations(connection, user_id, canvas_key, _next_revision(connection, user_id, canvas_key), changed)
=======
    revision = _next_revision(connection, user_id, canvas_key)
    _log_mutations(connection, user_id, canvas_key, revision, changed)
>>>>>>> 19d981bcb4e370e7e5a33be0ed2643cee8591995


class CanvasMutationStore:
    """Serialize one user's canvas mutations and materialize them atomically."""

    def __init__(self, scope: UserScope) -> None:
        self._scope = scope

    def snapshot(self, canvas_key: str) -> tuple[dict[str, Any], int]:
        """Return the canonical materialized snapshot and the revision that produced it."""
        key = normalize_canvas_key(canvas_key)
        with self._scope.connection() as connection:
            # One statement reads content and revision from the same MVCC snapshot, as raw bytes rather than hex text.
            row = connection.execute(
                f"SELECT content, ({_REVISION_SQL}) FROM documents WHERE user_id = %s AND key = %s AND NOT is_dir",
                (self._scope.user_id, key, self._scope.user_id, key),
                binary=True,
            ).fetchone()
        if row is None:
            raise CanvasNotFound("Canvas not found")
        return canonical_snapshot(bytes(row[0])), row[1]

    def replay(self, canvas_key: str, since_revision: int) -> list[CanvasBatch] | None:
        """Return one ordered batch per revision after ``since_revision``, None if the log no longer holds them all."""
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
        """Accept unseen mutations as one new revision and return the revision that holds them.

        Retried mutation IDs are acknowledged with the revision they were first
        accepted at, so a client can wait for the stream to reach that revision.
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
            # Every mutation was a retry: report the revision they landed at (or the current one if none are logged).
            if not accepted:
                return connection.execute(
                    f"SELECT COALESCE(MAX(revision), ({_REVISION_SQL})) FROM canvas_mutations "
                    "WHERE user_id = %s AND canvas_key = %s AND mutation_id = ANY(%s)",
                    (user_id, key, user_id, key, [mutation.mutation_id for mutation in requested]),
                ).fetchone()[0]
            _apply_mutations(document, accepted)
<<<<<<< e179ade430d622544e4d54d78ef357be50a882e1
            _prune_log(connection, user_id, key, revision)
=======
>>>>>>> 19d981bcb4e370e7e5a33be0ed2643cee8591995
            # The references stored beside the snapshot let delete cleanup find what canvases use without reading them.
            # Recorded `hosts` (host files an annotation canvas was opened with) are not derived from content, so they stay.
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
