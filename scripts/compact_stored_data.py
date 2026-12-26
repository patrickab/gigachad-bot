"""Shrinks what older versions stored: `compact_stored_data.py [--apply --backup <fresh dump>]`, once per database.

- Canvas ink to the precision new ink has (`inkPoint` in `src/frontend/lib/drawing.ts`)
- Plot figures out of the chats that hold them into sandbox files, as new plots are stored (`sandbox_plot.py`)
- Reads the database of `GIGACHAD_DATABASE_URL`. Without `--apply` it only reports what it would save
- Run it only once the version that reads `figureAsset` is live: an older frontend shows none of the moved plots
- Safe beside a running backend and to run again: each document is locked, changed and recorded on its own, and keeps its
  last-changed time. A chat open in a window must be reloaded there before its next save
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import TYPE_CHECKING, Any

from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lib.assistant.sandbox_service import PLOTLY_MEDIA_TYPE
from lib.content.canvas_store import InvalidCanvasSnapshot, canonical_snapshot, is_canvas_key
from lib.content.chat_store import _is_chat_key, _tree_meta
from lib.content.references import canvas_meta
from lib.foundation.json_io import dump_json, load_json
from lib.storage.asset_store import AssetStore
from lib.storage.changes import UserScope
from lib.storage.db_schema import database_url
from lib.storage.storage_namespace import sandbox_asset

if TYPE_CHECKING:
    from uuid import UUID

    from lib.storage.data_store import Meta

_MAX_BACKUP_AGE_SECONDS = 3600
# x and y, then pressure, as `inkPoint` rounds them
_DECIMALS = (2, 2, 3)


def _rounded(point: Any) -> Any:  # noqa: ANN401 - stored JSON
    if not isinstance(point, list):
        return point
    head = [round(value, digits) if isinstance(value, float) else value for value, digits in zip(point, _DECIMALS, strict=False)]
    return head + point[len(_DECIMALS):]


def compact_canvas(content: bytes) -> dict[str, Any] | None:
    """The canvas with its ink rounded, None when nothing changes or no version of the app opens it.

    `canonical_snapshot` names strokes without an id by a hash of their exact points, so it runs before the rounding and
    its ids are stored: open windows go on naming the same strokes.
    """
    try:
        document = canonical_snapshot(content)
    except InvalidCanvasSnapshot:
        return None
    has_changed = False
    for stroke in document["strokes"]:
        points = stroke.get("points")
        if isinstance(points, list) and (rounded := [_rounded(point) for point in points]) != points:
            stroke["points"] = rounded
            has_changed = True
    return document if has_changed else None


def compact_chat(content: bytes) -> tuple[dict[str, Any], dict[str, bytes]] | None:
    """The chat naming its figures by sandbox file, with each file's content by key. None when it holds no figure."""
    try:
        chat = load_json(content)
    except ValueError:
        return None
    files: dict[str, bytes] = {}
    messages = chat.get("messages") if isinstance(chat, dict) else None
    for message in messages if isinstance(messages, list) else []:
        for call in (message.get("tool_calls") if isinstance(message, dict) else None) or []:
            detail = call.get("detail") if isinstance(call, dict) else None
            if not isinstance(detail, dict) or not isinstance(detail.get("figure"), dict):
                continue
            figure = json.dumps(detail.pop("figure"), separators=(",", ":")).encode()
            key = sandbox_asset(hashlib.sha256(figure).hexdigest())
            files[key] = figure
            detail["figureAsset"] = key
    return (chat, files) if files else None


def _compacted(key: str, content: bytes) -> tuple[dict[str, Any], Meta | None, dict[str, bytes]] | None:
    """The new document of *key*, its meta and the files it names; None when it stays."""
    if is_canvas_key(key):
        canvas = compact_canvas(content)
        return None if canvas is None else (canvas, canvas_meta(canvas), {})
    chat = compact_chat(content)
    return None if chat is None else (chat[0], _tree_meta(chat[0]), chat[1])


def _compact_document(scope: UserScope, key: str, *, apply: bool) -> tuple[int, int]:
    """Bytes of the document before and after, both 0 when it stays."""
    with scope.connection() as connection, connection.transaction():
        row = connection.execute(
            "SELECT content FROM documents WHERE user_id = %s AND key = %s AND NOT is_dir FOR UPDATE",
            (scope.user_id, key),
            binary=True,
        ).fetchone()
        compacted = _compacted(key, bytes(row[0])) if row else None
        if row is None or compacted is None:
            return 0, 0
        document, meta, files = compacted
        after = dump_json(document)
        if apply:
            assets = AssetStore(scope)
            for path, content in files.items():
                if assets.stat(path) is None:
                    assets.write("sandbox", path, content, mime=PLOTLY_MEDIA_TYPE)
            # `hosts` is recorded beside a PDF's annotations and not derived from them
            version = connection.execute(
                """
                UPDATE documents SET content = %s, version = version + 1,
                    meta = %s::jsonb || jsonb_strip_nulls(jsonb_build_object('hosts', meta -> 'hosts'))
                        || jsonb_build_object('version', version + 1)
                WHERE user_id = %s AND key = %s
                RETURNING version
                """,
                (after, None if meta is None else Jsonb(meta), scope.user_id, key),
            ).fetchone()[0]
            scope.record(connection, kind="document", key=key, operation="write", version=version)
    return len(row[0]), len(after)


def compact(pool: ConnectionPool, *, apply: bool) -> dict[str, tuple[int, int, int]]:
    """Documents, bytes before and bytes after of what was, or would be, compacted, for canvases and chats."""
    with pool.connection() as connection:
        keys: list[tuple[UUID, str]] = connection.execute(
            "SELECT user_id, key FROM documents WHERE NOT is_dir AND (key LIKE '%.canvas' OR key LIKE '%.json') ORDER BY user_id, key"
        ).fetchall()
    totals = {"canvases": (0, 0, 0), "chats": (0, 0, 0)}
    for user_id, key in keys:
        if not is_canvas_key(key) and not _is_chat_key(key):
            continue
        before, after = _compact_document(UserScope(pool, user_id), key, apply=apply)
        if before:
            kind = "canvases" if is_canvas_key(key) else "chats"
            count, total_before, total_after = totals[kind]
            totals[kind] = (count + 1, total_before + before, total_after + after)
    return totals


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--apply", action="store_true", help="write the changes")
    parser.add_argument("--backup", type=Path, help="a dump of the database made within the last hour, required by --apply")
    arguments = parser.parse_args()
    if arguments.apply:
        backup = arguments.backup
        if backup is None or not backup.is_file() or backup.stat().st_size == 0:
            parser.error("--apply needs --backup with a dump of the database")
        if time.time() - backup.stat().st_mtime > _MAX_BACKUP_AGE_SECONDS:
            parser.error(f"{backup} is older than an hour: dump the database again")
    with ConnectionPool(database_url(), min_size=1, max_size=2) as pool:
        totals = compact(pool, apply=arguments.apply)
    for kind, (count, before, after) in totals.items():
        print(f"{'compacted' if arguments.apply else 'would compact'} {count} {kind}: {before} -> {after} bytes")


if __name__ == "__main__":
    main()
