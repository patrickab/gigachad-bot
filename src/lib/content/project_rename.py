"""Rename a project, or move one stored document or disk file, together with every stored reference to it."""
from __future__ import annotations

from pathlib import Path
import re
from typing import TYPE_CHECKING, Any, Callable, Iterable, Iterator, LiteralString
from urllib.parse import quote

from psycopg.errors import UniqueViolation
from psycopg.types.json import Jsonb

import config
from lib.content import workbench
from lib.content.canvas_store import InvalidCanvasSnapshot, canonical_snapshot, is_canvas_key, log_rewrite
from lib.content.project_store import may_move_project_folders
from lib.content.workbench_links import owe_new_paths
from lib.foundation.clock import utc_now_iso
from lib.foundation.json_io import dump_json, load_json
from lib.host_files.project_folder import project_folder
from lib.storage.changes import UserScope
from lib.storage.data_store import NameTaken, StorageConflictError
from lib.storage.storage_namespace import (
    ATTACHMENT,
    CHAT,
    GRAPH,
    NOTE,
    PROJECT,
    PROJECTS_META,
    PROMPT,
    SANDBOX,
    WORKBENCH,
    WORKBENCH_CHATS,
    project_json,
)

if TYPE_CHECKING:
    from uuid import UUID

    from psycopg import Connection

SLUG_FIELDS = {"project_slug", "projectSlug", "slug"}
HISTORY_FIELDS = {"history_file", "historyFile", "parent_file", "filename"}
# App namespaces whose documents may link into a project; others (e.g. `model/`) are never interpreted.
CONTENT_NAMESPACES = {CHAT, PROJECT, NOTE, GRAPH, SANDBOX, PROMPT, WORKBENCH}
# What may follow a project's slug in a reference; any other character makes it a similarly named project.
SLUG_END = r"(?=/|[?#\s)\]\"']|$)"
JSON_SUFFIXES = (".json", ".canvas", ".snap")
TEXT_SUFFIXES = (".md", ".txt", ".c4")
# Matched by Python and by PostgreSQL: only syntax both understand alike.
_REWRITABLE_KEY = (
    rf"(?s)\A(?:{'|'.join(sorted(CONTENT_NAMESPACES))})/"
    rf".*(?:{'|'.join(re.escape(suffix) for suffix in JSON_SUFFIXES + TEXT_SUFFIXES)})\Z"
)
# Condition on `documents` that selects what `rewritable` accepts.
REWRITABLE_SQL = "key ~ %s"
REWRITABLE_PARAMS = (_REWRITABLE_KEY,)


def rewritable(key: str) -> bool:
    """Whether the document at *key* may hold references a move rewrites."""
    return re.search(_REWRITABLE_KEY, key) is not None


class ProjectReferences:
    """Rewrite what refers to project `old` so that it refers to project `new`.

    - Rewritten: the project's storage keys, links and asset URLs, slug fields, and disk paths under a moved directory of
      `directories`, given as `(old, new)` pairs
    - Prose, other disk paths and similarly named projects stay unchanged
    """

    def __init__(self, old: str, new: str, directories: Iterable[tuple[str, str]] = ()) -> None:
        self.old, self.new = old, new
        self._namespaces = [f"{prefix}/" for prefix in (CHAT, PROJECT, GRAPH, f"{ATTACHMENT}/project")]
        sources = "|".join(re.escape(namespace + old) for namespace in self._namespaces)
        self._link = re.compile(rf"(?<![\w/.-])({sources}){SLUG_END}")
        # `~` and `:` before the root mark a disk path (`~/api/...`, `host:/api/...`), not a root-relative URL.
        self._asset_url = re.compile(
            rf"(?<![\w/.~:-])((?:https?://[^\s\"'<>()?#]+?)?/api/assets/{ATTACHMENT}/project/)"
            rf"(?:{re.escape(old)}|{re.escape(quote(old))}){SLUG_END}"
        )
        self._directories = dict(directories)
        moved = "|".join(re.escape(directory) for directory in self._directories)
        self._path = re.compile(rf"(?<![\w/.-])({moved}){SLUG_END}") if moved else None

    def key(self, value: str) -> str:
        for namespace in self._namespaces:
            old = namespace + self.old
            if value == old or value.startswith(old + "/"):
                return namespace + self.new + value[len(old):]
        return value

    def path(self, value: str) -> str:
        return self._path.sub(lambda match: self._directories[match.group(1)], value) if self._path else value

    def text(self, value: str) -> str:
        with_new_links = self._link.sub(lambda match: self.key(match.group(1)), value)
        with_new_asset_urls = self._asset_url.sub(lambda match: match.group(1) + quote(self.new), with_new_links)
        return self.path(with_new_asset_urls)

    def value(self, value: Any, field: str = "") -> Any:  # noqa: ANN401 - any stored JSON value
        if isinstance(value, dict):
            return {self.path(key): self.value(item, key) for key, item in value.items()}
        if isinstance(value, list):
            return [self.value(item, field) for item in value]
        if not isinstance(value, str):
            return value
        if field in SLUG_FIELDS:
            return self.new if value == self.old else value
        if field in HISTORY_FIELDS and value.startswith(self.old + "/"):
            return self.new + value[len(self.old):]
        return self.text(value)

    def content(self, key: str, content: bytes) -> bytes:
        return _rewrite_content(key, content, self.text, self.value)


class KeyReference:
    """Rewrite what refers to the key or disk path `old`, JSON object keys included, so that it refers to `new`."""

    def __init__(self, old: str, new: str) -> None:
        self.old, self.new = old, new
        self._link = re.compile(rf"(?<![\w/.-]){re.escape(old)}(?=[?#\s)\]\"']|$)")

    def text(self, value: str) -> str:
        return self._link.sub(lambda _: self.new, value)

    def value(self, value: Any) -> Any:  # noqa: ANN401 - any stored JSON value
        if isinstance(value, dict):
            return {self.text(key): self.value(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self.value(item) for item in value]
        return self.text(value) if isinstance(value, str) else value

    def content(self, key: str, content: bytes) -> bytes:
        return _rewrite_content(key, content, self.text, self.value)


def _parsed(key: str, content: bytes) -> Any:  # noqa: ANN401 - any stored JSON value
    """The JSON value of a document, a canvas in its canonical shape."""
    if is_canvas_key(key):
        # Entity IDs a canvas does not store are derived from its paths: fixed before the rewrite, open clients keep theirs.
        try:
            return canonical_snapshot(content)
        except InvalidCanvasSnapshot:
            pass  # No client can open it, its references are rewritten like those of any JSON document.
    return load_json(content)


def _rewrite_content(key: str, content: bytes, text: Callable[[str], str], value: Callable[[Any], Any]) -> bytes:
    """The document *content* with its references rewritten by *text* or *value*, unchanged when it is not `rewritable`."""
    if not rewritable(key):
        return content
    try:
        if key.endswith(TEXT_SUFFIXES):
            return text(content.decode()).encode()
        data = _parsed(key, content)
    except ValueError:
        return content
    updated = value(data)
    if key == WORKBENCH_CHATS:
        updated = owe_new_paths(data, updated)
    return content if updated == data else dump_json(updated)


def _is_escaped_in_json(needle: str) -> bool:
    """Whether *needle* never appears literally in JSON text, because it has a `"`, a `\\` or a control character."""
    return any(char in '"\\' or char < " " for char in needle)


def _documents_naming(needle: str) -> tuple[LiteralString, tuple[Any, ...]]:
    """SQL condition on `documents`, with its parameters, for the rewritable ones that may hold *needle*."""
    # Stored JSON may escape non-ASCII characters too (`\u00fc`), so a byte search could miss them.
    if _is_escaped_in_json(needle) or not needle.isascii():
        return REWRITABLE_SQL, REWRITABLE_PARAMS
    # CASE fixes the order: PostgreSQL would run the cheaper-looking byte search first, also through large binary files.
    return f"CASE WHEN {REWRITABLE_SQL} THEN position(%s IN content) > 0 ELSE false END", (*REWRITABLE_PARAMS, needle.encode())


def _is_named_by_other_users(scope: UserScope, slug: str, directory_moves: list[tuple[str, str]]) -> bool:
    """Whether a document of another user holds a path into a folder of *directory_moves*, which end in *slug*."""
    paths = ProjectReferences(slug, slug, directory_moves)  # Keeps the slug: only paths into the folders change.
    naming_slug, naming_params = _documents_naming(slug)
    with scope.pool.connection() as connection:
        rows = connection.execute(
            f"SELECT key, content FROM documents WHERE ({naming_slug}) AND NOT is_dir AND user_id IS DISTINCT FROM %s",
            (*naming_params, scope.user_id),
            binary=True,
        ).fetchall()
    return any(paths.content(key, bytes(content)) != bytes(content) for key, content in rows)


def _rewrite_canvas_mutations(connection: Connection, user_id: UUID, value: Callable[[Any], Any], needle: str) -> None:
    """Apply *value* to the logged canvas mutations that name *needle*, so that a replay yields the rewritten references."""
    escaped = _is_escaped_in_json(needle)
    mutations = connection.execute(
        "SELECT mutation_id, value FROM canvas_mutations WHERE user_id = %s AND value IS NOT NULL"
        f"{'' if escaped else ' AND (strpos(value::text, %s) > 0 OR strpos(value::text, %s) > 0)'} FOR UPDATE",
        (user_id,) if escaped else (user_id, needle, quote(needle)),
    ).fetchall()
    for mutation_id, stored in mutations:
        updated = value(stored)
        if updated != stored:
            connection.execute("UPDATE canvas_mutations SET value = %s WHERE mutation_id = %s", (Jsonb(updated), mutation_id))


def renamed_documents(
    rows: Iterable[tuple[str, bytes | None, bool]], refs: ProjectReferences, name: str, linked_roots: Iterable[str],
) -> Iterator[tuple[str, str, bytes | None]]:
    """Yield `(source_key, target_key, content)` for each document the rename changes.

    - `rows` are `(key, content, is_dir)` of every document of the user. Content is None where it cannot change, never for
      the catalog and the old `project.json`
    - A disk folder linked by having the old slug's name stays linked
    """
    project_key = project_json(refs.old)
    for key, content, is_dir in rows:
        target = refs.key(key)
        updated = content if is_dir or content is None else refs.content(key, content)
        if key == PROJECTS_META:
            meta = load_json(updated)
            entry = next(project for project in meta["projects"] if project["slug"] == refs.new)
            entry.update(name=name, updatedAt=utc_now_iso())
            updated = dump_json(meta)
        elif key == project_key:
            project = load_json(updated)
            linked_root = project_folder(refs.old, project.get("linked_root"), linked_roots)
            if linked_root:
                project["linked_root"] = linked_root
            updated = dump_json(project)
        if target != key or updated != content:
            yield key, target, updated


class PostgresProjectRenamer:
    """Renames projects of one user."""

    def __init__(self, scope: UserScope, *, has_host_access: bool) -> None:
        self._scope = scope
        self._has_host_access = has_host_access

    def rename(self, slug: str, new_slug: str, name: str) -> None:
        """Move a project's documents, assets and workbench folders to `new_slug` and rewrite every reference to them.

        - All or nothing: NameTaken when a folder or key of `new_slug` is in use
        - Workbench folders that another user shares, or that a login without host access may not move, stay where they are
        """
        root = config.WORKBENCH
        directory_moves = workbench.directory_moves(root, slug, new_slug)
        may_move_folders = may_move_project_folders(
            self._scope.pool, slug, user_id=self._scope.user_id, has_host_access=self._has_host_access,
        )
        moves_folders = may_move_folders and not _is_named_by_other_users(self._scope, slug, directory_moves)
        refs = ProjectReferences(slug, new_slug, directory_moves if moves_folders else ())
        try:
            moves = workbench.move_project_directories(root, slug, new_slug) if moves_folders else []
        except FileExistsError as exc:
            raise NameTaken(str(exc)) from exc
        try:
            self._rename_rows(refs, name)
        except BaseException:
            workbench.restore_directories(moves)
            raise

    def _rename_rows(self, refs: ProjectReferences, name: str) -> None:
        user_id = self._scope.user_id
        always_read = [PROJECTS_META, project_json(refs.old)]
        # The moved workbench folders end in the old slug, so this finds paths into them too.
        naming_slug, naming_params = _documents_naming(refs.old)
        try:
            with self._scope.connection() as connection, connection.transaction():
                rows = connection.execute(
                    f"SELECT key, CASE WHEN key = ANY(%s) OR ({naming_slug}) THEN content END, is_dir FROM documents"
                    " WHERE user_id = %s ORDER BY key FOR UPDATE",
                    (always_read, *naming_params, user_id),
                    binary=True,
                ).fetchall()
                roots = [path for (path,) in connection.execute(
                    "SELECT path FROM vault_roots WHERE user_id = %s ORDER BY created_at, path", (user_id,),
                ).fetchall()]
                documents = [(key, None if content is None else bytes(content), is_dir) for key, content, is_dir in rows]
                stored = {key: content for key, content, _ in documents}
                for source, target, content in renamed_documents(documents, refs, name, roots):
                    # A row whose content cannot change moves by key only: its content is neither sent nor re-hashed.
                    written = "" if content is None else ", content = %s"
                    version = connection.execute(
                        f"UPDATE documents SET key = %s{written}, version = version + 1, updated_at = now()"
                        " WHERE user_id = %s AND key = %s RETURNING version",
                        (target, *([] if content is None else [content]), user_id, source),
                    ).fetchone()[0]
                    # Canvas shares and log keys follow the document FK ON UPDATE CASCADE.
                    previous = stored[source]
                    if previous is not None and content is not None and is_canvas_key(target):
                        log_rewrite(connection, user_id, target, previous, content)
                    if source != target:
                        self._scope.record(connection, kind="document", key=source, operation="move")
                    self._scope.record(
                        connection, kind="document", key=target, operation="move" if source != target else "write", version=version,
                    )
                assets = connection.execute("SELECT logical_path FROM assets WHERE user_id = %s FOR UPDATE", (user_id,)).fetchall()
                for (source,) in assets:
                    target = refs.key(source)
                    if target == source:
                        continue
                    version = connection.execute(
                        "UPDATE assets SET logical_path = %s, version = version + 1, updated_at = now()"
                        " WHERE user_id = %s AND logical_path = %s RETURNING version",
                        (target, user_id, source),
                    ).fetchone()[0]
                    self._scope.record(connection, kind="asset", key=source, operation="move")
                    self._scope.record(connection, kind="asset", key=target, operation="move", version=version)
                _rewrite_canvas_mutations(connection, user_id, refs.value, refs.old)
        except UniqueViolation as exc:
            raise NameTaken("Project rename destination already exists; reload before saving") from exc


class PostgresKeyRelocator:
    """Moves single documents of one user together with every stored reference to them."""

    def __init__(self, scope: UserScope) -> None:
        self._scope = scope

    def relocate(self, old: str, new: str) -> None:
        """Point every reference to `old` at `new` and move the stored document there. Each may be a storage key or a disk path.

        - Files on disk are the caller's: a disk path `old` is only repointed, for a disk path `new` the stored `old` is deleted
        - All or nothing: NameTaken when the key `new` is in use, StorageConflictError when the stored `old` is gone
        """
        refs = KeyReference(old, new)
        user_id = self._scope.user_id
        naming_old, naming_params = _documents_naming(old)
        try:
            with self._scope.connection() as connection, connection.transaction():
                rows = connection.execute(
                    "SELECT key, content FROM documents WHERE user_id = %s AND NOT is_dir AND key <> %s"
                    f" AND {naming_old} ORDER BY key FOR UPDATE",
                    (user_id, old, *naming_params),
                    binary=True,
                ).fetchall()
                for key, stored in rows:
                    content = bytes(stored)
                    updated = refs.content(key, content)
                    if updated == content:
                        continue
                    version = connection.execute(
                        "UPDATE documents SET content = %s, version = version + 1, updated_at = now()"
                        " WHERE user_id = %s AND key = %s RETURNING version",
                        (updated, user_id, key),
                    ).fetchone()[0]
                    if is_canvas_key(key):
                        log_rewrite(connection, user_id, key, content, updated)
                    self._scope.record(connection, kind="document", key=key, operation="write", version=version)
                _rewrite_canvas_mutations(connection, user_id, refs.value, old)
                if Path(old).is_absolute():
                    self._scope.record(connection, kind="document", key=old, operation="move", moved_to=new)
                    self._scope.record(connection, kind="document", key=new, operation="move")
                elif Path(new).is_absolute():
                    connection.execute("DELETE FROM documents WHERE user_id = %s AND key = %s", (user_id, old))
                    self._scope.record(connection, kind="document", key=old, operation="move", moved_to=new)
                else:
                    # Canvas shares and log keys follow the document FK ON UPDATE CASCADE.
                    moved = connection.execute(
                        "UPDATE documents SET key = %s, version = version + 1, updated_at = now()"
                        " WHERE user_id = %s AND key = %s RETURNING version",
                        (new, user_id, old),
                    ).fetchone()
                    if moved is None:
                        raise StorageConflictError(f"{old} was moved or deleted on another device; reload before moving it")
                    self._scope.record(connection, kind="document", key=old, operation="move", moved_to=new)
                    self._scope.record(connection, kind="document", key=new, operation="move", version=moved[0])
        except UniqueViolation as exc:
            raise NameTaken(f"Destination already exists: {new}") from exc
