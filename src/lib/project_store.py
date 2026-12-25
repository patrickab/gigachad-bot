"""Single seam for all project catalog I/O, slug logic, kanban CRUD, and tab management."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any, Callable
import uuid

from lib.chat_store import GUARDED_ATTEMPTS, ChatStore
from lib.clock import utc_now_iso
from lib.data_store import StorageConflictError
from lib.naming import slugify
from lib.storage_namespace import PROJECTS_META, project_dir, project_document_prefix, project_json

if TYPE_CHECKING:
    from uuid import UUID

    from psycopg_pool import ConnectionPool

    from lib.references import Released

# Moves a project to a new slug: `(slug, new_slug, name)`.
Rename = Callable[[str, str, str], None]


class ProjectExists(ValueError):
    """A new project's directory is already taken."""


@dataclass(frozen=True)
class ProjectFile:
    """What a project says about a file it references.

    Attributes
    ----------
    name : str | None
        Display name, None -> shown under its file name.
    extraction_of : str | None
        Path of the PDF this Markdown was extracted from, None -> not marked as an extraction.
        Relocating the PDF rewrites it like every stored path.
    """

    name: str | None = None
    extraction_of: str | None = None


def _files_of(data: dict[str, Any]) -> dict[str, ProjectFile]:
    """A project state's files by referenced path, in reference order.

    `files` entries are a plain path, or `{"path", "name", "extraction_of"}` for a file with any of the latter two.
    """
    files: dict[str, ProjectFile] = {}
    for entry in data.get("files", []):
        if isinstance(entry, dict):
            if entry.get("path"):
                files[str(entry["path"])] = ProjectFile(entry.get("name") or None, entry.get("extraction_of") or None)
        else:
            files[str(entry)] = ProjectFile()
    return files


def _entry_of(path: str, file: ProjectFile) -> str | dict[str, str]:
    """The `files` entry that stores *file* (see `_files_of`)."""
    said = {key: value for key, value in asdict(file).items() if value is not None}
    return {"path": path, **said} if said else path


def _file_names(data: dict[str, Any]) -> dict[str, str]:
    """The display names a project state *data* sets, by path; files shown under their own name are left out."""
    return {path: file.name for path, file in _files_of(data).items() if file.name is not None}


def _sorted_by_name(files: dict[str, str | None]) -> list[tuple[str, str]]:
    """`(path, display name)` pairs, a missing name filled in by the file name, sorted case-insensitively by name."""
    named = [(path, name or PurePosixPath(path).name) for path, name in files.items()]
    return sorted(named, key=lambda item: item[1].lower())


def project_states(pool: ConnectionPool, slugs: list[str], *, except_user: UUID | None = None) -> list[tuple[str, dict[str, Any]]]:
    """`(slug, state)` of the projects in *slugs*, of every user but *except_user*: for callers that know a folder, not its owner."""
    keys = {project_json(slug): slug for slug in slugs}
    with pool.connection() as connection:
        rows = connection.execute(
            "SELECT key, content FROM documents WHERE key = ANY(%s) AND NOT is_dir AND user_id IS DISTINCT FROM %s",
            (list(keys), except_user),
        ).fetchall()
    return [(keys[key], json.loads(content)) for key, content in rows]


def may_move_project_folders(pool: ConnectionPool, slug: str, *, user_id: UUID, has_host_access: bool) -> bool:
    """Whether a rename by *user_id* of project *slug* may take the host's folders of that name along.

    - Such folders (workbench, plugins) are one per host and named by slug, which is unique per user only
    - Only a login with host access moves them, and never from under another user's project of that name
    """
    return has_host_access and not project_states(pool, [slug], except_user=user_id)


class ProjectStore:
    """Owns all project-catalog reads/writes, slug generation, kanban CRUD, and tab management."""

    def __init__(self, chat_store: ChatStore, *, rename: Rename) -> None:
        self._chats = chat_store
        self._docs = chat_store.docs
        self._rename = rename

    def _read_json(self, key: str, default: dict[str, Any]) -> dict[str, Any]:
        """Return *default* when the key is missing or holds invalid or non-object JSON."""
        data = self._docs.read(key)
        return data if isinstance(data, dict) else default

    def _read_meta(self) -> dict[str, Any]:
        return self._read_json(PROJECTS_META, {"projects": []})

    def _update_meta(self, change: Callable[[dict[str, Any]], dict[str, Any] | None]) -> None:
        """Apply *change* to the project catalog, rerun on the current catalog after a conflict (see `_update_json`)."""
        self._update_json(PROJECTS_META, {"projects": []}, change)

    @staticmethod
    def _find_entry(meta: dict[str, Any], slug: str) -> dict[str, Any] | None:
        return next((p for p in meta.get("projects", []) if p.get("slug") == slug), None)

    def _require_entry(self, meta: dict[str, Any], slug: str) -> dict[str, Any]:
        """The entry of project *slug* in the catalog *meta*. Raises FileNotFoundError when the project is unknown."""
        entry = self._find_entry(meta, slug)
        if not entry:
            raise FileNotFoundError(f"Project not found: {slug}")
        project_dir(slug)  # A malformed catalog slug raises ValueError before any write.
        return entry

    def _require(self, slug: str) -> tuple[dict[str, Any], dict[str, Any]]:
        """The catalog and the entry of project *slug*. Raises FileNotFoundError when the project is unknown."""
        meta = self._read_meta()
        return meta, self._require_entry(meta, slug)

    def require(self, slug: str) -> None:
        """Raise FileNotFoundError when the catalog has no project *slug*."""
        self._require(slug)

    @staticmethod
    def _unique_slug(meta: dict[str, Any], base: str) -> str:
        existing = {p.get("slug") for p in meta.get("projects", [])}
        slug = base
        i = 2
        while slug in existing:
            slug = f"{base}-{i}"
            i += 1
        return slug

    @staticmethod
    def _default_project() -> dict[str, Any]:
        return {"kanban": [], "tabs": [], "files": []}

    def _read_project(self, slug: str) -> dict[str, Any]:
        return self._read_json(project_json(slug), self._default_project())

    def _read_projects(self, slugs: list[str]) -> list[dict[str, Any]]:
        """The state of each project in *slugs*, read in one round trip, defaulted like `_read_project`."""
        stored = self._docs.read_many(project_json(slug) for slug in slugs)
        return [data if isinstance(data := stored[project_json(slug)], dict) else self._default_project() for slug in slugs]

    def _projects(self, meta: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        """The slug and state of every project in the catalog *meta*, read in one round trip."""
        slugs = [p["slug"] for p in meta.get("projects", [])]
        return list(zip(slugs, self._read_projects(slugs), strict=True))

    def list_projects(self) -> list[dict[str, Any]]:
        entries = self._read_meta().get("projects", [])
        return [
            {
                "name": p["name"],
                "slug": p["slug"],
                "archived": p.get("archived", False),
                "tabs": data.get("tabs", []),
                "linked_root": data.get("linked_root"),
                "file_names": _file_names(data),
            }
            for p, data in zip(entries, self._read_projects([p["slug"] for p in entries]), strict=True)
        ]

    def get_project(self, slug: str) -> dict[str, Any]:
        _, entry = self._require(slug)
        data = self._read_project(slug)
        return {"name": entry["name"], "slug": entry["slug"], "kanban": data.get("kanban", []), "tabs": data.get("tabs", []),
                "linked_root": data.get("linked_root")}

    def ensure_folder_project(self, folder: str) -> str:
        """Slug of the project linked to the mounted *folder*, creating one named after it when none is.

        - Linked: its `linked_root` is *folder*, or it has none and its slug is the folder's name (as `ArchitectureStore`)
        - Parallel calls for one folder share one project: the search runs again when the catalog changed since
        """
        slug = ""

        def add_unless_linked(meta: dict[str, Any]) -> dict[str, dict[str, Any]]:
            nonlocal slug
            linked_slug = self._folder_project(meta, folder)
            if linked_slug is not None:
                slug = linked_slug
                return {}
            slug, writes = self._new_project(meta, PurePosixPath(folder).name.strip(), {"linked_root": folder})
            return writes

        self._update_documents(PROJECTS_META, {"projects": []}, add_unless_linked)
        return slug

    def _folder_project(self, meta: dict[str, Any], folder: str) -> str | None:
        """Slug of the project in the catalog *meta* linked to *folder*, None when none is."""
        folder_name = PurePosixPath(folder).name
        for slug, data in self._projects(meta):
            linked_root = data.get("linked_root")
            if linked_root == folder or (not linked_root and slug == folder_name):
                return slug
        return None

    def create_project(self, name: str) -> dict[str, Any]:
        """Catalog a new project under a free slug."""
        name = name.strip()
        slug = ""

        def add(meta: dict[str, Any]) -> dict[str, dict[str, Any]]:
            nonlocal slug
            slug, writes = self._new_project(meta, name, {})
            return writes

        self._update_documents(PROJECTS_META, {"projects": []}, add)
        return {"name": name, "slug": slug, "kanban": [], "tabs": []}

    def _new_project(self, meta: dict[str, Any], name: str, state: dict[str, Any]) -> tuple[str, dict[str, dict[str, Any]]]:
        """A free slug for a project *name*, and the documents that add it to the catalog *meta* with *state* in its `project.json`.

        Both are written in one commit, so who sees the entry also sees the folder it is linked to.
        """
        if not name:
            raise ValueError("Project name required")
        slug = self._unique_slug(meta, slugify(name, fallback="project"))
        if self._docs.exists(project_dir(slug)):
            if self._find_entry(self._read_meta(), slug):
                raise StorageConflictError(f"Project {slug} was created meanwhile")
            raise ProjectExists(f"Project already exists: {slug}")
        now = utc_now_iso()
        entry = {"name": name, "slug": slug, "createdAt": now, "updatedAt": now}
        return slug, {
            PROJECTS_META: {**meta, "projects": [*meta.get("projects", []), entry]},
            project_json(slug): {"kanban": [], "tabs": [], **state},
        }

    def update_project(self, slug: str, name: str | None = None, *, archived: bool | None = None) -> dict[str, Any]:
        """Update archival and name. A name with another slug moves the whole project to that slug."""
        meta, _ = self._require(slug)
        changes: dict[str, Any] = {}
        if name is not None:
            name = name.strip()
            if not name:
                raise ValueError("Project name required")
            new_slug = slugify(name, fallback="project")
            if new_slug != slug:
                if self._find_entry(meta, new_slug):
                    raise StorageConflictError(f"Project already exists: {new_slug}")
                self._rename(slug, new_slug, name)
                self._chats.invalidate_index()
                slug = new_slug
            changes["name"] = name
        if archived is not None:
            changes["archived"] = archived
        if changes:
            changes["updatedAt"] = utc_now_iso()
        entry: dict[str, Any] = {}

        def change_entry(meta: dict[str, Any]) -> dict[str, Any] | None:
            nonlocal entry
            entry = self._require_entry(meta, slug)
            entry.update(changes)
            return meta if changes else None

        self._update_meta(change_entry)
        return {"name": entry["name"], "slug": slug, "archived": entry.get("archived", False)}

    def delete_project(self, slug: str, *, released: Released | None = None) -> dict[str, str]:
        """Delete the project's chats and catalog entry, recording its chats, files and stored documents in *released*."""
        self._require(slug)
        if released is not None:
            released.refs.update(self.list_files(slug))
            released.refs.update(e.key for e in self._docs.list(project_document_prefix(slug), recursive=True) if not e.is_dir)
        if self._docs.exists(project_dir(slug)):
            if released is not None:
                self._chats.release_chats_under(project_dir(slug), slug, released)
            self._docs.delete(project_dir(slug), recursive=True)
            self._chats.invalidate_index()
        self._update_meta(lambda meta: {**meta, "projects": [p for p in meta.get("projects", []) if p.get("slug") != slug]})
        return {"status": "ok"}

    def _update_project(self, slug: str, change: Callable[[dict[str, Any]], dict[str, Any] | None]) -> None:
        """Apply *change* to project *slug*'s `project.json`, rerun on its current state after a conflict (see `_update_json`)."""
        self._update_json(project_json(slug), self._default_project(), change)

    def _update_json(
        self, key: str, default: dict[str, Any], change: Callable[[dict[str, Any]], dict[str, Any] | None]
    ) -> None:
        """Store what *change* returns for the JSON object at *key*, None for no change (see `_update_documents`)."""
        def documents(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
            changed = change(data)
            return {} if changed is None else {key: changed}

        self._update_documents(key, default, documents)

    def _update_documents(
        self, key: str, default: dict[str, Any], change: Callable[[dict[str, Any]], dict[str, dict[str, Any]]]
    ) -> None:
        """Write the documents *change* returns for the JSON object at *key* (*default* when missing), all in one commit.

        - Guarded by the revision of *key* that *change* was given
        - *change* returns the new documents by key, none for no change, and reruns on fresh state after a conflict
        - *change* raises StorageConflictError itself when it notices that its state is outdated
        - Another writer in between (tab autosave, cards, files, parallel uploads) retries, so no write is lost
        - The write that first creates the file has no revision to guard it
        - Raises StorageConflictError when the file keeps changing
        """
        for _ in range(GUARDED_ATTEMPTS):
            try:
                data, revision = self._docs.read_with_revision(key)
            except FileNotFoundError:
                data, revision = None, None
            if not isinstance(data, dict):
                data = default
            try:
                writes = change(data)
                if writes:
                    self._docs.apply(writes.items(), expected={key: revision} if revision else None)
            except StorageConflictError:
                continue
            return
        raise StorageConflictError(f"{key} kept changing while it was updated")

    def add_card(self, slug: str, title: str, description: str = "", state: str = "backlog") -> dict[str, Any]:
        self._require(slug)
        card = {"id": str(uuid.uuid4()), "title": title, "description": description, "state": state}
        self._update_project(slug, lambda data: {**data, "kanban": [*data.get("kanban", []), card]})
        return card

    def update_card(self, slug: str, card_id: str, updates: dict[str, Any]) -> dict[str, Any]:
        self._require(slug)
        updated: dict[str, Any] = {}

        def change(data: dict[str, Any]) -> dict[str, Any]:
            card = next((c for c in data.get("kanban", []) if c["id"] == card_id), None)
            if card is None:
                raise FileNotFoundError(f"Card not found: {card_id}")
            card.update(updates)
            updated.update(card)
            return data

        self._update_project(slug, change)
        return updated

    def delete_card(self, slug: str, card_id: str) -> dict[str, str]:
        self._require(slug)
        self._update_project(slug, lambda data: {**data, "kanban": [c for c in data.get("kanban", []) if c["id"] != card_id]})
        return {"status": "ok"}

    def save_tab(self, slug: str, filename: str, data: dict[str, Any]) -> dict[str, str]:
        """Save the chat and record its tab; `project.json` is written only when the tab is new or its name or title changed.

        A save `ChatStore.save` refuses leaves the tab as it was.
        """
        self._require(slug)
        saved = self._chats.save(f"{slug}/{filename}", data)
        tab_name = data.get("tab_name")
        title = data.get("title")

        given_labels = {key: label for key, label in (("name", tab_name), ("title", title)) if label is not None}

        def change(project_data: dict[str, Any]) -> dict[str, Any] | None:
            tabs = project_data.get("tabs", [])
            existing = next((t for t in tabs if t["filename"] == filename), None)
            if existing is None:
                return {**project_data, "tabs": [*tabs, {"filename": filename, "name": tab_name, "title": title}]}
            updated = {**existing, **given_labels}
            if updated == existing:
                return None
            return {**project_data, "tabs": [updated if tab is existing else tab for tab in tabs]}

        self._update_project(slug, change)
        return {"status": "ok", "revision": saved["revision"]}

    def list_files(self, slug: str) -> list[str]:
        """List document paths from project.json (arbitrary absolute paths), sorted by display name."""
        return [path for path, _ in self.list_named_files(slug)]

    def list_named_files(self, slug: str) -> list[tuple[str, str]]:
        """The project's `(path, display name)` pairs, sorted by display name."""
        files = self._mutate_files(slug, lambda files: files)
        return _sorted_by_name({path: file.name for path, file in files.items()})

    def extraction_marks(self, slug: str) -> dict[str, str]:
        """The PDF each file marked as an extraction was made from, by the file's path."""
        files = self._mutate_files(slug, lambda files: files)
        return {path: file.extraction_of for path, file in files.items() if file.extraction_of is not None}

    def add_file(self, slug: str, path: str, extraction_of: str | None = None) -> None:
        """Reference *path*, marked as the extraction of the PDF *extraction_of* when given."""
        def add(files: dict[str, ProjectFile]) -> dict[str, ProjectFile]:
            file = files.get(path, ProjectFile())
            if extraction_of is not None:
                file = replace(file, extraction_of=extraction_of)
            return {**files, path: file}

        self._mutate_files(slug, add)

<<<<<<< e179ade430d622544e4d54d78ef357be50a882e1
    def add_files(self, slug: str, paths: list[str]) -> None:
        """Reference *paths* in one write; an already referenced one keeps its place and what is said about it."""
        self._mutate_files(slug, lambda files: files | {path: files.get(path, ProjectFile()) for path in paths})

    def unmark_extraction(self, slug: str, path: str) -> None:
        """Take *path* for the user's own file from now on, as when new content replaced an extraction."""
        self._mutate_files(slug, lambda files: {
            f: replace(file, extraction_of=None) if f == path else file for f, file in files.items()
        })

=======
>>>>>>> 19d981bcb4e370e7e5a33be0ed2643cee8591995
    def remove_file(self, slug: str, path: str) -> None:
        self._mutate_files(slug, lambda files: {f: file for f, file in files.items() if f != path})

    def replace_file(self, slug: str, old: str, new: str, *, name: str | None = None) -> None:
        """Point the reference *old* at *new*, in place and keeping its display name (or showing it as *name*),
        merging when *new* is already referenced. Extractions of *old* follow to *new*."""
        def replaced(path: str, file: ProjectFile) -> ProjectFile:
            if file.extraction_of == old:
                file = replace(file, extraction_of=new)
            if path != old or name is None:
                return file
            return replace(file, name=None if name == PurePosixPath(new).name else name)

        self._mutate_files(slug, lambda files: {
            new if f == old else f: replaced(f, file) for f, file in files.items() if f != old or old == new or new not in files
        })

    def set_file_name(self, slug: str, path: str, name: str) -> None:
        """Show the referenced *path* as *name*; its own file name clears the display name.

        Raises FileNotFoundError when the project does not reference *path*.
        """
        def rename(files: dict[str, ProjectFile]) -> dict[str, ProjectFile]:
            if path not in files:
                raise FileNotFoundError(f"Project file not found: {path}")
            return {**files, path: replace(files[path], name=None if name == PurePosixPath(path).name else name)}

        self._mutate_files(slug, rename)

    def forget_file_names(self, path: str) -> None:
        """Show *path* under its file name in every project that gives it a display name."""
        for slug, data in self._projects(self._read_meta()):
            if path in _file_names(data):
                self._mutate_files(slug, lambda files: {
                    f: replace(file, name=None) if f == path else file for f, file in files.items()
                })

    def _mutate_files(
        self, slug: str, transform: Callable[[dict[str, ProjectFile]], dict[str, ProjectFile]]
    ) -> dict[str, ProjectFile]:
        """Read, transform, and (when changed) persist a project's files by path, in reference order."""
        self._require(slug)
        updated: dict[str, ProjectFile] = {}

        def change(data: dict[str, Any]) -> dict[str, Any] | None:
            nonlocal updated
            current = _files_of(data)
            updated = transform(current)
            if list(updated.items()) == list(current.items()):
                return None
            return {**data, "files": [_entry_of(path, file) for path, file in updated.items()]}

        self._update_project(slug, change)
        return updated

    def list_all_files(self) -> list[str]:
        """Union of every project's documents (the global document pool)."""
        return [path for path, _ in self.list_all_named_files()]

    def list_all_named_files(self) -> list[tuple[str, str]]:
        """The global document pool as `(path, display name)`, named by the first project that names it."""
        files: dict[str, str | None] = {}
        for data in self._read_projects([p["slug"] for p in self._read_meta().get("projects", [])]):
            for path, file in _files_of(data).items():
                if files.get(path) is None:
                    files[path] = file.name
        return _sorted_by_name(files)
