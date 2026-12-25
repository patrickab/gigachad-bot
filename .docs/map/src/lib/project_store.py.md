# `src/lib/project_store.py`

Stores a user's projects: the catalog, and each project's kanban cards, open tabs, file list and linked folder.

Projects are created, listed and changed through here, so slugs stay unique and parallel changes this store makes to the catalog or to one project's state do not lose each other. The project rename and the chat store, when it deletes a chat, write these documents themselves. Renaming to another slug is handed to an injected rename function, and deleting a project reports what it held so shared data can be cleaned up afterwards.

Consumes:
- The chat store and its JSON documents with revisions
- An injected function that moves a whole project to a new slug
- Storage keys for the catalog and the per-project state file
- The rule of `lib.project_folder` for which folder is a project's

Provides:
- Catalog and project state changes that are retried on a concurrent write instead of overwriting it
- A project list with each project's `folder`, resolved over the mounts the caller passes
- Display names for project files, separate from the file names on disk
- A mark per project file naming the PDF it was extracted from (`extraction_of`)
- Referencing several files in one write of the project state; an already referenced one keeps its place, name and mark
- The project linked to a mounted folder, created on demand; parallel calls for one folder end with one project
- On delete, the chats, files and stored documents the project held, for the caller to release

Invariants:
- A change to the catalog or to project state may run several times on freshly read state, so it must have no side effects beyond its result
- A new project's catalog entry and its project.json are written in one commit: a parallel search for a folder's project that sees the entry must also see its link
- A display name equal to the file's own name is stored as no name

State:
- The catalog lives in one document in the chat namespace, each project's state in its own project.json there

Facts:
- Listing without mounts resolves `folder` from `linked_root` alone
- Saving a tab writes the chat first, so a refused chat save leaves the tab as it was, while a `project.json` that keeps changing raises after the chat is stored
- The write that first creates the catalog or a project.json has no revision to guard it, so two first writes at the same moment can lose one
- A taken project directory is refused only when the current catalog has no entry for it, else the creation runs again: the entry came from a parallel creation
- Changing a project deleted meanwhile raises FileNotFoundError instead of storing its entry again
- A file entry is a plain path, or an object with path and `name` and/or `extraction_of`; a rewrite of the list drops any other key
- Replacing a file's path also repoints the marks that name it
- The lookup of states by slug reads projects of every user, unlike the store itself
- Deleting a project records its stored documents but does not delete them; that is the later release's job

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/chat_store.py`](chat_store.py.md)
- [`src/lib/clock.py`](clock.py.md)
- [`src/lib/data_store.py`](data_store.py.md)
- [`src/lib/naming.py`](naming.py.md)
- [`src/lib/project_folder.py`](project_folder.py.md)
- [`src/lib/references.py`](references.py.md)
- [`src/lib/storage_namespace.py`](storage_namespace.py.md)

## Imported by

- [`src/backend/routes/architecture.py`](../backend/routes/architecture.py.md)
- [`src/backend/routes/deps.py`](../backend/routes/deps.py.md)
- [`src/backend/routes/documents.py`](../backend/routes/documents.py.md)
- [`src/backend/routes/file_attach.py`](../backend/routes/file_attach.py.md)
- [`src/backend/routes/plugins.py`](../backend/routes/plugins.py.md)
- [`src/backend/routes/projects.py`](../backend/routes/projects.py.md)
- [`src/backend/routes/threads.py`](../backend/routes/threads.py.md)
- [`src/backend/routes/tool_server.py`](../backend/routes/tool_server.py.md)
- [`src/backend/routes/workbench.py`](../backend/routes/workbench.py.md)
- [`src/lib/architecture_service.py`](architecture_service.py.md)
- [`src/lib/document_service.py`](document_service.py.md)
- [`src/lib/project_rename.py`](project_rename.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ProjectStore`](#interface-ProjectStore) | class | ×10 | ×49 | Owns all project-catalog reads/writes, slug generation, kanban CRUD, and tab management. | `src/lib/project_store.py:103-482` |
| [`may_move_project_folders`](#interface-may_move_project_folders) | function | ×2 | ×2 | Whether a rename by *user_id* of project *slug* may take the host's folders of that name along. | `src/lib/project_store.py:94-100` |
| [`ProjectExists`](#interface-ProjectExists) | class | ×1 | ×1 | A new project's directory is already taken. | `src/lib/project_store.py:30-31` |
| [`project_states`](#interface-project_states) | function | ×1 | ×1 | `(slug, state)` of the projects in *slugs*, of every user but *except_user*: for callers that know a folder, not its… | `src/lib/project_store.py:83-91` |
| [`ProjectFile`](#interface-ProjectFile) | class | ×0 | ×0 | What a project says about a file it references. | `src/lib/project_store.py:35-48` |
| [`Rename`](#interface-Rename) | constant | ×0 | ×0 |  | `src/lib/project_store.py:27` |

<a id="interface-ProjectStore"></a>

**`ProjectStore`** · `src/lib/project_store.py:103-482` · class · ×10 files · ×49 uses

```python
class ProjectStore
```

Owns all project-catalog reads/writes, slug generation, kanban CRUD, and tab management.

<a id="interface-may_move_project_folders"></a>

**`may_move_project_folders`** · `src/lib/project_store.py:94-100` · function · ×2 files · ×2 uses

```python
def may_move_project_folders(pool: ConnectionPool, slug: str, *, user_id: UUID, has_host_access: bool) -> bool
```

Whether a rename by *user_id* of project *slug* may take the host's folders of that name along.

- Such folders (workbench, plugins) are one per host and named by slug, which is unique per user only
- Only a login with host access moves them, and never from under another user's project of that name

<a id="interface-ProjectExists"></a>

**`ProjectExists`** · `src/lib/project_store.py:30-31` · class · ×1 files · ×1 uses

```python
class ProjectExists(ValueError)
```

A new project's directory is already taken.

<a id="interface-project_states"></a>

**`project_states`** · `src/lib/project_store.py:83-91` · function · ×1 files · ×1 uses

```python
def project_states(pool: ConnectionPool, slugs: list[str], *, except_user: UUID | None = None) -> list[tuple[str, dict[str, Any]]]
```

`(slug, state)` of the projects in *slugs*, of every user but *except_user*: for callers that know a folder, not its owner.

<a id="interface-ProjectFile"></a>

**`ProjectFile`** · `src/lib/project_store.py:35-48` · class · ×0 files · ×0 uses

```python
class ProjectFile
```

What a project says about a file it references.

Attributes
----------
name : str | None
    Display name, None -> shown under its file name.
extraction_of : str | None
    Path of the PDF this Markdown was extracted from, None -> not marked as an extraction.
    Relocating the PDF rewrites it like every stored path.

<a id="interface-Rename"></a>

**`Rename`** · `src/lib/project_store.py:27` · constant · ×0 files · ×0 uses

```python
Rename
```
