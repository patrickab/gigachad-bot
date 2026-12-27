# `src/lib/content/project_store.py`

Reads and changes the project catalog and each project's state: cards, chat tabs, referenced files, rename, delete.

Consumes:
- The chat store and its JSON documents, shared so that saving a project chat and recording its tab go together

Provides:
- Revision-guarded read-modify-write of the catalog and of project.json, rerun after a conflict
- One project per linked folder, found or created

Facts:
- The write that first creates a JSON file passes no expected revision, so two first writers overwrite each other
- A stored value that is no JSON object is replaced by the default on the next change

## Directory

- [`src/lib/content/`](../content.md)

## Imports

- [`src/lib/content/chat_store.py`](chat_store.py.md)
- [`src/lib/content/references.py`](references.py.md)
- [`src/lib/foundation/clock.py`](../foundation/clock.py.md)
- [`src/lib/foundation/naming.py`](../foundation/naming.py.md)
- [`src/lib/host_files/project_folder.py`](../host_files/project_folder.py.md)
- [`src/lib/storage/data_store.py`](../storage/data_store.py.md)
- [`src/lib/storage/storage_namespace.py`](../storage/storage_namespace.py.md)

## Imported by

- [`factory/preview_seed.py`](../../../factory/preview_seed.py.md)
- [`src/backend/routes/architecture.py`](../../backend/routes/architecture.py.md)
- [`src/backend/routes/deps.py`](../../backend/routes/deps.py.md)
- [`src/backend/routes/documents.py`](../../backend/routes/documents.py.md)
- [`src/backend/routes/file_attach.py`](../../backend/routes/file_attach.py.md)
- [`src/backend/routes/plugins.py`](../../backend/routes/plugins.py.md)
- [`src/backend/routes/projects.py`](../../backend/routes/projects.py.md)
- [`src/backend/routes/threads.py`](../../backend/routes/threads.py.md)
- [`src/backend/routes/tool_server.py`](../../backend/routes/tool_server.py.md)
- [`src/backend/routes/workbench.py`](../../backend/routes/workbench.py.md)
- [`src/lib/content/architecture_service.py`](architecture_service.py.md)
- [`src/lib/content/document_service.py`](document_service.py.md)
- [`src/lib/content/project_rename.py`](project_rename.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ProjectStore`](#interface-ProjectStore) | class | ×11 | ×50 | Owns all project-catalog reads/writes, slug generation, kanban CRUD, and tab management. | `src/lib/content/project_store.py:103-482` |
| [`may_move_project_folders`](#interface-may_move_project_folders) | function | ×2 | ×2 | Whether a rename by *user_id* of project *slug* may take the host's folders of that name along. | `src/lib/content/project_store.py:94-100` |
| [`ProjectExists`](#interface-ProjectExists) | class | ×1 | ×1 | A new project's directory is already taken. | `src/lib/content/project_store.py:30-31` |
| [`project_states`](#interface-project_states) | function | ×1 | ×1 | `(slug, state)` of the projects in *slugs*, of every user but *except_user*: for callers that know a folder, not its… | `src/lib/content/project_store.py:83-91` |
| [`ProjectFile`](#interface-ProjectFile) | class | ×0 | ×0 | What a project says about a file it references. | `src/lib/content/project_store.py:35-48` |
| [`Rename`](#interface-Rename) | constant | ×0 | ×0 |  | `src/lib/content/project_store.py:27` |

<a id="interface-ProjectStore"></a>

**`ProjectStore`** · `src/lib/content/project_store.py:103-482` · class · ×11 files · ×50 uses

```python
class ProjectStore
```

Owns all project-catalog reads/writes, slug generation, kanban CRUD, and tab management.

<a id="interface-may_move_project_folders"></a>

**`may_move_project_folders`** · `src/lib/content/project_store.py:94-100` · function · ×2 files · ×2 uses

```python
def may_move_project_folders(pool: ConnectionPool, slug: str, *, user_id: UUID, has_host_access: bool) -> bool
```

Whether a rename by *user_id* of project *slug* may take the host's folders of that name along.

- Such folders (workbench, plugins) are one per host and named by slug, which is unique per user only
- Only a login with host access moves them, and never from under another user's project of that name

<a id="interface-ProjectExists"></a>

**`ProjectExists`** · `src/lib/content/project_store.py:30-31` · class · ×1 files · ×1 uses

```python
class ProjectExists(ValueError)
```

A new project's directory is already taken.

<a id="interface-project_states"></a>

**`project_states`** · `src/lib/content/project_store.py:83-91` · function · ×1 files · ×1 uses

```python
def project_states(pool: ConnectionPool, slugs: list[str], *, except_user: UUID | None = None) -> list[tuple[str, dict[str, Any]]]
```

`(slug, state)` of the projects in *slugs*, of every user but *except_user*: for callers that know a folder, not its owner.

<a id="interface-ProjectFile"></a>

**`ProjectFile`** · `src/lib/content/project_store.py:35-48` · class · ×0 files · ×0 uses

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

**`Rename`** · `src/lib/content/project_store.py:27` · constant · ×0 files · ×0 uses

```python
Rename
```
