# `src/lib/project_store.py`

The project catalog: slug-named projects with kanban cards, chat tabs, files and an optional linked folder.

Projects are JSON documents in the user's documents table (PROJECTS_META catalog plus project.json per slug); a project has a slug and a name but no id, and no thread, role or setting points at it. ensure_folder_project links a mounted folder to a project by linked_root or by slug equal to the folder name.

Consumes:
- ChatStore/DataStore documents (user-scoped)

Provides:
- ProjectStore: list/get/create/update/delete project, ensure_folder_project, learn sessions mapping

Invariants:
- Slug is derived from the name; renaming moves the project to the new slug through a rename callback
- linked_root is the only link between a project and a folder (cwd)

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/chat_store.py`](chat_store.py.md)
- [`src/lib/clock.py`](clock.py.md)
- [`src/lib/data_store.py`](data_store.py.md)
- [`src/lib/naming.py`](naming.py.md)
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

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ProjectStore`](#interface-ProjectStore) | class | ×10 | ×47 | Owns all project-catalog reads/writes, slug generation, kanban CRUD, and tab management. | `src/lib/project_store.py:66-365` |
| [`project_states`](#interface-project_states) | function | ×2 | ×2 | `(slug, state)` of the projects in *slugs*, of every user: for callers that know a folder, not whose project it is. | `src/lib/project_store.py:58-63` |
| [`ProjectExists`](#interface-ProjectExists) | class | ×1 | ×1 | A new project's directory is already taken. | `src/lib/project_store.py:28-29` |
| [`Rename`](#interface-Rename) | constant | ×0 | ×0 |  | `src/lib/project_store.py:22` |

<a id="interface-ProjectStore"></a>

**`ProjectStore`** · `src/lib/project_store.py:66-365` · class · ×10 files · ×47 uses

```python
class ProjectStore
```

Owns all project-catalog reads/writes, slug generation, kanban CRUD, and tab management.

<a id="interface-project_states"></a>

**`project_states`** · `src/lib/project_store.py:58-63` · function · ×2 files · ×2 uses

```python
def project_states(pool: ConnectionPool, slugs: list[str]) -> list[tuple[str, dict[str, Any]]]
```

`(slug, state)` of the projects in *slugs*, of every user: for callers that know a folder, not whose project it is.

<a id="interface-ProjectExists"></a>

**`ProjectExists`** · `src/lib/project_store.py:28-29` · class · ×1 files · ×1 uses

```python
class ProjectExists(ValueError)
```

A new project's directory is already taken.

<a id="interface-Rename"></a>

**`Rename`** · `src/lib/project_store.py:22` · constant · ×0 files · ×0 uses

```python
Rename
```
