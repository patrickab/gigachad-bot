# `src/lib/project_store.py`

Single seam for all project catalog I/O, slug logic, kanban CRUD, and tab management.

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
- [`src/backend/routes/chat.py`](../backend/routes/chat.py.md)
- [`src/backend/routes/deps.py`](../backend/routes/deps.py.md)
- [`src/backend/routes/documents.py`](../backend/routes/documents.py.md)
- [`src/backend/routes/file_attach.py`](../backend/routes/file_attach.py.md)
- [`src/backend/routes/learn.py`](../backend/routes/learn.py.md)
- [`src/backend/routes/projects.py`](../backend/routes/projects.py.md)
- [`src/backend/routes/threads.py`](../backend/routes/threads.py.md)
- [`src/backend/routes/workbench.py`](../backend/routes/workbench.py.md)
- [`src/lib/architecture_service.py`](architecture_service.py.md)
- [`src/lib/document_service.py`](document_service.py.md)
- [`src/lib/tool_context.py`](tool_context.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ProjectStore`](#interface-ProjectStore) | class | ×12 | ×51 | Owns all project-catalog reads/writes, slug generation, kanban CRUD, and tab management. | `src/lib/project_store.py:57-395` |
| [`ProjectExists`](#interface-ProjectExists) | class | ×1 | ×1 | A new project's directory is already taken. | `src/lib/project_store.py:27-28` |
| [`LEARN_SESSIONS`](#interface-LEARN_SESSIONS) | constant | ×0 | ×0 |  | `src/lib/project_store.py:22` |
| [`Rename`](#interface-Rename) | constant | ×0 | ×0 |  | `src/lib/project_store.py:19` |

<a id="interface-ProjectStore"></a>

**`ProjectStore`** · `src/lib/project_store.py:57-395` · class · ×12 files · ×51 uses

```python
class ProjectStore
```

Owns all project-catalog reads/writes, slug generation, kanban CRUD, and tab management.

<a id="interface-ProjectExists"></a>

**`ProjectExists`** · `src/lib/project_store.py:27-28` · class · ×1 files · ×1 uses

```python
class ProjectExists(ValueError)
```

A new project's directory is already taken.

<a id="interface-LEARN_SESSIONS"></a>

**`LEARN_SESSIONS`** · `src/lib/project_store.py:22` · constant · ×0 files · ×0 uses

```python
LEARN_SESSIONS
```

<a id="interface-Rename"></a>

**`Rename`** · `src/lib/project_store.py:19` · constant · ×0 files · ×0 uses

```python
Rename
```
