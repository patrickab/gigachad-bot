# `src/backend/routes/architecture.py`

HTTP API to read and edit a project's software architecture diagrams, written in the LikeC4 language.

The diagram editor loads a project's whole architecture model here and sends its changes back, either as model operations or as edited source text. Every change is checked and rendered by the separate diagram service before it is saved: edited source text must leave a model without errors, while operations are refused only for errors they introduce.

Consumes:
- Architecture store of the project: `.c4` files under `docs/architecture/` of its linked file mount when that folder exists, else `graph/<slug>/` in the database.
- Diagram (C4) service: applies operations to the sources and renders the merged model.
- Architecture service: runs read, C4 service and commit, up to three times when another edit changed a file this one rewrites; new and deleted files are not checked for that.
- The shared write-over-base rule of the text merge, applied to a source save.

Provides:
- Every endpoint that succeeds answers the full model after the change, so a client needs no second read.
- Every such answer, of reads and writes alike, names in `folder` the absolute directory of the sources on disk, which clients watch; null for a workspace in the database.
- `created` lists per operation the element id, file path or view id it made, null when it made none.
- A project without an architecture yet reads as an empty model, not as an error.
- A source save that names its `base` merges in what the source got since; changes to the same lines answer 409 and write nothing.

Invariants:
- Operations in one request are applied all or nothing.
- Source writes, additions and deletions are strict: sources that do not parse are never saved.
- Overwriting or deleting source drops the connections, view entries, scoped views and `extend` blocks naming an element that change removed; any other unresolved name, such as a typo, refuses it.

Facts:
- The base comparison is part of the edit the service reruns after a lost race, so a write landing in between is compared again; three lost races answer the storage conflict (412), not 409.
- A source save without `base` overwrites whatever the source holds.
- Reading checks that the project exists; operations and adding a source check it only while the architecture has no sources yet; overwriting and deleting source do not.
- Several files are deleted in one request because a system goes together with its modules.
- Deleting a file is refused while remaining files still need something in it, such as the element kinds of its `specification`.
- The project check and source reads block on Postgres or the mount, so the read route runs them off the event loop.

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/lib/content/architecture_service.py`](../../lib/content/architecture_service.py.md)
- [`src/lib/content/architecture_workspace.py`](../../lib/content/architecture_workspace.py.md)
- [`src/lib/content/c4_service.py`](../../lib/content/c4_service.py.md)
- [`src/lib/content/project_store.py`](../../lib/content/project_store.py.md)
- [`src/lib/foundation/text_merge.py`](../../lib/foundation/text_merge.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NewSourceFile`](#interface-NewSourceFile) | class | ×0 | ×0 |  | `src/backend/routes/architecture.py:46-48` |
| [`OperationsRequest`](#interface-OperationsRequest) | class | ×0 | ×0 |  | `src/backend/routes/architecture.py:32-35` |
| [`SourceFile`](#interface-SourceFile) | class | ×0 | ×0 | A hand edit of a source. `base` is the text it was made from; without it the source is overwritten unchecked. | `src/backend/routes/architecture.py:38-43` |
| [`WorkspaceResponse`](#interface-WorkspaceResponse) | class | ×0 | ×0 |  | `src/backend/routes/architecture.py:24-29` |
| [`apply_operations`](#interface-apply_operations) | function | ×0 | ×0 | Apply edits of the model, its views and layouts, all or nothing. | `src/backend/routes/architecture.py:78-89` |
| [`create_source`](#interface-create_source) | function | ×0 | ×0 | Add a source file as written (empty by default); it must parse. | `src/backend/routes/architecture.py:109-123` |
| [`delete_source`](#interface-delete_source) | function | ×0 | ×0 | Delete every `path` together, with the connections, view entries and views that name their elements. | `src/backend/routes/architecture.py:127-142` |
| [`read_workspace`](#interface-read_workspace) | function | ×0 | ×0 | The whole model; a project without an architecture yet has an empty one. | `src/backend/routes/architecture.py:62-74` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/architecture.py:19` |
| [`write_source`](#interface-write_source) | function | ×0 | ×0 | Save a hand edit; one that does not parse is refused. | `src/backend/routes/architecture.py:93-105` |

<a id="interface-NewSourceFile"></a>

**`NewSourceFile`** · `src/backend/routes/architecture.py:46-48` · class · ×0 files · ×0 uses

```python
class NewSourceFile(BaseModel)
```

<a id="interface-OperationsRequest"></a>

**`OperationsRequest`** · `src/backend/routes/architecture.py:32-35` · class · ×0 files · ×0 uses

```python
class OperationsRequest(BaseModel)
```

<a id="interface-SourceFile"></a>

**`SourceFile`** · `src/backend/routes/architecture.py:38-43` · class · ×0 files · ×0 uses

```python
class SourceFile(BaseModel)
```

A hand edit of a source. `base` is the text it was made from; without it the source is overwritten unchecked.

<a id="interface-WorkspaceResponse"></a>

**`WorkspaceResponse`** · `src/backend/routes/architecture.py:24-29` · class · ×0 files · ×0 uses

```python
class WorkspaceResponse(BaseModel)
```

<a id="interface-apply_operations"></a>

**`apply_operations`** · `src/backend/routes/architecture.py:78-89` · function · ×0 files · ×0 uses

```python
async def apply_operations(
    slug: str,
    req: OperationsRequest,
    store: ArchitectureStore = Depends(get_architecture_store),
    projects: ProjectStore = Depends(get_project_store),
) -> WorkspaceResponse
```

Apply edits of the model, its views and layouts, all or nothing.

`createSystem`, `createModule` and `createView` add a source file, whose path is in `created`.

<a id="interface-create_source"></a>

**`create_source`** · `src/backend/routes/architecture.py:109-123` · function · ×0 files · ×0 uses

```python
async def create_source(
    slug: str,
    file: NewSourceFile,
    store: ArchitectureStore = Depends(get_architecture_store),
    projects: ProjectStore = Depends(get_project_store),
) -> WorkspaceResponse
```

Add a source file as written (empty by default); it must parse.

<a id="interface-delete_source"></a>

**`delete_source`** · `src/backend/routes/architecture.py:127-142` · function · ×0 files · ×0 uses

```python
async def delete_source(
    path: Annotated[list[str], Query()], store: ArchitectureStore = Depends(get_architecture_store),
) -> WorkspaceResponse
```

Delete every `path` together, with the connections, view entries and views that name their elements.

Only the layouts of views that are gone afterwards are deleted.
Refused while the remaining files need something else in them, such as the element kinds a `specification` declares.

<a id="interface-read_workspace"></a>

**`read_workspace`** · `src/backend/routes/architecture.py:62-74` · function · ×0 files · ×0 uses

```python
async def read_workspace(
    slug: str,
    store: ArchitectureStore = Depends(get_architecture_store),
    projects: ProjectStore = Depends(get_project_store),
) -> WorkspaceResponse
```

The whole model; a project without an architecture yet has an empty one.

<a id="interface-router"></a>

**`router`** · `src/backend/routes/architecture.py:19` · constant · ×0 files · ×0 uses

```python
router
```

<a id="interface-write_source"></a>

**`write_source`** · `src/backend/routes/architecture.py:93-105` · function · ×0 files · ×0 uses

```python
async def write_source(file: SourceFile, store: ArchitectureStore = Depends(get_architecture_store)) -> WorkspaceResponse
```

Save a hand edit; one that does not parse is refused.

- Connections and view entries naming an element the edit removed go with it. Any other unknown name refuses the save
- With a `base`, changes the source got since are merged in; 409 when they touch the same lines
