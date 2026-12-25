# `src/backend/routes/schemas.py`

Request and response shapes that several backend route files share: acknowledgements, chats, file listings and canvases.

Consumes:
- Document metadata and the file tree walk of the libraries, from which file and folder entries are built
- The canvas store's entity and mutation kinds, which bound what a canvas mutation may name

Provides:
- One wire format for canvas reads and mutations, used by the owner's routes and the share-link routes alike
- The API description of a file, with path, name or mime replaceable by the caller, or of a folder, whose name the caller gives

Invariants:
- The canvas document is version 1 only; its entities pass these models unchanged, after the canvas store upgraded older ones and filled in missing ids and text sizes

Facts:
- A chat save's `expected_revision` guards the save and is not part of the stored chat
- A folder is listed as a file entry with mime `inode/directory` and its tree in `children`; describing one walks the disk
- Canvas mutation fields are camelCase (`mutationId`) in Python too, as they are the wire names
- The answer to a mounted file's save holds its content only when the save named a `base`

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/lib/canvas_store.py`](../../lib/canvas_store.py.md)
- [`src/lib/document_library.py`](../../lib/document_library.py.md)
- [`src/lib/file_walk.py`](../../lib/file_walk.py.md)

## Imported by

- [`src/backend/routes/canvases.py`](canvases.py.md)
- [`src/backend/routes/documents.py`](documents.py.md)
- [`src/backend/routes/file_attach.py`](file_attach.py.md)
- [`src/backend/routes/file_git.py`](file_git.py.md)
- [`src/backend/routes/file_roots.py`](file_roots.py.md)
- [`src/backend/routes/files.py`](files.py.md)
- [`src/backend/routes/fileviewer.py`](fileviewer.py.md)
- [`src/backend/routes/histories.py`](histories.py.md)
- [`src/backend/routes/projects.py`](projects.py.md)
- [`src/backend/routes/share_links.py`](share_links.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`StatusResponse`](#interface-StatusResponse) | class | ×4 | ×11 | An acknowledgement, always `{"status": "ok"}`. | `src/backend/routes/schemas.py:14-17` |
| [`CanvasMutationBatchRequest`](#interface-CanvasMutationBatchRequest) | class | ×2 | ×3 |  | `src/backend/routes/schemas.py:78-79` |
| [`CanvasRevision`](#interface-CanvasRevision) | class | ×2 | ×2 |  | `src/backend/routes/schemas.py:82-83` |
| [`CanvasSnapshot`](#interface-CanvasSnapshot) | class | ×2 | ×2 |  | `src/backend/routes/schemas.py:97-99` |
| [`ChatSnapshot`](#interface-ChatSnapshot) | class | ×2 | ×2 | A chat as the client saves it, whether into the history or into a project tab. | `src/backend/routes/schemas.py:26-32` |
| [`FileContent`](#interface-FileContent) | class | ×2 | ×9 |  | `src/backend/routes/schemas.py:58-60` |
| [`FileListResponse`](#interface-FileListResponse) | class | ×2 | ×12 |  | `src/backend/routes/schemas.py:54-55` |
| [`FileMeta`](#interface-FileMeta) | class | ×2 | ×14 | A listed document. A folder entry (`mime` is `inode/directory`) carries `children`, its file tree. | `src/backend/routes/schemas.py:35-41` |
| [`OkResponse`](#interface-OkResponse) | class | ×2 | ×6 | An acknowledgement, always `{"ok": true}`. | `src/backend/routes/schemas.py:20-23` |
| [`RootFile`](#interface-RootFile) | class | ×2 | ×7 | A file under a file root, or a worktree checkout named by its branch. | `src/backend/routes/schemas.py:63-67` |
| [`file_meta`](#interface-file_meta) | function | ×2 | ×11 | The API description of *path*, with any `path`/`name`/`mime` field replaced by *override*. | `src/backend/routes/schemas.py:44-46` |
| [`folder_meta`](#interface-folder_meta) | function | ×2 | ×2 | The API description of the folder entry *path* shown as *name*, with the tree of its files. | `src/backend/routes/schemas.py:49-51` |
| [`CanvasDocument`](#interface-CanvasDocument) | class | ×0 | ×0 | The canonical v1 canvas (`lib.canvas_store.canonical_snapshot`); its entities stay as the client stored them. | `src/backend/routes/schemas.py:86-94` |
| [`CanvasMutationRequest`](#interface-CanvasMutationRequest) | class | ×0 | ×0 |  | `src/backend/routes/schemas.py:70-75` |

<a id="interface-StatusResponse"></a>

**`StatusResponse`** · `src/backend/routes/schemas.py:14-17` · class · ×4 files · ×11 uses

```python
class StatusResponse(BaseModel)
```

An acknowledgement, always `{"status": "ok"}`.

<a id="interface-CanvasMutationBatchRequest"></a>

**`CanvasMutationBatchRequest`** · `src/backend/routes/schemas.py:78-79` · class · ×2 files · ×3 uses

```python
class CanvasMutationBatchRequest(BaseModel)
```

<a id="interface-CanvasRevision"></a>

**`CanvasRevision`** · `src/backend/routes/schemas.py:82-83` · class · ×2 files · ×2 uses

```python
class CanvasRevision(BaseModel)
```

<a id="interface-CanvasSnapshot"></a>

**`CanvasSnapshot`** · `src/backend/routes/schemas.py:97-99` · class · ×2 files · ×2 uses

```python
class CanvasSnapshot(BaseModel)
```

<a id="interface-ChatSnapshot"></a>

**`ChatSnapshot`** · `src/backend/routes/schemas.py:26-32` · class · ×2 files · ×2 uses

```python
class ChatSnapshot(BaseModel)
```

A chat as the client saves it, whether into the history or into a project tab.

<a id="interface-FileContent"></a>

**`FileContent`** · `src/backend/routes/schemas.py:58-60` · class · ×2 files · ×9 uses

```python
class FileContent(BaseModel)
```

<a id="interface-FileListResponse"></a>

**`FileListResponse`** · `src/backend/routes/schemas.py:54-55` · class · ×2 files · ×12 uses

```python
class FileListResponse(BaseModel)
```

<a id="interface-FileMeta"></a>

**`FileMeta`** · `src/backend/routes/schemas.py:35-41` · class · ×2 files · ×14 uses

```python
class FileMeta(BaseModel)
```

A listed document. A folder entry (`mime` is `inode/directory`) carries `children`, its file tree.

<a id="interface-OkResponse"></a>

**`OkResponse`** · `src/backend/routes/schemas.py:20-23` · class · ×2 files · ×6 uses

```python
class OkResponse(BaseModel)
```

An acknowledgement, always `{"ok": true}`.

<a id="interface-RootFile"></a>

**`RootFile`** · `src/backend/routes/schemas.py:63-67` · class · ×2 files · ×7 uses

```python
class RootFile(BaseModel)
```

A file under a file root, or a worktree checkout named by its branch.

<a id="interface-file_meta"></a>

**`file_meta`** · `src/backend/routes/schemas.py:44-46` · function · ×2 files · ×11 uses

```python
def file_meta(path: str | Path, **override: str) -> FileMeta
```

The API description of *path*, with any `path`/`name`/`mime` field replaced by *override*.

<a id="interface-folder_meta"></a>

**`folder_meta`** · `src/backend/routes/schemas.py:49-51` · function · ×2 files · ×2 uses

```python
def folder_meta(path: str | Path, name: str) -> FileMeta
```

The API description of the folder entry *path* shown as *name*, with the tree of its files.

<a id="interface-CanvasDocument"></a>

**`CanvasDocument`** · `src/backend/routes/schemas.py:86-94` · class · ×0 files · ×0 uses

```python
class CanvasDocument(BaseModel)
```

The canonical v1 canvas (`lib.canvas_store.canonical_snapshot`); its entities stay as the client stored them.

<a id="interface-CanvasMutationRequest"></a>

**`CanvasMutationRequest`** · `src/backend/routes/schemas.py:70-75` · class · ×0 files · ×0 uses

```python
class CanvasMutationRequest(BaseModel)
```
