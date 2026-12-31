# `src/backend/routes/schemas.py`

Request and response shapes that several backend route files share: chats, file listings, mounted files and canvases.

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
- The answer to a mounted file's save holds its content only when the stored text differs from the sent one, which needs a `base`

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/lib/content/canvas_store.py`](../../lib/content/canvas_store.py.md)
- [`src/lib/content/document_library.py`](../../lib/content/document_library.py.md)
- [`src/lib/host_files/file_walk.py`](../../lib/host_files/file_walk.py.md)

## Imported by

- [`src/backend/routes/canvases.py`](canvases.py.md)
- [`src/backend/routes/documents.py`](documents.py.md)
- [`src/backend/routes/file_attach.py`](file_attach.py.md)
- [`src/backend/routes/file_git.py`](file_git.py.md)
- [`src/backend/routes/file_roots.py`](file_roots.py.md)
- [`src/backend/routes/fileviewer.py`](fileviewer.py.md)
- [`src/backend/routes/histories.py`](histories.py.md)
- [`src/backend/routes/projects.py`](projects.py.md)
- [`src/backend/routes/share_links.py`](share_links.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasMutationBatchRequest`](#interface-CanvasMutationBatchRequest) | class | ×2 | ×3 |  | `src/backend/routes/schemas.py:82-83` |
| [`CanvasRevision`](#interface-CanvasRevision) | class | ×2 | ×2 |  | `src/backend/routes/schemas.py:86-87` |
| [`CanvasSnapshot`](#interface-CanvasSnapshot) | class | ×2 | ×2 |  | `src/backend/routes/schemas.py:103-105` |
| [`ChatSnapshot`](#interface-ChatSnapshot) | class | ×2 | ×2 | A chat as the client saves it, whether into the history or into a project tab. | `src/backend/routes/schemas.py:14-24` |
| [`FileContent`](#interface-FileContent) | class | ×2 | ×8 |  | `src/backend/routes/schemas.py:50-52` |
| [`FileListResponse`](#interface-FileListResponse) | class | ×2 | ×9 |  | `src/backend/routes/schemas.py:46-47` |
| [`FileMeta`](#interface-FileMeta) | class | ×2 | ×14 | A listed document. A folder entry (`mime` is `inode/directory`) carries `children`, its file tree. | `src/backend/routes/schemas.py:27-33` |
| [`RootFile`](#interface-RootFile) | class | ×2 | ×7 | A file under a file root, or a worktree checkout named by its branch. | `src/backend/routes/schemas.py:67-71` |
| [`file_meta`](#interface-file_meta) | function | ×2 | ×10 | The API description of the document at *path*, its fields replaced by those in *override*. | `src/backend/routes/schemas.py:36-38` |
| [`folder_meta`](#interface-folder_meta) | function | ×2 | ×2 | The API description of the folder *path* shown as *name*, with the tree of its files. | `src/backend/routes/schemas.py:41-43` |
| [`RootFileWrite`](#interface-RootFileWrite) | class | ×1 | ×1 | A save of a mounted file. `base` is the text it was made from; without it the file is overwritten unchecked. | `src/backend/routes/schemas.py:55-58` |
| [`RootFileWritten`](#interface-RootFileWritten) | class | ×1 | ×4 | `content` is the text the file holds now, null when that is the text the save sent. | `src/backend/routes/schemas.py:61-64` |
| [`CanvasDocument`](#interface-CanvasDocument) | class | ×0 | ×0 | A stored canvas. Its entities are what the clients stored. | `src/backend/routes/schemas.py:90-100` |
| [`CanvasMutationRequest`](#interface-CanvasMutationRequest) | class | ×0 | ×0 |  | `src/backend/routes/schemas.py:74-79` |

<a id="interface-CanvasMutationBatchRequest"></a>

**`CanvasMutationBatchRequest`** · `src/backend/routes/schemas.py:82-83` · class · ×2 files · ×3 uses

```python
class CanvasMutationBatchRequest(BaseModel)
```

<a id="interface-CanvasRevision"></a>

**`CanvasRevision`** · `src/backend/routes/schemas.py:86-87` · class · ×2 files · ×2 uses

```python
class CanvasRevision(BaseModel)
```

<a id="interface-CanvasSnapshot"></a>

**`CanvasSnapshot`** · `src/backend/routes/schemas.py:103-105` · class · ×2 files · ×2 uses

```python
class CanvasSnapshot(BaseModel)
```

<a id="interface-ChatSnapshot"></a>

**`ChatSnapshot`** · `src/backend/routes/schemas.py:14-24` · class · ×2 files · ×2 uses

```python
class ChatSnapshot(BaseModel)
```

A chat as the client saves it, whether into the history or into a project tab.

With `expected_revision` the save is refused (412) unless the stored chat still has that revision.

<a id="interface-FileContent"></a>

**`FileContent`** · `src/backend/routes/schemas.py:50-52` · class · ×2 files · ×8 uses

```python
class FileContent(BaseModel)
```

<a id="interface-FileListResponse"></a>

**`FileListResponse`** · `src/backend/routes/schemas.py:46-47` · class · ×2 files · ×9 uses

```python
class FileListResponse(BaseModel)
```

<a id="interface-FileMeta"></a>

**`FileMeta`** · `src/backend/routes/schemas.py:27-33` · class · ×2 files · ×14 uses

```python
class FileMeta(BaseModel)
```

A listed document. A folder entry (`mime` is `inode/directory`) carries `children`, its file tree.

<a id="interface-RootFile"></a>

**`RootFile`** · `src/backend/routes/schemas.py:67-71` · class · ×2 files · ×7 uses

```python
class RootFile(BaseModel)
```

A file under a file root, or a worktree checkout named by its branch.

<a id="interface-file_meta"></a>

**`file_meta`** · `src/backend/routes/schemas.py:36-38` · function · ×2 files · ×10 uses

```python
def file_meta(path: str | Path, **override: str) -> FileMeta
```

The API description of the document at *path*, its fields replaced by those in *override*.

<a id="interface-folder_meta"></a>

**`folder_meta`** · `src/backend/routes/schemas.py:41-43` · function · ×2 files · ×2 uses

```python
def folder_meta(path: str | Path, name: str) -> FileMeta
```

The API description of the folder *path* shown as *name*, with the tree of its files.

<a id="interface-RootFileWrite"></a>

**`RootFileWrite`** · `src/backend/routes/schemas.py:55-58` · class · ×1 files · ×1 uses

```python
class RootFileWrite(FileContent)
```

A save of a mounted file. `base` is the text it was made from; without it the file is overwritten unchecked.

<a id="interface-RootFileWritten"></a>

**`RootFileWritten`** · `src/backend/routes/schemas.py:61-64` · class · ×1 files · ×4 uses

```python
class RootFileWritten(BaseModel)
```

`content` is the text the file holds now, null when that is the text the save sent.

<a id="interface-CanvasDocument"></a>

**`CanvasDocument`** · `src/backend/routes/schemas.py:90-100` · class · ×0 files · ×0 uses

```python
class CanvasDocument(BaseModel)
```

A stored canvas. Its entities are what the clients stored.

<a id="interface-CanvasMutationRequest"></a>

**`CanvasMutationRequest`** · `src/backend/routes/schemas.py:74-79` · class · ×0 files · ×0 uses

```python
class CanvasMutationRequest(BaseModel)
```
