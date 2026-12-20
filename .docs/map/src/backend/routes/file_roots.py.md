# `src/backend/routes/file_roots.py`

File-root routes: mounts, their trees, host browsing, and reading and writing mounted files. The API owns every…

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/identity.py`](../identity.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/backend/routes/schemas.py`](schemas.py.md)
- [`src/lib/disk_files.py`](../../lib/disk_files.py.md)
- [`src/lib/file_roots.py`](../../lib/file_roots.py.md)
- [`src/lib/git.py`](../../lib/git.py.md)
- [`src/lib/git_worktree.py`](../../lib/git_worktree.py.md)
- [`src/lib/host_access.py`](../../lib/host_access.py.md)
- [`src/lib/repository_index.py`](../../lib/repository_index.py.md)

## Imported by

- [`src/backend/routes/file_git.py`](file_git.py.md)
- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OkResponse`](#interface-OkResponse) | class | ×1 | ×2 | An acknowledgement, always `{"ok": true}`. | `src/backend/routes/file_roots.py:59-62` |
| [`CloneBody`](#interface-CloneBody) | class | ×0 | ×0 |  | `src/backend/routes/file_roots.py:55-56` |
| [`DirectoryListing`](#interface-DirectoryListing) | class | ×0 | ×0 |  | `src/backend/routes/file_roots.py:65-68` |
| [`FileTreeNode`](#interface-FileTreeNode) | class | ×0 | ×0 |  | `src/backend/routes/file_roots.py:37-43` |
| [`FileTreeResponse`](#interface-FileTreeResponse) | class | ×0 | ×0 |  | `src/backend/routes/file_roots.py:46-48` |
| [`RootBody`](#interface-RootBody) | class | ×0 | ×0 |  | `src/backend/routes/file_roots.py:51-52` |
| [`RootFileListResponse`](#interface-RootFileListResponse) | class | ×0 | ×0 |  | `src/backend/routes/file_roots.py:33-34` |
| [`RootsEnabledResponse`](#interface-RootsEnabledResponse) | class | ×0 | ×0 |  | `src/backend/routes/file_roots.py:29-30` |
| [`add_root`](#interface-add_root) | function | ×0 | ×0 |  | `src/backend/routes/file_roots.py:95-99` |
| [`browse_directories`](#interface-browse_directories) | function | ×0 | ×0 | List the subdirectories of *path* on the backend host, to pick a new root. | `src/backend/routes/file_roots.py:119-124` |
| [`clone_root`](#interface-clone_root) | function | ×0 | ×0 | Clone an https or ssh repository link into `~/git/&lt;repository>`, mount it and offer it to Pi sessions. | `src/backend/routes/file_roots.py:103-109` |
| [`list_files`](#interface-list_files) | function | ×0 | ×0 |  | `src/backend/routes/file_roots.py:72-73` |
| [`list_tree`](#interface-list_tree) | function | ×0 | ×0 | Every root's tree, a root shows one of its *worktree* paths instead of its own files when listed. | `src/backend/routes/file_roots.py:83-87` |
| [`read_rendered`](#interface-read_rendered) | function | ×0 | ×0 |  | `src/backend/routes/file_roots.py:136-139` |
| [`remove_root`](#interface-remove_root) | function | ×0 | ×0 |  | `src/backend/routes/file_roots.py:113-115` |
| [`roots_enabled`](#interface-roots_enabled) | function | ×0 | ×0 | Whether any root is mounted, without walking it: the file list loads when the picker opens. | `src/backend/routes/file_roots.py:77-79` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/file_roots.py:26` |
| [`write_file`](#interface-write_file) | function | ×0 | ×0 | Overwrite a file-root file and record the change for the user's other devices. | `src/backend/routes/file_roots.py:128-132` |

<a id="interface-OkResponse"></a>

**`OkResponse`** · `src/backend/routes/file_roots.py:59-62` · class · ×1 files · ×2 uses

```python
class OkResponse(BaseModel)
```

An acknowledgement, always `{"ok": true}`.

<a id="interface-CloneBody"></a>

**`CloneBody`** · `src/backend/routes/file_roots.py:55-56` · class · ×0 files · ×0 uses

```python
class CloneBody(BaseModel)
```

<a id="interface-DirectoryListing"></a>

**`DirectoryListing`** · `src/backend/routes/file_roots.py:65-68` · class · ×0 files · ×0 uses

```python
class DirectoryListing(BaseModel)
```

<a id="interface-FileTreeNode"></a>

**`FileTreeNode`** · `src/backend/routes/file_roots.py:37-43` · class · ×0 files · ×0 uses

```python
class FileTreeNode(BaseModel)
```

<a id="interface-FileTreeResponse"></a>

**`FileTreeResponse`** · `src/backend/routes/file_roots.py:46-48` · class · ×0 files · ×0 uses

```python
class FileTreeResponse(BaseModel)
```

<a id="interface-RootBody"></a>

**`RootBody`** · `src/backend/routes/file_roots.py:51-52` · class · ×0 files · ×0 uses

```python
class RootBody(BaseModel)
```

<a id="interface-RootFileListResponse"></a>

**`RootFileListResponse`** · `src/backend/routes/file_roots.py:33-34` · class · ×0 files · ×0 uses

```python
class RootFileListResponse(RootsEnabledResponse)
```

<a id="interface-RootsEnabledResponse"></a>

**`RootsEnabledResponse`** · `src/backend/routes/file_roots.py:29-30` · class · ×0 files · ×0 uses

```python
class RootsEnabledResponse(BaseModel)
```

<a id="interface-add_root"></a>

**`add_root`** · `src/backend/routes/file_roots.py:95-99` · function · ×0 files · ×0 uses

```python
def add_root(body: RootBody, roots: Annotated[FileRoots, Depends(get_file_roots)]) -> FileTreeResponse
```

<a id="interface-browse_directories"></a>

**`browse_directories`** · `src/backend/routes/file_roots.py:119-124` · function · ×0 files · ×0 uses

```python
def browse_directories(path: Annotated[str, Query()] = "~") -> DirectoryListing
```

List the subdirectories of *path* on the backend host, to pick a new root.

<a id="interface-clone_root"></a>

**`clone_root`** · `src/backend/routes/file_roots.py:103-109` · function · ×0 files · ×0 uses

```python
def clone_root(body: CloneBody, roots: Annotated[FileRoots, Depends(get_file_roots)]) -> FileTreeResponse
```

Clone an https or ssh repository link into `~/git/<repository>`, mount it and offer it to Pi sessions.

<a id="interface-list_files"></a>

**`list_files`** · `src/backend/routes/file_roots.py:72-73` · function · ×0 files · ×0 uses

```python
def list_files(roots: Annotated[FileRoots, Depends(get_file_roots)]) -> RootFileListResponse
```

<a id="interface-list_tree"></a>

**`list_tree`** · `src/backend/routes/file_roots.py:83-87` · function · ×0 files · ×0 uses

```python
def list_tree(
    roots: Annotated[FileRoots, Depends(get_file_roots)], worktree: Annotated[list[str] | None, Query()] = None
) -> FileTreeResponse
```

Every root's tree, a root shows one of its *worktree* paths instead of its own files when listed.

<a id="interface-read_rendered"></a>

**`read_rendered`** · `src/backend/routes/file_roots.py:136-139` · function · ×0 files · ×0 uses

```python
def read_rendered(path: Annotated[str, Query()], roots: Annotated[FileRoots, Depends(get_file_roots)]) -> FileContent
```

<a id="interface-remove_root"></a>

**`remove_root`** · `src/backend/routes/file_roots.py:113-115` · function · ×0 files · ×0 uses

```python
def remove_root(path: Annotated[str, Query()], roots: Annotated[FileRoots, Depends(get_file_roots)]) -> FileTreeResponse
```

<a id="interface-roots_enabled"></a>

**`roots_enabled`** · `src/backend/routes/file_roots.py:77-79` · function · ×0 files · ×0 uses

```python
def roots_enabled(roots: Annotated[FileRoots, Depends(get_file_roots)]) -> RootsEnabledResponse
```

Whether any root is mounted, without walking it: the file list loads when the picker opens.

<a id="interface-router"></a>

**`router`** · `src/backend/routes/file_roots.py:26` · constant · ×0 files · ×0 uses

```python
router
```

<a id="interface-write_file"></a>

**`write_file`** · `src/backend/routes/file_roots.py:128-132` · function · ×0 files · ×0 uses

```python
def write_file(body: FileContent, files: Annotated[DiskFiles, Depends(get_disk_files)]) -> dict[str, bool]
```

Overwrite a file-root file and record the change for the user's other devices.
