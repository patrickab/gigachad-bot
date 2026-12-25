# `src/backend/routes/file_roots.py`

HTTP API for the host folders a user mounts into the app: mount, clone, browse, list, read and write files.

These routes mount and list the folders and write their files; other routes, such as the file viewer's, also serve and change mounted files. Attaching files and git features live in sibling route files under the same URL prefix.

Consumes:
- File roots: the user's mounts and their path checks.
- Disk files: writes a file and records the change.
- The repository index, which offers folders to Pi agent sessions.

Provides:
- Mounted or cloned folders become available to Pi sessions as well.
- The list of mounts that still exist as folders, in registered order.
- Writes are recorded, so the user's other devices learn of them.
- Markdown read as rendered has its wiki links resolved.
- A save that names its `base`, the text it was made from, gets changes the file got since merged in and answers the stored text; changes to the same lines answer 409 and write nothing

Invariants:
- Mounting, cloning and browsing need host access, because a mounted root is readable in full.
- The file list and the tree walk the mounts, and reading rendered Markdown does when a wiki link's file is not found beside it; the other routes here do not: a walk takes seconds on large mounts.

Facts:
- Mounting, cloning and unmounting only acknowledge; the caller reads the tree again itself.
- Unmounting leaves the folder in the repository index, so it stays on offer for Pi sessions.
- Clones go to `~/git/<repository>`.
- Unmounting carries no host access check of its own.
- Handlers are plain functions on purpose: they block on the disk, and FastAPI runs them in its threadpool.
- A save without `base` overwrites the file unchecked: a text merge would break JSON such as a canvas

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

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CloneBody`](#interface-CloneBody) | class | ×0 | ×0 |  | `src/backend/routes/file_roots.py:60-61` |
| [`DirectoryListing`](#interface-DirectoryListing) | class | ×0 | ×0 |  | `src/backend/routes/file_roots.py:64-67` |
| [`FileTreeNode`](#interface-FileTreeNode) | class | ×0 | ×0 |  | `src/backend/routes/file_roots.py:38-44` |
| [`FileTreeResponse`](#interface-FileTreeResponse) | class | ×0 | ×0 |  | `src/backend/routes/file_roots.py:47-49` |
| [`RootBody`](#interface-RootBody) | class | ×0 | ×0 |  | `src/backend/routes/file_roots.py:56-57` |
| [`RootFileListResponse`](#interface-RootFileListResponse) | class | ×0 | ×0 |  | `src/backend/routes/file_roots.py:34-35` |
| [`RootListResponse`](#interface-RootListResponse) | class | ×0 | ×0 |  | `src/backend/routes/file_roots.py:52-53` |
| [`RootsEnabledResponse`](#interface-RootsEnabledResponse) | class | ×0 | ×0 |  | `src/backend/routes/file_roots.py:30-31` |
| [`add_root`](#interface-add_root) | function | ×0 | ×0 |  | `src/backend/routes/file_roots.py:100-104` |
| [`browse_directories`](#interface-browse_directories) | function | ×0 | ×0 | List the subdirectories of *path* on the backend host, to pick a new root. | `src/backend/routes/file_roots.py:124-129` |
| [`clone_root`](#interface-clone_root) | function | ×0 | ×0 | Clone an https or ssh repository link into `~/git/&lt;repository>`, mount it and offer it to Pi sessions. | `src/backend/routes/file_roots.py:108-114` |
| [`list_files`](#interface-list_files) | function | ×0 | ×0 |  | `src/backend/routes/file_roots.py:71-72` |
| [`list_roots`](#interface-list_roots) | function | ×0 | ×0 | The mounts that exist as folders, in their registered order, without walking them. | `src/backend/routes/file_roots.py:82-84` |
| [`list_tree`](#interface-list_tree) | function | ×0 | ×0 | Every root's tree, a root shows one of its *worktree* paths instead of its own files when listed. | `src/backend/routes/file_roots.py:88-92` |
| [`read_rendered`](#interface-read_rendered) | function | ×0 | ×0 |  | `src/backend/routes/file_roots.py:141-144` |
| [`remove_root`](#interface-remove_root) | function | ×0 | ×0 |  | `src/backend/routes/file_roots.py:118-120` |
| [`roots_enabled`](#interface-roots_enabled) | function | ×0 | ×0 | Whether any root is mounted, without walking it: the file list loads when the picker opens. | `src/backend/routes/file_roots.py:76-78` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/file_roots.py:27` |
| [`write_file`](#interface-write_file) | function | ×0 | ×0 | Overwrite a file-root file and record the change for the user's other devices. | `src/backend/routes/file_roots.py:133-137` |

<a id="interface-CloneBody"></a>

**`CloneBody`** · `src/backend/routes/file_roots.py:60-61` · class · ×0 files · ×0 uses

```python
class CloneBody(BaseModel)
```

<a id="interface-DirectoryListing"></a>

**`DirectoryListing`** · `src/backend/routes/file_roots.py:64-67` · class · ×0 files · ×0 uses

```python
class DirectoryListing(BaseModel)
```

<a id="interface-FileTreeNode"></a>

**`FileTreeNode`** · `src/backend/routes/file_roots.py:38-44` · class · ×0 files · ×0 uses

```python
class FileTreeNode(BaseModel)
```

<a id="interface-FileTreeResponse"></a>

**`FileTreeResponse`** · `src/backend/routes/file_roots.py:47-49` · class · ×0 files · ×0 uses

```python
class FileTreeResponse(BaseModel)
```

<a id="interface-RootBody"></a>

**`RootBody`** · `src/backend/routes/file_roots.py:56-57` · class · ×0 files · ×0 uses

```python
class RootBody(BaseModel)
```

<a id="interface-RootFileListResponse"></a>

**`RootFileListResponse`** · `src/backend/routes/file_roots.py:34-35` · class · ×0 files · ×0 uses

```python
class RootFileListResponse(RootsEnabledResponse)
```

<a id="interface-RootListResponse"></a>

**`RootListResponse`** · `src/backend/routes/file_roots.py:52-53` · class · ×0 files · ×0 uses

```python
class RootListResponse(BaseModel)
```

<a id="interface-RootsEnabledResponse"></a>

**`RootsEnabledResponse`** · `src/backend/routes/file_roots.py:30-31` · class · ×0 files · ×0 uses

```python
class RootsEnabledResponse(BaseModel)
```

<a id="interface-add_root"></a>

**`add_root`** · `src/backend/routes/file_roots.py:100-104` · function · ×0 files · ×0 uses

```python
def add_root(body: RootBody, roots: Annotated[FileRoots, Depends(get_file_roots)]) -> dict[str, bool]
```

<a id="interface-browse_directories"></a>

**`browse_directories`** · `src/backend/routes/file_roots.py:124-129` · function · ×0 files · ×0 uses

```python
def browse_directories(path: Annotated[str, Query()] = "~") -> DirectoryListing
```

List the subdirectories of *path* on the backend host, to pick a new root.

<a id="interface-clone_root"></a>

**`clone_root`** · `src/backend/routes/file_roots.py:108-114` · function · ×0 files · ×0 uses

```python
def clone_root(body: CloneBody, roots: Annotated[FileRoots, Depends(get_file_roots)]) -> dict[str, bool]
```

Clone an https or ssh repository link into `~/git/<repository>`, mount it and offer it to Pi sessions.

<a id="interface-list_files"></a>

**`list_files`** · `src/backend/routes/file_roots.py:71-72` · function · ×0 files · ×0 uses

```python
def list_files(roots: Annotated[FileRoots, Depends(get_file_roots)]) -> RootFileListResponse
```

<a id="interface-list_roots"></a>

**`list_roots`** · `src/backend/routes/file_roots.py:82-84` · function · ×0 files · ×0 uses

```python
def list_roots(roots: Annotated[FileRoots, Depends(get_file_roots)]) -> RootListResponse
```

The mounts that exist as folders, in their registered order, without walking them.

<a id="interface-list_tree"></a>

**`list_tree`** · `src/backend/routes/file_roots.py:88-92` · function · ×0 files · ×0 uses

```python
def list_tree(
    roots: Annotated[FileRoots, Depends(get_file_roots)], worktree: Annotated[list[str] | None, Query()] = None
) -> FileTreeResponse
```

Every root's tree, a root shows one of its *worktree* paths instead of its own files when listed.

<a id="interface-read_rendered"></a>

**`read_rendered`** · `src/backend/routes/file_roots.py:141-144` · function · ×0 files · ×0 uses

```python
def read_rendered(path: Annotated[str, Query()], roots: Annotated[FileRoots, Depends(get_file_roots)]) -> FileContent
```

<a id="interface-remove_root"></a>

**`remove_root`** · `src/backend/routes/file_roots.py:118-120` · function · ×0 files · ×0 uses

```python
def remove_root(path: Annotated[str, Query()], roots: Annotated[FileRoots, Depends(get_file_roots)]) -> dict[str, bool]
```

<a id="interface-roots_enabled"></a>

**`roots_enabled`** · `src/backend/routes/file_roots.py:76-78` · function · ×0 files · ×0 uses

```python
def roots_enabled(roots: Annotated[FileRoots, Depends(get_file_roots)]) -> RootsEnabledResponse
```

Whether any root is mounted, without walking it: the file list loads when the picker opens.

<a id="interface-router"></a>

**`router`** · `src/backend/routes/file_roots.py:27` · constant · ×0 files · ×0 uses

```python
router
```

<a id="interface-write_file"></a>

**`write_file`** · `src/backend/routes/file_roots.py:133-137` · function · ×0 files · ×0 uses

```python
def write_file(body: FileContent, files: Annotated[DiskFiles, Depends(get_disk_files)]) -> dict[str, bool]
```

Overwrite a file-root file and record the change for the user's other devices.
