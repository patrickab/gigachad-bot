# `src/backend/routes/file_roots.py`

HTTP API for the host folders a user mounts into the app: mount, clone, browse, list, read and write files.

These routes mount and list the folders and write their files; other routes, such as the file viewer's, also serve and change mounted files. Attaching files and git features live in sibling route files under the same URL prefix.

Consumes:
- File roots: the user's mounts and their path checks
- Disk files: writes a file and records the change
- The repository index, which offers folders to Pi agent sessions

Provides:
- Mounted or cloned folders become available to Pi sessions as well
- The list of mounts that still exist as folders, in registered order
- A flat list of all mounted files, and a tree that with `shallow` lists only the expanded folders
- Writes are recorded, so the user's other devices learn of them
- Markdown read as rendered has its wiki links resolved
- A save that names its `base` gets changes the file got since merged in and answers the stored text only when it differs from the sent one; changes to the same lines, or any change of a `.canvas` or `.ipynb` file, answer 409 and write nothing

Invariants:
- Mounting, cloning and browsing need host access, because a mounted root is readable in full

Facts:
- The file list and the tree walk the mounts, which takes seconds on large mounts
- A tree request without `shallow` lists every folder: older desktop apps still ask that way
- Unmounting leaves the folder in the repository index, so it stays on offer for Pi sessions
- Clones go to `~/git/<repository>`
- Unmounting carries no host access check of its own
- Handlers are plain functions on purpose: they block on the disk, and FastAPI runs them in its threadpool
- A save without `base` overwrites the file unchecked

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/identity.py`](../identity.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/backend/routes/schemas.py`](schemas.py.md)
- [`src/lib/factory_client/mounted_repositories.py`](../../lib/factory_client/mounted_repositories.py.md)
- [`src/lib/foundation/git.py`](../../lib/foundation/git.py.md)
- [`src/lib/foundation/git_worktree.py`](../../lib/foundation/git_worktree.py.md)
- [`src/lib/foundation/text_merge.py`](../../lib/foundation/text_merge.py.md)
- [`src/lib/host_files/disk_files.py`](../../lib/host_files/disk_files.py.md)
- [`src/lib/host_files/file_roots.py`](../../lib/host_files/file_roots.py.md)
- [`src/lib/host_files/file_search.py`](../../lib/host_files/file_search.py.md)
- [`src/lib/host_files/host_access.py`](../../lib/host_files/host_access.py.md)
- [`src/lib/threads/repository_index.py`](../../lib/threads/repository_index.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CloneBody`](#interface-CloneBody) | class | ×0 | ×0 |  | `src/backend/routes/file_roots.py:58-59` |
| [`DirectoryListing`](#interface-DirectoryListing) | class | ×0 | ×0 |  | `src/backend/routes/file_roots.py:62-65` |
| [`FileTreeNode`](#interface-FileTreeNode) | class | ×0 | ×0 |  | `src/backend/routes/file_roots.py:34-42` |
| [`FileTreeResponse`](#interface-FileTreeResponse) | class | ×0 | ×0 |  | `src/backend/routes/file_roots.py:45-47` |
| [`RootBody`](#interface-RootBody) | class | ×0 | ×0 |  | `src/backend/routes/file_roots.py:54-55` |
| [`RootFileListResponse`](#interface-RootFileListResponse) | class | ×0 | ×0 |  | `src/backend/routes/file_roots.py:30-31` |
| [`RootListResponse`](#interface-RootListResponse) | class | ×0 | ×0 |  | `src/backend/routes/file_roots.py:50-51` |
| [`RootsEnabledResponse`](#interface-RootsEnabledResponse) | class | ×0 | ×0 |  | `src/backend/routes/file_roots.py:26-27` |
| [`add_root`](#interface-add_root) | function | ×0 | ×0 |  | `src/backend/routes/file_roots.py:124-131` |
| [`browse_directories`](#interface-browse_directories) | function | ×0 | ×0 | The subdirectories of *path* anywhere on the backend's host. | `src/backend/routes/file_roots.py:154-159` |
| [`clone_root`](#interface-clone_root) | function | ×0 | ×0 | Clone an https or ssh link into `~/git/&lt;repository>` and mount it. | `src/backend/routes/file_roots.py:135-144` |
| [`list_files`](#interface-list_files) | function | ×0 | ×0 |  | `src/backend/routes/file_roots.py:69-70` |
| [`list_roots`](#interface-list_roots) | function | ×0 | ×0 | The mounted folders that exist, oldest first. | `src/backend/routes/file_roots.py:95-97` |
| [`list_tree`](#interface-list_tree) | function | ×0 | ×0 | The files and folders of every root. A root with a checkout in *worktree* shows that checkout instead. | `src/backend/routes/file_roots.py:101-116` |
| [`read_rendered`](#interface-read_rendered) | function | ×0 | ×0 |  | `src/backend/routes/file_roots.py:181-184` |
| [`remove_root`](#interface-remove_root) | function | ×0 | ×0 |  | `src/backend/routes/file_roots.py:148-150` |
| [`roots_enabled`](#interface-roots_enabled) | function | ×0 | ×0 | Whether any mounted folder exists. | `src/backend/routes/file_roots.py:89-91` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/file_roots.py:23` |
| [`search`](#interface-search) | function | ×0 | ×0 | The files that match *query* best, in *folder* when given. A blank query finds nothing but speeds up the next one. | `src/backend/routes/file_roots.py:74-85` |
| [`write_file`](#interface-write_file) | function | ×0 | ×0 | Write a file. With a `base` the changes the file got since are merged in, or 409 and nothing written. | `src/backend/routes/file_roots.py:166-177` |

<a id="interface-CloneBody"></a>

**`CloneBody`** · `src/backend/routes/file_roots.py:58-59` · class · ×0 files · ×0 uses

```python
class CloneBody(BaseModel)
```

<a id="interface-DirectoryListing"></a>

**`DirectoryListing`** · `src/backend/routes/file_roots.py:62-65` · class · ×0 files · ×0 uses

```python
class DirectoryListing(BaseModel)
```

<a id="interface-FileTreeNode"></a>

**`FileTreeNode`** · `src/backend/routes/file_roots.py:34-42` · class · ×0 files · ×0 uses

```python
class FileTreeNode(BaseModel)
```

<a id="interface-FileTreeResponse"></a>

**`FileTreeResponse`** · `src/backend/routes/file_roots.py:45-47` · class · ×0 files · ×0 uses

```python
class FileTreeResponse(BaseModel)
```

<a id="interface-RootBody"></a>

**`RootBody`** · `src/backend/routes/file_roots.py:54-55` · class · ×0 files · ×0 uses

```python
class RootBody(BaseModel)
```

<a id="interface-RootFileListResponse"></a>

**`RootFileListResponse`** · `src/backend/routes/file_roots.py:30-31` · class · ×0 files · ×0 uses

```python
class RootFileListResponse(RootsEnabledResponse)
```

<a id="interface-RootListResponse"></a>

**`RootListResponse`** · `src/backend/routes/file_roots.py:50-51` · class · ×0 files · ×0 uses

```python
class RootListResponse(BaseModel)
```

<a id="interface-RootsEnabledResponse"></a>

**`RootsEnabledResponse`** · `src/backend/routes/file_roots.py:26-27` · class · ×0 files · ×0 uses

```python
class RootsEnabledResponse(BaseModel)
```

<a id="interface-add_root"></a>

**`add_root`** · `src/backend/routes/file_roots.py:124-131` · function · ×0 files · ×0 uses

```python
def add_root(
    body: RootBody, roots: Annotated[FileRoots, Depends(get_file_roots)], after_answer: BackgroundTasks
) -> dict[str, bool]
```

<a id="interface-browse_directories"></a>

**`browse_directories`** · `src/backend/routes/file_roots.py:154-159` · function · ×0 files · ×0 uses

```python
def browse_directories(path: Annotated[str, Query()] = "~") -> DirectoryListing
```

The subdirectories of *path* anywhere on the backend's host.

<a id="interface-clone_root"></a>

**`clone_root`** · `src/backend/routes/file_roots.py:135-144` · function · ×0 files · ×0 uses

```python
def clone_root(
    body: CloneBody, roots: Annotated[FileRoots, Depends(get_file_roots)], after_answer: BackgroundTasks
) -> dict[str, bool]
```

Clone an https or ssh link into `~/git/<repository>` and mount it.

<a id="interface-list_files"></a>

**`list_files`** · `src/backend/routes/file_roots.py:69-70` · function · ×0 files · ×0 uses

```python
def list_files(roots: Annotated[FileRoots, Depends(get_file_roots)]) -> RootFileListResponse
```

<a id="interface-list_roots"></a>

**`list_roots`** · `src/backend/routes/file_roots.py:95-97` · function · ×0 files · ×0 uses

```python
def list_roots(roots: Annotated[FileRoots, Depends(get_file_roots)]) -> RootListResponse
```

The mounted folders that exist, oldest first.

<a id="interface-list_tree"></a>

**`list_tree`** · `src/backend/routes/file_roots.py:101-116` · function · ×0 files · ×0 uses

```python
def list_tree(
    roots: Annotated[FileRoots, Depends(get_file_roots)],
    worktree: Annotated[list[str] | None, Query()] = None,
    *,
    shallow: bool = False,
    expanded: Annotated[list[str] | None, Query()] = None,
    whole: Annotated[list[str] | None, Query()] = None,
) -> FileTreeResponse
```

The files and folders of every root. A root with a checkout in *worktree* shows that checkout instead.

With *shallow* only the roots, the *expanded* folders, the folders directly in them and everything in the *whole*
ones are listed.

<a id="interface-read_rendered"></a>

**`read_rendered`** · `src/backend/routes/file_roots.py:181-184` · function · ×0 files · ×0 uses

```python
def read_rendered(path: Annotated[str, Query()], roots: Annotated[FileRoots, Depends(get_file_roots)]) -> FileContent
```

<a id="interface-remove_root"></a>

**`remove_root`** · `src/backend/routes/file_roots.py:148-150` · function · ×0 files · ×0 uses

```python
def remove_root(path: Annotated[str, Query()], roots: Annotated[FileRoots, Depends(get_file_roots)]) -> dict[str, bool]
```

<a id="interface-roots_enabled"></a>

**`roots_enabled`** · `src/backend/routes/file_roots.py:89-91` · function · ×0 files · ×0 uses

```python
def roots_enabled(roots: Annotated[FileRoots, Depends(get_file_roots)]) -> RootsEnabledResponse
```

Whether any mounted folder exists.

<a id="interface-router"></a>

**`router`** · `src/backend/routes/file_roots.py:23` · constant · ×0 files · ×0 uses

```python
router
```

<a id="interface-search"></a>

**`search`** · `src/backend/routes/file_roots.py:74-85` · function · ×0 files · ×0 uses

```python
def search(
    query: str,
    roots: Annotated[FileRoots, Depends(get_file_roots)],
    folder: str | None = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 60,
) -> RootFileListResponse
```

The files that match *query* best, in *folder* when given. A blank query finds nothing but speeds up the next one.

<a id="interface-write_file"></a>

**`write_file`** · `src/backend/routes/file_roots.py:166-177` · function · ×0 files · ×0 uses

```python
def write_file(body: RootFileWrite, files: Annotated[DiskFiles, Depends(get_disk_files)]) -> RootFileWritten
```

Write a file. With a `base` the changes the file got since are merged in, or 409 and nothing written.
