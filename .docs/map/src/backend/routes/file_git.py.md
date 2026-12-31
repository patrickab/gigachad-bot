# `src/backend/routes/file_git.py`

Git API for mounted folders: changed files and their diffs, and creating or removing worktrees of a clone.

Consumes:
- Git, run synchronously on the host in the mounted folder.
- File roots: which folders are mounted.

Provides:
- Changed files against HEAD, single patches, and both full texts for a side-by-side diff.
- All worktrees of a clone; uncommitted file count and commits ahead and behind the base only for the clone, the default branch's checkout, file mounts and the `checkout` the request names, null for the others.
- 409 when removing would lose uncommitted changes or delete an unmerged branch, unless forced; other git refusals 400.

Invariants:
- Diffs work anywhere inside a file root or its worktrees, and for logins with host access in any linked git worktree on the host; worktree routes accept only a registered mount itself.
- Which worktrees get counts must cover every row the sidebar lists (`useWorktrees.tsx`).

Facts:
- No route here asks for host access: a login that has a mount but no host access can still create and remove worktrees and branches of it.
- Each counted worktree costs up to two git commands, run one after the other; the others cost none.
- A diff of a worktree outside the mounts is admitted by the worktree's `.git` file and the clone's record naming each other; only when they do not are the worktrees of every mounted clone listed.
- `counts=false` skips line counts and file stamps for a cheaper listing.
- A folder that is no git repository or clone is a normal answer with a flag, not an error.
- Removing a worktree keeps its branch; deleting the branch is a separate call.

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/backend/routes/schemas.py`](schemas.py.md)
- [`src/lib/foundation/git.py`](../../lib/foundation/git.py.md)
- [`src/lib/foundation/git_worktree.py`](../../lib/foundation/git_worktree.py.md)
- [`src/lib/host_files/file_roots.py`](../../lib/host_files/file_roots.py.md)
- [`src/lib/host_files/git_diff.py`](../../lib/host_files/git_diff.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CreateWorktreeBody`](#interface-CreateWorktreeBody) | class | ×0 | ×0 |  | `src/backend/routes/file_git.py:69-72` |
| [`DefaultWorktreeBody`](#interface-DefaultWorktreeBody) | class | ×0 | ×0 |  | `src/backend/routes/file_git.py:65-66` |
| [`DiffContentResponse`](#interface-DiffContentResponse) | class | ×0 | ×0 |  | `src/backend/routes/file_git.py:41-43` |
| [`DiffFile`](#interface-DiffFile) | class | ×0 | ×0 |  | `src/backend/routes/file_git.py:22-27` |
| [`DiffStatusResponse`](#interface-DiffStatusResponse) | class | ×0 | ×0 |  | `src/backend/routes/file_git.py:30-32` |
| [`FileDiffResponse`](#interface-FileDiffResponse) | class | ×0 | ×0 |  | `src/backend/routes/file_git.py:35-38` |
| [`WorktreeEntry`](#interface-WorktreeEntry) | class | ×0 | ×0 | The counts are null for a worktree whose status was not read. | `src/backend/routes/file_git.py:46-54` |
| [`WorktreeListResponse`](#interface-WorktreeListResponse) | class | ×0 | ×0 |  | `src/backend/routes/file_git.py:57-62` |
| [`create_worktree`](#interface-create_worktree) | function | ×0 | ×0 | Pull `base` and create a worktree off it with the new branch `name`. | `src/backend/routes/file_git.py:165-169` |
| [`default_worktree`](#interface-default_worktree) | function | ×0 | ×0 | The checkout of the default branch, created when there is none. | `src/backend/routes/file_git.py:173-177` |
| [`delete_worktree_branch`](#interface-delete_worktree_branch) | function | ×0 | ×0 | Delete a local branch. 409 when it is not fully merged and *force* is off. | `src/backend/routes/file_git.py:190-195` |
| [`list_changed_files`](#interface-list_changed_files) | function | ×0 | ×0 | Files at or below *root* that differ from HEAD. `counts=false` leaves out line counts and stamps. | `src/backend/routes/file_git.py:99-115` |
| [`list_worktrees`](#interface-list_worktrees) | function | ×0 | ×0 | Worktrees of the clone mounted at *root*. | `src/backend/routes/file_git.py:138-161` |
| [`read_diff_content`](#interface-read_diff_content) | function | ×0 | ×0 | HEAD and working-tree text of *path*, relative to *root*. 422 when it cannot be compared as text. | `src/backend/routes/file_git.py:128-134` |
| [`read_file_diff`](#interface-read_file_diff) | function | ×0 | ×0 | Unified patch of *path*, relative to *root*, against HEAD. `supported=false` without a text diff. | `src/backend/routes/file_git.py:119-124` |
| [`remove_worktree`](#interface-remove_worktree) | function | ×0 | ×0 | Remove a worktree, keeping its branch. 409 when it holds uncommitted changes and *force* is off. | `src/backend/routes/file_git.py:181-186` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/file_git.py:16` |

<a id="interface-CreateWorktreeBody"></a>

**`CreateWorktreeBody`** · `src/backend/routes/file_git.py:69-72` · class · ×0 files · ×0 uses

```python
class CreateWorktreeBody(BaseModel)
```

<a id="interface-DefaultWorktreeBody"></a>

**`DefaultWorktreeBody`** · `src/backend/routes/file_git.py:65-66` · class · ×0 files · ×0 uses

```python
class DefaultWorktreeBody(BaseModel)
```

<a id="interface-DiffContentResponse"></a>

**`DiffContentResponse`** · `src/backend/routes/file_git.py:41-43` · class · ×0 files · ×0 uses

```python
class DiffContentResponse(BaseModel)
```

<a id="interface-DiffFile"></a>

**`DiffFile`** · `src/backend/routes/file_git.py:22-27` · class · ×0 files · ×0 uses

```python
class DiffFile(BaseModel)
```

<a id="interface-DiffStatusResponse"></a>

**`DiffStatusResponse`** · `src/backend/routes/file_git.py:30-32` · class · ×0 files · ×0 uses

```python
class DiffStatusResponse(BaseModel)
```

<a id="interface-FileDiffResponse"></a>

**`FileDiffResponse`** · `src/backend/routes/file_git.py:35-38` · class · ×0 files · ×0 uses

```python
class FileDiffResponse(BaseModel)
```

<a id="interface-WorktreeEntry"></a>

**`WorktreeEntry`** · `src/backend/routes/file_git.py:46-54` · class · ×0 files · ×0 uses

```python
class WorktreeEntry(BaseModel)
```

The counts are null for a worktree whose status was not read.

<a id="interface-WorktreeListResponse"></a>

**`WorktreeListResponse`** · `src/backend/routes/file_git.py:57-62` · class · ×0 files · ×0 uses

```python
class WorktreeListResponse(BaseModel)
```

<a id="interface-create_worktree"></a>

**`create_worktree`** · `src/backend/routes/file_git.py:165-169` · function · ×0 files · ×0 uses

```python
def create_worktree(body: CreateWorktreeBody, roots: FileRoots = Depends(get_file_roots)) -> RootFile
```

Pull `base` and create a worktree off it with the new branch `name`.

<a id="interface-default_worktree"></a>

**`default_worktree`** · `src/backend/routes/file_git.py:173-177` · function · ×0 files · ×0 uses

```python
def default_worktree(body: DefaultWorktreeBody, roots: FileRoots = Depends(get_file_roots)) -> RootFile
```

The checkout of the default branch, created when there is none.

<a id="interface-delete_worktree_branch"></a>

**`delete_worktree_branch`** · `src/backend/routes/file_git.py:190-195` · function · ×0 files · ×0 uses

```python
def delete_worktree_branch(
    root: str = Query(...), branch: str = Query(...), force: bool = Query(default=False), roots: FileRoots = Depends(get_file_roots),
) -> None
```

Delete a local branch. 409 when it is not fully merged and *force* is off.

<a id="interface-list_changed_files"></a>

**`list_changed_files`** · `src/backend/routes/file_git.py:99-115` · function · ×0 files · ×0 uses

```python
def list_changed_files(
    root: str = Query(...), counts: bool = Query(True), roots: FileRoots = Depends(get_file_roots),
) -> DiffStatusResponse
```

Files at or below *root* that differ from HEAD. `counts=false` leaves out line counts and stamps.

<a id="interface-list_worktrees"></a>

**`list_worktrees`** · `src/backend/routes/file_git.py:138-161` · function · ×0 files · ×0 uses

```python
def list_worktrees(
    root: str = Query(...), checkout: str | None = Query(None), roots: FileRoots = Depends(get_file_roots),
) -> WorktreeListResponse
```

Worktrees of the clone mounted at *root*.

Only the clone, the default branch's checkout, mounted folders and *checkout* have counts.

<a id="interface-read_diff_content"></a>

**`read_diff_content`** · `src/backend/routes/file_git.py:128-134` · function · ×0 files · ×0 uses

```python
def read_diff_content(
    root: str = Query(...), path: str = Query(...), roots: FileRoots = Depends(get_file_roots),
) -> DiffContentResponse
```

HEAD and working-tree text of *path*, relative to *root*. 422 when it cannot be compared as text.

<a id="interface-read_file_diff"></a>

**`read_file_diff`** · `src/backend/routes/file_git.py:119-124` · function · ×0 files · ×0 uses

```python
def read_file_diff(root: str = Query(...), path: str = Query(...), roots: FileRoots = Depends(get_file_roots)) -> FileDiffResponse
```

Unified patch of *path*, relative to *root*, against HEAD. `supported=false` without a text diff.

<a id="interface-remove_worktree"></a>

**`remove_worktree`** · `src/backend/routes/file_git.py:181-186` · function · ×0 files · ×0 uses

```python
def remove_worktree(
    root: str = Query(...), path: str = Query(...), force: bool = Query(default=False), roots: FileRoots = Depends(get_file_roots),
) -> None
```

Remove a worktree, keeping its branch. 409 when it holds uncommitted changes and *force* is off.

<a id="interface-router"></a>

**`router`** · `src/backend/routes/file_git.py:16` · constant · ×0 files · ×0 uses

```python
router
```
